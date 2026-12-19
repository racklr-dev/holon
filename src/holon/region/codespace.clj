(ns holon.region.codespace
  "Sparse binary region-output code-space allocator (4096 x 32-bit default):
  deterministic lowest-free allocation, never reuse within a version, K>15
  multi-block outcome mapping, support hysteresis, tombstone/remap ledger,
  and explicit versioned expansion."
  (:require [holon.region.ids :as ids]))

(def default-capacity 4096)
(def slot-width 32)
(def mass-enter 0.15)
(def mass-exit 0.05)

(defn make-codespace
  ([] (make-codespace {}))
  ([{:keys [capacity slot-width version] :or {capacity 4096 slot-width 32 version 1}}]
   (with-meta {:version (long version)
               :capacity (long capacity)
               :slot-width (long slot-width)
               :slots {}
               :owners {}
               :tombstones {}
               :support {}
               :ledger []}
     {::next-slot 0 ::slot-index {}})))

(defn- slot-index-key [key]
  [(nth key 0) (nth key 1) (nth key 2)])

(defn register-slot-index
  "Register an externally reserved slot in the metadata slot index when
  present. Metadata is ignored by state equality and checkpoint serialization."
  [cs slot key]
  (let [m (meta cs)]
    (if-let [idx (::slot-index m)]
      (with-meta cs (assoc m ::slot-index
                           (update idx (slot-index-key key) (fnil conj [])
                                   (long slot))))
      cs)))

(defn block-count [K]
  (max 1 (quot (+ (long K) 14) 15)))

(defn request-key [kind region-id channel-id block-index]
  [kind region-id channel-id (long block-index)])

(defn- slot-record [slot key version]
  {:slot (long slot) :key key :version (long version) :tombstoned? false
   :meta nil :support-bits #{}})

(defn allocate-requests
  "Allocate deterministic slots for requests. Requests are maps with :kind
  (:meta or :channel), :region-id, :channel-id, :block-index. Allocates in
  contract sort order (meta first, region sort key, channel-id lex, block).
  Returns [state' allocations]. Throws :region-code-space-exhausted atomically
  (no state returned/mutated)."
  [cs requests]
  (let [sorted (vec (sort-by (fn [{:keys [kind region-id channel-id block-index]}]
                               [(if (= kind :meta) 0 1)
                                (pr-str region-id)
                                (pr-str (or channel-id :meta))
                                (long (or block-index 0))])
                             requests))
        cap (long (:capacity cs))
        alloc-entry (fn [key slot dedup?]
                      {:key key :slot slot :dedup? dedup?
                       :kind (nth key 0) :region-id (nth key 1)
                       :channel-id (nth key 2) :block-index (long (nth key 3))})
        meta0 (meta cs)
        cursor0 (if (contains? meta0 ::next-slot)
                  (long (::next-slot meta0))
                  (loop [c 0]
                    (if (contains? (:slots cs) c) (recur (inc c)) c)))
        idx0 (::slot-index meta0)]
    (loop [i 0 allocs (transient [])
           slots (transient (:slots cs))
           owners (transient (:owners cs))
           cursor cursor0
           idx (when idx0 (transient idx0))]
      (if (>= i (count sorted))
        (let [idx' (when idx (persistent! idx))
              state' (assoc cs :slots (persistent! slots)
                            :owners (persistent! owners))
              pm (or (meta state') {})
              m' (cond-> (assoc pm ::next-slot cursor)
                   (some? idx') (assoc ::slot-index idx'))]
          [(with-meta state' m') (persistent! allocs)])
        (let [{:keys [kind region-id channel-id block-index]} (nth sorted i)
              key (request-key kind region-id channel-id (or block-index 0))
              existing (get owners key)]
          (if (some? existing)
            (recur (inc i) (conj! allocs (alloc-entry key existing true))
                   slots owners cursor idx)
            (let [free (loop [c cursor]
                         (if (and (< c cap) (contains? slots c))
                           (recur (inc c))
                           c))]
              (if (>= free cap)
                (throw (ex-info "region code space exhausted"
                                {:error :region-code-space-exhausted
                                 :capacity cap :requested key}))
                (let [rec (slot-record free key (:version cs))]
                  (assoc! slots free rec)
                  (assoc! owners key free)
                  (let [idx (when idx
                              (let [ckey (slot-index-key key)]
                                (assoc! idx ckey (conj (get idx ckey []) free))))]
                    (recur (inc i) (conj! allocs (alloc-entry key free false))
                           slots owners (inc free) idx)))))))))))
(defn allocate-meta [cs region-id]
  (let [[ns a] (allocate-requests cs [{:kind :meta :region-id region-id}])]
    [ns (first a)]))

(defn allocate-channel
  "Allocate all blocks for a channel; returns [state' slots-vector]."
  [cs region-id channel-id K]
  (let [blocks (block-count K)
        reqs (for [b (range blocks)]
               {:kind :channel :region-id region-id :channel-id channel-id
                :block-index b})
        [ns allocs] (allocate-requests cs reqs)]
    [ns allocs]))

(defn outcome-slot
  "Resolve outcome k for channel K to its slot/block/bit (17 + k mod 15)."
  [cs region-id channel-id K k]
  (let [K (long K) k (long k)]
    (when-not (and (>= k 0) (< k K))
      (throw (ex-info "outcome outside declared support" {:error :invalid-outcome :k k :K K})))
    (let [block (quot k 15)
          bit (+ 17 (mod k 15))
          key (request-key :channel region-id channel-id block)
          slot (get-in cs [:owners key])]
      (when (nil? slot)
        (throw (ex-info "channel block slot not allocated" {:error :missing-slot :key key})))
      {:slot slot :block block :bit bit})))

(defn tombstone-slot [cs slot & args]
  (let [entry (if (and (= 1 (count args)) (map? (first args)))
                (first args)
                (apply hash-map args))
        {:keys [kind from to schema-hashes]} entry
        rec (get-in cs [:slots (long slot)])]
    (if (or (nil? rec) (:tombstoned? rec))
      cs
      (let [key (:key rec)
            [k kind-id cid block-idx] key
            default-from (cond-> {:slot (long slot)}
                           kind-id (assoc :region-id kind-id)
                           cid (assoc :channel-id cid)
                           (some? block-idx) (assoc :block-index (long block-idx)))
            from (or from default-from)
            cs (-> cs
                   (assoc-in [:slots (long slot) :tombstoned?] true)
                   (update :owners dissoc key)
                   (assoc-in [:tombstones (long slot)] key)
                   (update :ledger conj
                           (merge {:ledger-version 1
                                   :kind (or kind :slot-retire)
                                   :from from
                                   :to (or to {})
                                   :schema-hashes (or schema-hashes {})
                                   :state-transfer {:mode :archive :summary {:slot (long slot)}}
                                   :code-space-version (:version cs)}
                                  (dissoc entry :kind :from :to :schema-hashes))))]
        cs))))

(defn tombstone-key
  "Tombstone the active slot owned by key (if any). Returns [cs tombstoned-slot-or-nil]."
  ([cs key] (tombstone-key cs key {}))
  ([cs key opts]
   (if-let [slot (get-in cs [:owners key])]
     [(tombstone-slot cs slot opts) slot]
     [cs nil])))

(defn metadata-bits
  "Return metadata bit positions (0..16) for a slot metadata map."
  [{:keys [active? confidence surprise regime family]}]
  (let [conf (double (or confidence 0.0))
        cbin (cond (< conf 0.5) 0
                   (< conf 0.7) 1
                   (< conf 0.9) 2
                   :else 3)
        spr (double (or surprise 1.0))
        sbin (cond (> spr 0.5) 0
                   (> spr 0.2) 1
                   (> spr 0.05) 2
                   :else 3)
        reg-index (case (or regime :stable) :stable 0 :rising 1 :falling 2 :shock 3 0)
        fam-index (case (or family :count) :count 0 :binary 1 :categorical 2
                    :continuous 3 :binned 3 0)
        bits (cond-> #{}
               active? (conj 0)
               true (into [(+ 1 cbin) (+ 5 sbin) (+ 9 reg-index) (+ 13 fam-index)]))]
    (set bits)))

(defn slot-bits
  "All set bit positions for a slot record (metadata + support bits)."
  [cs slot]
  (let [rec (get-in cs [:slots (long slot)])]
    (if (or (nil? rec) (:tombstoned? rec))
      #{}
      (into (metadata-bits (:meta rec)) (:support-bits rec)))))

(defn slot-mask ^long [cs slot]
  (reduce (fn [m bit] (bit-or (long m) (bit-shift-left 1 (long bit)))) 0 (slot-bits cs slot)))

(defn- build-slot-index [slots]
  (reduce (fn [idx slot]
            (let [rec (get slots slot)]
              (update idx (slot-index-key (:key rec)) (fnil conj []) (long slot))))
          {}
          (sort (keys slots))))

(defn update-slot-meta [cs slot meta-map]
  (let [slot (long slot)
        rec (get-in cs [:slots slot])]
    (if (or (nil? rec) (:tombstoned? rec))
      cs
      (let [m (or (meta cs) {})
            idx (or (::slot-index m) (build-slot-index (:slots cs)))
            ckey (slot-index-key (:key rec))
            slots (get idx ckey [])
            cs' (reduce (fn [c s]
                          (let [other (get-in c [:slots (long s)])]
                            (if (and (some? other) (not (:tombstoned? other)))
                              (assoc-in c [:slots (long s) :meta] meta-map)
                              c)))
                        cs slots)]
        (with-meta cs' (assoc m ::slot-index idx))))))

(defn update-support
  "Update support bits for a channel given bin masses (vector length K) with
  hysteresis enter .15 / exit .05. Returns state'."
  [cs region-id channel-id K masses]
  (let [K (long K)]
    (loop [cs cs k 0]
      (if (< k K)
        (let [mass (double (nth masses k))
              skey [region-id channel-id k]
              was? (boolean (get-in cs [:support skey]))
              now? (cond (>= mass mass-enter) true
                         (<= mass mass-exit) false
                         :else was?)
              {:keys [slot block bit]} (outcome-slot cs region-id channel-id K k)
              cs (assoc-in cs [:support skey] now?)
              cs (if (:tombstoned? (get-in cs [:slots (long slot)]))
                   cs
                   (update-in cs [:slots (long slot) :support-bits]
                              (fn [bits]
                                (let [s (set (or bits #{}))]
                                  (if now? (conj s bit) (disj s bit))))))]
          (recur cs (inc k)))
        cs))))

(defn set-support-masses [cs region-id channel-id K masses]
  (update-support cs region-id channel-id K masses))

(defn channel-masses->support [cs region-id channel-id masses]
  (update-support cs region-id channel-id (count masses) masses))

(defn expand-codespace
  "Explicit versioned code-space expansion/remap. Requires :version (new,
  strictly greater than current); tombstones all active slots in the old
  version, bumps version/capacity, allocates :requests in the new version,
  and records :code-space-expand ledger. Returns [cs' allocations]."
  [cs {:keys [version capacity requests] :as opts}]
  (when (nil? version)
    (throw (ex-info "explicit new code-space version required"
                    {:error :invalid-code-space-version :version nil})))
  (let [new-version (long version)]
    (when (<= new-version (long (:version cs)))
      (throw (ex-info "explicit new code-space version required"
                      {:error :invalid-code-space-version :version new-version})))
    (let [old-active (sort (keys (filter (fn [[_ rec]] (not (:tombstoned? rec)))
                                         (:slots cs))))]
      (if (and (some? (:from-version opts))
               (not= (long (:from-version opts)) (long (:version cs))))
        (throw (ex-info "code-space expansion version mismatch"
                        {:error :code-space-version-mismatch}))
        (let [cs0 (reduce (fn [c slot]
                            (if (get-in c [:slots slot :tombstoned?])
                              c
                              (tombstone-slot c slot :kind :code-space-expand
                                              :state-transfer {:mode :archive
                                                               :summary {:reason :code-space-expand}})))
                          cs old-active)
              cs1 (-> cs0
                      (assoc :version new-version)
                      (assoc :capacity (long (or capacity (:capacity cs0))))
                      (update :ledger conj
                              {:ledger-version 1 :kind :code-space-expand
                               :from {:code-space-version (:version cs)}
                               :to {:code-space-version new-version}
                               :state-transfer {:mode :copy :summary {:expanded true}}
                               :code-space-version new-version}))
              [cs2 allocs] (if (seq requests)
                             (allocate-requests cs1 requests)
                             [cs1 []])]
          [cs2 allocs])))))

(defn repair-without-version [cs _opts]
  (throw (ex-info "repair/remap requires explicit version"
                  {:error :explicit-version-required :version (:version cs)})))
