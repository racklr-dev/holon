(ns holon.region.state
  "Atomic C0 region state commit engine: deterministic make-state fixtures,
  shared observation/stream counter, due-event processing, bounded affinity
  updates, lifecycle precedence death>birth>merge>split>placement, transfers,
  codespace slots/remap ledger, checkpoints/rollback, inert decisions."
  (:require [clojure.set :as set]
            [holon.region.ids :as ids]
            [holon.region.input :as input]
            [holon.region.schema :as schema]
            [holon.region.affinity :as aff]
            [holon.region.lifecycle :as life]
            [holon.region.codespace :as cs]
            [holon.region.belief :as belief]
            [holon.region.decision :as decision]
            [holon.region.calibration :as cal]
            [holon.region.provenance :as prov]
            [holon.region.bridge :as bridge]))

(set! *unchecked-math* true)

(defn- sort-keys [ks] (ids/sorted-ids ks))
(defn- sort-ids [xs] (ids/sorted-ids xs))
(defn- sort-id-vectors [vs] (ids/sort-id-vectors vs))
(defn- region-pair [a b] (ids/sorted-ids [a b]))

(defn- atom-sort-key [a]
  (let [s (if (keyword? a) (name a) (str a))
        m (re-matches #"(.*?)(\d+)" s)]
    (if m
      [(nth m 1) (long (or (parse-long (nth m 2)) 0)) s]
      [s -1 s])))

(defn- sort-atoms [xs]
  (sort-by atom-sort-key xs))

(defn- phase-rank [kind]
  (case kind
    :death 0 :death-column 0 :death-region 0
    :birth 1 :birth-column 1 :birth-region 1
    :merge 2
    :split 3
    :placement 4
    :slot-alloc 5 :slot-retire 5
    :code-space-expand 7
    9))

(defn- ledger-key [e]
  (let [f (:from e) t (:to e)
        pr (long (or (:phase-rank e) (phase-rank (:kind e))))
        rid (or (:region-id f) (:region-id t))
        cid (or (:channel-id f) (:channel-id t))
        slot (or (:slot f) (:slot t) -1)
        blk (or (:block-index f) (:block-index t) 0)]
    [pr (pr-str (:kind e)) (pr-str rid) (pr-str cid)
     (long slot) (long blk)]))

(defn- split-partition
  "Components after removing edges with raw effective affinity < split_cut;
  eligible iff k>=2 and every component size >= min-region-cols."
  [members cols affgraph t]
  (let [members (set members)
        adj (reduce (fn [m [[a b] e]]
                      (if (and (contains? members a) (contains? members b)
                               (>= (aff/effective-a e t) life/split-cut))
                        (-> m (update a (fnil conj #{}) b) (update b (fnil conj #{}) a))
                        m))
                    {} (:edges affgraph))
        seen (volatile! #{})
        comps (loop [pending (sort-ids members) out []]
                (if-let [c (first pending)]
                  (if (contains? @seen c)
                    (recur (rest pending) out)
                    (let [comp (loop [stack [c] acc #{}]
                                 (if-let [x (peek stack)]
                                   (if (contains? acc x)
                                     (recur (pop stack) acc)
                                     (let [acc (conj acc x)]
                                       (recur (into (pop stack)
                                                    (remove #(or (contains? acc %)
                                                                 (contains? @seen %))
                                                            (get adj x)))
                                              acc)))
                                   acc))]
                      (vreset! seen (into @seen comp))
                      (recur (rest pending) (conj out (sort-ids comp)))))
                  out))
        comps (vec (sort-by #(mapv pr-str %) comps))]
    (when (and (>= (count comps) 2)
               (every? #(>= (count %) life/min-region-cols) comps))
      comps)))

(defn- reserve-slot [cs-map slot key]
  (let [slot (long slot)]
    (when (or (contains? (:slots cs-map) slot)
              (contains? (:owners cs-map) key))
      (throw (ex-info "duplicate/conflicting slot reservation"
                      {:error :slot-conflict :slot slot :key key})))
    (-> cs-map
        (assoc-in [:slots slot]
                  {:slot slot :key key :version (long (:version cs-map))})
        (assoc-in [:owners key] slot))))

(defn- make-node [cid spec]
  (if (:schema spec)
    spec
    (let [node (belief/make-channel-node (assoc spec :channel-id (or (:channel-id spec) cid)))]
      (merge node (select-keys spec [:sum-counts :exposure :successes :failures :counts
                                     :source-weights :regime :forecast-ledger-id])))))

(defn- placement-option
  [rm cols affmap]
  (if (contains? rm :placement)
    (let [p (:placement rm)]
      (if (nil? p)
        {:placement-valid? false :placement-raw-cell nil :placement-cell nil
         :placement-candidate-cell nil :placement-stable-counter 0 :placement-pending? true}
        (merge {:placement-valid? true :placement-stable-counter 0 :placement-pending? false} p)))
    (let [mems (get rm :members [])
          cand (if (seq mems) (life/placement-candidate mems cols affmap) 0)]
      {:placement-valid? true :placement-raw-cell cand :placement-cell cand
       :placement-candidate-cell cand :placement-stable-counter 0 :placement-pending? false})))

(defn make-state
  ([] (make-state {}))
  ([{:keys [seed region-code-slots initial-columns initial-regions initial-edges
            initial-channels initial-birth-counters initial-merge-counters
            initial-split-counters initial-slots position-schedule
            initial-scope-mappings]
      :or {seed 1 region-code-slots 4096}}]
   (let [seed (long seed)
         reg0 (ids/make-registry)
         ;; columns
         [reg1 cols atom->col]
         (reduce (fn [[r cols amap] c]
                   (let [id (:id c)
                         _ (when-not id (throw (ex-info "initial column requires :id" {:error :invalid-input})))
                         atom (or (:atom c) id)
                         n (or (:n (ids/parse-id id)) -1)
                         r (assoc r :next-col (max (long (:next-col r)) (inc (long n))))
                         col {:id id :atom atom
                              :slice (vec (or (:slice c) (:features c) [0]))
                              :position (life/normalize3 (:position c [1.0 0.0 0.0]))
                              :visit-weight (double (or (:visit-weight c) 1.0))
                              :birth-event (long (or (:birth-event c) 0))
                              :inactivity-count (long (or (:inactivity-count c) 0))
                              :region-id (:region-id c)
                              :last-active-event (:last-active-event c)}]
                     [(assoc-in r [:tombstones :columns] (disj (get-in r [:tombstones :columns] #{}) id))
                      (assoc cols id col)
                      (assoc amap atom id)]))
                 [reg0 {} {}] (or initial-columns []))
         ;; regions ids
         [reg2 regions-raw]
         (reduce (fn [[r out] rm]
                   (if-let [id (:id rm)]
                     (let [n (or (:n (ids/parse-id id)) -1)]
                       [(assoc r :next-region (max (long (:next-region r)) (inc (long n))))
                        (conj out (assoc rm :id id))])
                     (let [[id r2] (ids/allocate-region r)]
                       [r2 (conj out (assoc rm :id id))])))
                 [reg1 []] (or initial-regions []))
         col->region (reduce (fn [m rm]
                               (reduce (fn [m cid] (assoc m cid (:id rm))) m (:members rm)))
                             {} regions-raw)
         cols (into {} (for [[cid c] cols]
                         [cid (assoc c :region-id (or (get col->region cid) (:region-id c)))]))
         cs0 (cs/make-codespace {:capacity region-code-slots})
         global-schemas (or initial-channels {})
         region-meta
         (mapv (fn [rm]
                 (let [rid (:id rm)
                       members (sort-ids (or (:members rm) []))
                       chans0 (or (:channels rm) {})
                       chans (into {} (for [[cid spec] chans0]
                                        (let [sc (or (:schema spec) (get global-schemas cid))
                                              spec2 (if (:schema spec) spec
                                                        (assoc spec :schema (or sc (:schema spec))))]
                                          [cid (make-node cid spec2)])))
                       head (if-let [h (:decision-head rm)]
                              (if (:schema h) h (decision/make-head h))
                              (decision/make-head))
                       prov-cols (into {} (for [[cid cs] (or (:channel-provenance rm) {})]
                                            [cid (if (set? cs) cs (set cs))]))]
                   {:rm rm :rid rid :members members :channels chans :head head :prov-cols prov-cols}))
                 regions-raw)
         ;; reserve explicit slots
         cs1 (reduce
              (fn [csm {:keys [rid rm]}]
                (if-let [sp (get initial-slots rid)]
                  (let [csm (if-let [ms (:meta sp)]
                              (reserve-slot csm (long ms) (cs/request-key :meta rid nil 0))
                              csm)]
                    (reduce (fn [csm [cid slots]]
                              (reduce (fn [csm [b slot]]
                                        (reserve-slot csm (long slot)
                                                      (cs/request-key :channel rid cid b)))
                                      csm (map-indexed vector slots)))
                            csm (:channels sp)))
                  csm))
              cs0 region-meta)
         missing-meta
         (for [{:keys [rid]} region-meta
               :when (nil? (get-in initial-slots [rid :meta]))]
           {:kind :meta :region-id rid})
         missing-chans
         (for [{:keys [rid channels]} region-meta
               cid (sort-keys (keys channels))
               :let [blocks (cs/block-count (:K (get channels cid)))
                     explicit (get-in initial-slots [rid :channels cid])]
               b (range blocks)
               :when (nil? explicit)]
           {:kind :channel :region-id rid :channel-id cid :block-index b})
         missing-reqs (vec (sort-by (fn [{:keys [kind region-id channel-id block-index]}]
                                      [(if (= kind :meta) 0 1) (pr-str region-id)
                                       (pr-str (or channel-id :meta)) (long (or block-index 0))])
                                    (concat missing-meta missing-chans)))
         [cs2 allocs] (if (seq missing-reqs)
                        (cs/allocate-requests cs1 missing-reqs)
                        [cs1 []])
         alloc-key (into {} (for [a allocs] [(:key a) (:slot a)]))
         ;; build region maps (without placement resolution yet)
         regions0
         (into {}
               (for [{:keys [rm rid members channels head prov-cols]} region-meta]
                 (let [meta-slot (or (get-in initial-slots [rid :meta])
                                     (get alloc-key (cs/request-key :meta rid nil 0)))
                       ch-slots
                       (into {}
                             (for [[cid node] channels
                                   :let [blocks (cs/block-count (:K node))
                                         explicit (get-in initial-slots [rid :channels cid])
                                         slots (if explicit
                                                 (mapv long explicit)
                                                 (mapv #(get alloc-key
                                                             (cs/request-key :channel rid cid %))
                                                       (range blocks)))]]
                               [cid slots]))
                       schema-map (or (:schema-hashes rm)
                                      {:lattice (schema/lattice-schema-hash channels)
                                       :decision (schema/digest (:schema head))})]
                   [rid {:id rid :members (ids/sorted-ids members)
                         :birth-event (long (or (:birth-event rm) 0))
                         :inactivity-count (long (or (:inactivity-count rm) 0))
                         :channels channels
                         :channel-slots ch-slots
                         :meta-slot meta-slot
                         :decision-head head
                         :channel-provenance (into {} (for [[cid cols] prov-cols]
                                                        [cid (set cols)]))
                         :placement (placement-option (assoc rm :members members) cols nil)
                         :schema-hashes schema-map
                         :archived? false :parent-region-id nil}])))
         affgraph (aff/init-graph (or initial-edges []))
         affmap (into {} (for [[pair e] (:edges affgraph)] [pair e]))
         ;; resolve initial placements using actual affinity map
         region-spec-by-id (into {} (for [rm regions-raw] [(:id rm) rm]))
         regions-1
         (into {}
               (for [rid (sort-ids (keys regions0))]
                 (let [r (get regions0 rid)
                       rm (get region-spec-by-id rid)
                       p (placement-option (assoc rm :members (:members r)) cols affmap)]
                   [rid (assoc r :placement p)])))
         regions
         (loop [rids (sort-ids (keys regions-1)) occ #{} out regions-1]
           (if-let [rid (first rids)]
             (let [p (get-in out [rid :placement])]
               (if-not (:placement-valid? p)
                 (recur (rest rids) occ out)
                 (let [raw (long (:placement-raw-cell p))
                       assigned (if (contains? occ raw) (life/nearest-free-cell raw occ) raw)
                       p2 (cond-> (assoc p :placement-raw-cell raw :placement-cell assigned)
                            (nil? (:placement-candidate-cell p))
                            (assoc :placement-candidate-cell raw))]
                   (recur (rest rids) (conj occ assigned)
                          (assoc-in out [rid :placement] p2)))))
             out))
         channel-schemas (merge global-schemas
                                (into {} (for [[rid r] regions
                                               [cid node] (:channels r)]
                                           [cid (:schema node)])))
         id->spec (into {} (map (juxt :rid identity) []))
         region-ids-from-opts (set (map :id regions-raw))
         birth-counters
         (into {} (for [{:keys [columns counter]} (or initial-birth-counters [])]
                    [(ids/sorted-ids (vec columns)) (long (or counter 0))]))
         merge-counters
         (into {} (for [[[a b] n] (or initial-merge-counters {})]
                    [(region-pair a b) (long n)]))
         split-counters
         (into {}
               (for [[rid counter] (or initial-split-counters {})]
                 (let [r (get regions rid)
                       p (and r (split-partition (:members r) cols affgraph 1))]
                   (when p [rid [p (long counter)]]))))
         split-counters (into {} (remove (comp nil? val) split-counters))
         initial-scope (or initial-scope-mappings {})
         state
         {:seed seed
          :observation-epoch 0 :stream-event-index 0
          :region-map-epoch 0 :output-epoch 0
          :ids reg2
          :columns cols
          :atom->col atom->col
          :active-columns #{}
          :regions regions
          :archived-regions {}
          :archived-channels {}
          :archived-snapshots []
          :affinity affgraph
          :codespace cs2
          :pending {}
          :birth-counters birth-counters
          :merge-counters merge-counters
          :split-counters split-counters
          :scope-mappings (or (:scope-mappings initial-scope)
                              (ids/make-scope-table))
          :provenance (prov/make-provenance)
          :ledger []
          :remap-ledger []
          :candidates {}
          :channel-schemas channel-schemas
          :channel-calibration {}
          :consumer-remap {}
          :bridge (bridge/make-bridge {:enabled? false})
          :position-schedule (vec (or position-schedule []))
          :rng-registry {:sampling {:seed seed :state seed}
                         :birth-jitter {:seed (+ 1 seed) :state (+ 1 seed)}
                         :slot-allocation {:seed (+ 2 seed) :state (+ 2 seed)}
                         :arbiter {:seed seed :state seed}
                         :calibration {:seed (+ 3 seed) :state (+ 3 seed)}
                         :bootstrap {:seed 20261217 :state 20261217}}
          :last-event-index 0
          :initialized? true}]
     state)))

;; --- slot / transfer helpers ------------------------------------------------

(defn- alloc-slots-for-channel!
  [state rid cid node]
  (let [blocks (cs/block-count (:K node))
        reqs (vec (for [b (range blocks)]
                    {:kind :channel :region-id rid :channel-id cid :block-index b}))
        [cs' allocs] (cs/allocate-requests (:codespace state) reqs)
        slots (mapv :slot (sort-by :block-index allocs))]
    [(assoc state :codespace cs')
     slots
     (vec (for [a (sort-by :block-index allocs)]
            {:kind :slot-alloc :from {}
             :to {:region-id rid :channel-id cid :slot (:slot a)
                  :block-index (:block-index a)}
             :schema-hashes {} :state-transfer {:mode :fresh}}))]))


(defn- tombstone-region-slots
  "Tombstone meta and channel slots for a retired region. Returns [state entries out-epoch-change]."
  ([state rid] (tombstone-region-slots state rid (get-in state [:regions rid])))
  ([state rid r]
   (let [r (or r (get-in state [:regions rid]))
         cs0 (:codespace state)
         entries (volatile! [])
         out-changed (volatile! false)
         schema-hashes
         (fn [cs-map]
           {:lattice (get-in r [:schema-hashes :lattice] "")
            :decision (get-in r [:schema-hashes :decision] "")
            :output (schema/output-schema-hash (:version cs-map) (:capacity cs-map)
                                               (:slot-width cs-map))})
         tomb (fn [cs key from-map]
                (if-let [slot (get-in cs [:owners key])]
                  (let [sh (schema-hashes cs)
                        from (assoc from-map :slot slot)
                        cs' (cs/tombstone-slot cs slot :kind :slot-retire
                                               :from from
                                               :to {}
                                               :schema-hashes sh
                                               :state-transfer {:mode :archive
                                                                :summary {:region-id rid}})]
                    (vreset! out-changed true)
                    (vswap! entries conj
                            {:kind :slot-retire :from from :to {}
                             :schema-hashes sh
                             :state-transfer {:mode :archive
                                              :summary {:region-id rid}}})
                    cs')
                  cs))]
     (let [cs1 (if r
                 (let [cs1 (tomb cs0 (cs/request-key :meta rid nil 0) {:region-id rid})]
                   (reduce (fn [cs cid]
                             (let [slots (get-in r [:channel-slots cid])]
                               (reduce (fn [cs [b _slot]]
                                         (tomb cs (cs/request-key :channel rid cid b)
                                               {:region-id rid :channel-id cid
                                                :block-index b}))
                                       cs (map-indexed vector slots))))
                           cs1 (sort-keys (keys (:channel-slots r)))))
                 cs0)]
       [(assoc state :codespace cs1) (vec @entries) @out-changed]))))

(defn- remove-col-edges [affg col]
  (let [pairs (vec (for [[pair _] (:edges affg)
                         :when (some #(= col %) pair)] pair))]
    (reduce (fn [a pair]
              (let [a (aff/unschedule-public a pair)]
                (let [[x y] pair]
                  (-> a
                      (update :edges dissoc pair)
                      (update-in [:adj x] disj y)
                      (update-in [:adj y] disj x)))))
            affg pairs)))

(defn- merge-regions
  "Merge retired region into survivor. Returns [state entries output? incompat?]."
  [state survivor-id retired-id t]
  (let [s (get-in state [:regions survivor-id])
        d (get-in state [:regions retired-id])
        members (ids/sorted-ids (concat (:members s) (:members d)))
        entries (volatile! [])
        incompat (volatile! [])
        regs1 (assoc (dissoc (:regions state) retired-id)
                     survivor-id
                     (assoc s :members members))
        state1 (assoc state :regions regs1)
        state2 (update state1 :columns
                       (fn [cols]
                         (into cols (for [m (:members d)
                                          :when (contains? cols m)]
                                      [m (assoc (get cols m) :region-id survivor-id)]))))
        state3 (update state2 :ids ids/retire-region retired-id)
        state4 (assoc-in state3 [:archived-regions retired-id]
                         (assoc d :archived? true :retired-epoch t))
        n-eff (+ (count (:members s)) (count (:members d)))
        out-hash (fn [st]
                   (let [csm (:codespace st)]
                     (schema/output-schema-hash (:version csm) (:capacity csm)
                                                (:slot-width csm))))
        ;; merge channels lexicographically for deterministic transfers/ledger
        state5
        (reduce
         (fn [st cid]
           (let [dnode (get-in d [:channels cid])
                 snode (get-in st [:regions survivor-id :channels cid])]
             (if snode
               (let [[combined status] (belief/combine-nodes snode dnode)
                     sh {:lattice (schema/digest (:schema snode))
                         :decision (get-in s [:schema-hashes :decision] "")
                         :output (out-hash st)}]
                 (if (= status :combined)
                   (do
                     (vswap! entries conj
                             {:kind :merge
                              :from {:region-id retired-id :channel-id cid}
                              :to {:region-id survivor-id :channel-id cid}
                              :schema-hashes sh
                              :state-transfer {:mode :combine
                                               :summary {:n-eff n-eff}}})
                     (-> st
                         (assoc-in [:regions survivor-id :channels cid] combined)
                         (assoc-in [:archived-channels [retired-id cid]]
                                   (belief/archive-node dnode))))
                   (do
                     (vswap! incompat conj
                             {:channel-id cid :reason :schema-incompatible
                              :survivor-schema-digest (schema/digest (:schema snode))
                              :retired-schema-digest (schema/digest (:schema dnode))})
                     (vswap! entries conj
                             {:kind :merge
                              :from {:region-id retired-id :channel-id cid}
                              :to {:region-id survivor-id :channel-id cid}
                              :schema-hashes sh
                              :state-transfer {:mode :archive
                                               :summary {:incompatible_state_retained true}}})
                     (assoc-in st [:archived-channels [retired-id cid]]
                               (belief/archive-node dnode)))))
               (let [[st' slots alloc-entries]
                     (alloc-slots-for-channel! st survivor-id cid dnode)
                     st'' (-> st'
                              (assoc-in [:regions survivor-id :channels cid] dnode)
                              (assoc-in [:regions survivor-id :channel-slots cid] slots))]
                 (vswap! entries conj
                         {:kind :merge
                          :from {:region-id retired-id :channel-id cid}
                          :to {:region-id survivor-id :channel-id cid}
                          :schema-hashes {:lattice (schema/digest (:schema dnode))
                                          :decision ""
                                          :output (out-hash st)}
                          :state-transfer {:mode :copy :summary {:moved true}}})
                 (doseq [e alloc-entries] (vswap! entries conj e))
                 (assoc-in st'' [:archived-channels [retired-id cid]]
                           (belief/archive-node dnode))))))
         state4 (sort-keys (keys (:channels d))))
        ;; decision head combine
        [head' head-status] (decision/combine-heads (:decision-head s) (:decision-head d))
        state6 (if (= head-status :combined)
                 (assoc-in state5 [:regions survivor-id :decision-head] head')
                 state5)
        _ (if (= head-status :combined)
            (vswap! entries conj
                    {:kind :merge
                     :from {:region-id retired-id :channel-id :decision-head}
                     :to {:region-id survivor-id :channel-id :decision-head}
                     :schema-hashes {:decision (schema/digest (:schema (:decision-head s)))
                                     :lattice "" :output ""}
                     :state-transfer {:mode :combine
                                      :summary {:n-a (:visits (:decision-head s))
                                                :n-b (:visits (:decision-head d))}}})
            (do
              (vswap! incompat conj
                      {:channel-id :decision-head :reason :schema-incompatible
                       :survivor-schema-digest (schema/digest (:schema (:decision-head s)))
                       :retired-schema-digest (schema/digest (:schema (:decision-head d)))})
              (vswap! entries conj
                      {:kind :merge
                       :from {:region-id retired-id :channel-id :decision-head}
                       :to {:region-id survivor-id :channel-id :decision-head}
                       :schema-hashes {:decision (schema/digest (:schema (:decision-head s)))
                                       :lattice "" :output ""}
                       :state-transfer {:mode :archive
                                        :summary {:incompatible_state_retained true}}})))
        ;; tombstone retired slots (meta + channels)
        [state7 tomb-entries out-changed] (tombstone-region-slots state6 retired-id d)
        _ (doseq [e tomb-entries] (vswap! entries conj e))
        ;; archive retired decision head
        state8 (assoc state7 :archived-regions
                      (assoc-in (:archived-regions state7) [retired-id :decision-head]
                                (decision/archive-head (:decision-head d))))
        state9 (update state8 :consumer-remap assoc retired-id survivor-id)
        state10 (assoc-in state9 [:regions survivor-id :schema-hashes]
                          {:lattice (schema/lattice-schema-hash
                                     (get-in state9 [:regions survivor-id :channels]))
                           :decision (schema/digest
                                      (:schema (get-in state9 [:regions survivor-id :decision-head])))})
        _ (when (seq @incompat)
            (vswap! entries conj
                    {:kind :merge
                     :from {:region-id retired-id}
                     :to {:region-id survivor-id}
                     :schema-hashes {}
                     :state-transfer {:mode :archive
                                      :summary {:incompatible_state_retained true
                                                :records @incompat}}}))]
    [state10 (vec @entries)
     (boolean (or out-changed (seq @entries))) (seq @incompat)]))

;; --- commit -----------------------------------------------------------------

(defn- next-event-index [state] (inc (long (:observation-epoch state 0))))

(defn- update-channel!
  [state rid cid outcome]
  (let [node (get-in state [:regions rid :channels cid])
        pred (belief/predictive node)
        ckal (get-in state [:channel-calibration [rid cid]] (cal/make-benchmark-channel-cal))
        ckal' (case (:type node)
                :count (cal/benchmark-count-step ckal (:mean pred) (:variance pred) outcome)
                :binary (let [q (belief/predictive-probs node)
                              idx (if (or (= outcome true) (= outcome 1)) 1 0)]
                          (cal/benchmark-cat-step ckal q idx))
                (:categorical :binned)
                (let [q (belief/predictive-probs node)]
                  (cal/benchmark-cat-step ckal q (long outcome)))
                ckal)
        node' (belief/update-node node outcome)]
    (-> state
        (assoc-in [:regions rid :channels cid] node')
        (assoc-in [:channel-calibration [rid cid]] ckal'))))

(defn- entity-active-column [state ident]
  (or (get-in state [:columns ident :id])
      (get-in state [:atom->col ident])))

(defn commit
  "Commit one event batch atomically. Returns new state; throws deterministic
  errors leaving the input state unchanged."
  [state event]
  (let [t (next-event-index state)
        ev (input/validate-event (assoc event :event-index t))
        ledger (volatile! [])
        region-map-change (volatile! false)
        output-change (volatile! false)
        touched-regions (volatile! #{})
        touch-region! (fn [rid] (vswap! touched-regions conj rid))
        add-entry! (fn [e] (vswap! ledger conj e))
        ;; Step 3a: due scheduler
        st0 (update state :affinity aff/process-due-at t)
        ;; Step 3b: process observations, pending atoms, active columns
        obs (vec (:observations ev))
        obs-by-ident (reduce (fn [m o] (assoc m (:entity-id o) o)) {} obs)
        ;; evict pending entries < t-19
        pending0 (reduce (fn [m [atom evs]]
                           (let [evs2 (vec (filter #(>= (long %) (- t life/col-birth-window -1)) evs))]
                             (if (seq evs2) (assoc m atom evs2) (dissoc m atom))))
                         (:pending st0) (:pending st0))
        [st1 active-cols new-pending]
        (reduce (fn [[st ac pend] [ident o]]
                  (if-let [cid (entity-active-column st ident)]
                    [st (conj ac cid) pend]
                    (let [evs (conj (vec (get pend ident [])) t)]
                      [st ac (assoc pend ident evs)])))
                [st0 #{} pending0] obs-by-ident)
        ;; column birth-ready atoms are deferred to birth phase; store pending
        st1 (assoc st1 :pending new-pending)
        active-cols (set active-cols)
        ;; pair updates using active existing columns
        [aff1 touched-count] (aff/touch-pairs (:affinity st1) active-cols (:hints ev) t)
        st2 (assoc st1 :affinity aff1)
        ;; update column activity/inactivity counters
        cols-updated
        (into {}
              (for [[cid c] (:columns st2)]
                (let [active? (contains? active-cols cid)
                      ac (if active? 0 (inc (long (:inactivity-count c 0))))]
                  [cid (assoc c :inactivity-count ac
                              :last-active-event (if active? t (:last-active-event c))
                              :active? active?)])))
        st2 (-> st2 (assoc :columns cols-updated)
                (assoc :active-columns active-cols))
        ;; region inactivity counters (before deaths) based on active members
        regs0 (:regions st2)
        regs1 (into {}
                    (for [[rid r] regs0
                          :let [act? (boolean (some active-cols (:members r)))]]
                      [rid (assoc r :inactivity-count
                                  (if act? 0 (inc (long (:inactivity-count r 0)))))]))
        st2 (assoc st2 :regions regs1)
        ;; --- PHASE 1: DEATH ------------------------------------------------
        dead-cols (sort-ids (for [[cid c] (:columns st2)
                                  :when (>= (long (:inactivity-count c 0)) life/col-death-patience)]
                              cid))
        ;; kill columns
        [st3 _]
        (reduce (fn [[st _] cid]
                  (let [c (get-in st [:columns cid])
                        rid (:region-id c)
                        st (-> st
                               (update :columns dissoc cid)
                               (update :atom->col dissoc (:atom c))
                               (update :ids ids/retire-col cid)
                               (update :affinity remove-col-edges cid)
                               (assoc-in [:archived-regions [:column cid]] (assoc c :archived? true :retired-epoch t)))]
                    (let [st (if rid
                               (do
                                 (touch-region! rid)
                                 (vswap! region-map-change (constantly true))
                                 (if (contains? (:regions st) rid)
                                   (let [members (vec (remove #(= cid %) (get-in st [:regions rid :members])))]
                                     (assoc-in st [:regions rid :members] members))
                                   st))
                               st)]
                      (add-entry! {:kind :death :from {:column-id cid :region-id rid}
                                   :to {} :phase-rank 0
                                   :state-transfer {:mode :archive :summary {:column-id cid}}})
                      [st true])))
                [st2 false] dead-cols)
        ;; region deaths: empty members or inactivity >=200
        dead-regions (sort-ids (for [[rid r] (:regions st3)
                                     :let [empty? (empty? (:members r))
                                           inactive? (>= (long (:inactivity-count r 0)) life/region-death-patience)]
                                     :when (or empty? inactive?)]
                                 rid))
        [st4 _]
        (reduce (fn [[st _] rid]
                  (let [r (get-in st [:regions rid])
                        [st tomb-entries out?] (tombstone-region-slots st rid)
                        st (update st :regions dissoc rid)
                        st (update st :ids ids/retire-region rid)
                        st (assoc-in st [:archived-regions rid]
                                     (-> r
                                         (assoc :archived? true :retired-epoch t
                                                :decision-head
                                                (decision/archive-head (:decision-head r)))))
                        st (reduce (fn [st [cid node]]
                                     (assoc-in st [:archived-channels [rid cid]]
                                               (belief/archive-node node)))
                                   st (:channels r))]
                    (vswap! region-map-change (constantly true))
                    (when out? (vreset! output-change true))
                    (add-entry! {:kind :death :from {:region-id rid} :to {}
                                 :phase-rank 0
                                 :state-hashes {} :state-transfer {:mode :archive
                                                                   :summary {:region-id rid}}})
                    (doseq [e tomb-entries] (add-entry! (assoc e :phase-rank 0)))
                    (let [st (update st :columns
                                     (fn [cols]
                                       (reduce (fn [cs cid]
                                                 (if (contains? cs cid)
                                                   (assoc-in cs [cid :region-id] nil)
                                                   cs))
                                               cols (:members r))))]
                      [st true])))
                [st3 false] dead-regions)
        ;; --- PHASE 2: BIRTH ------------------------------------------------
        ;; column births from pending >=2, excluding atoms now owned
        ready-atoms (vec (sort-atoms (for [[atom evs] (:pending st4)
                                           :when (and (>= (count evs) life/col-birth-min-obs)
                                                      (not (get (:atom->col st4) atom)))]
                                       atom)))
        [st5 new-cols]
        (reduce (fn [[st allocated] atom]
                  (let [evs (get-in st [:pending atom])
                        sl (get-in st [:columns (get (:atom->col st) atom) :slice] [0])
                        [cid st] (ids/alloc-col st)
                        obs0 (get obs-by-ident atom)
                        slice (vec (or (:features obs0) (:slice obs0) sl))
                        pos (life/normalize3 (or (:position obs0) [1.0 0.0 0.0]))
                        col {:id cid :atom atom :slice slice :position pos
                             :visit-weight 1.0 :birth-event t :inactivity-count 0
                             :region-id nil :active? true :last-active-event t}
                        st (-> st
                               (assoc-in [:columns cid] col)
                               (assoc-in [:atom->col atom] cid)
                               (update :pending dissoc atom))]
                    (vswap! region-map-change (constantly true))
                    (add-entry! {:kind :birth :from {} :to {:column-id cid}
                                 :phase-rank 1
                                 :state-transfer {:mode :fresh :summary {:atom atom}}})
                    [(assoc-in st [:columns cid] col) (conj allocated cid)]))
                [st4 []] ready-atoms)
        ;; region births: ungrouped columns active-edge connected components
        ungrouped (sort-ids (for [[cid c] (:columns st5)
                                  :when (nil? (:region-id c))] cid))
        comps (aff/active-edge-components (:affinity st5) ungrouped)
        qualifying (vec (for [comp comps
                              :when (and (>= (count comp) life/min-region-cols)
                                         (>= (aff/mean-active-affinity (:affinity st5) comp t)
                                             life/region-enter))]
                          comp))
        qset (set (map (fn [c] (sort-ids c)) qualifying))
        old-bc (:birth-counters st5)
        new-bc (into {}
                     (for [[k v] old-bc
                           :let [kk (sort-ids k)]
                           :when (contains? qset kk)]
                       [kk (inc (long v))]))
        new-bc (reduce (fn [m c] (assoc m c (max 1 (long (get m c 0))))) new-bc qset)
        birth-eligible (sort-id-vectors (for [[k v] new-bc :when (>= (long v) life/birth-patience)] k))
        new-bc (apply dissoc new-bc birth-eligible)
        st5 (assoc st5 :birth-counters new-bc)
        [st6 born-regions]
        (reduce (fn [[st born] members]
                  (let [[rid st] (ids/alloc-region st)
                        meta-req [{:kind :meta :region-id rid}]
                        [cs' allocs] (cs/allocate-requests (:codespace st) meta-req)
                        meta-slot (:slot (first allocs))
                        r {:id rid :members (ids/sorted-ids members)
                           :birth-event t :inactivity-count 0 :channels {}
                           :channel-slots {} :meta-slot meta-slot
                           :decision-head (decision/make-head)
                           :channel-provenance {}
                           :placement {:placement-valid? false :placement-raw-cell nil
                                       :placement-cell nil :placement-candidate-cell nil
                                       :placement-stable-counter 0 :placement-pending? true}
                           :schema-hashes {:lattice (schema/lattice-schema-hash {})
                                           :decision (schema/decision-schema-hash)}
                           :archived? false :parent-region-id nil}
                        st (-> st
                               (assoc-in [:regions rid] r)
                               (assoc :codespace cs')
                               (update :columns
                                       (fn [cols] (into cols (for [cid members]
                                                               [cid (assoc (get cols cid) :region-id rid)])))))
                        _ (vswap! region-map-change (constantly true))
                        _ (vreset! output-change true)
                        _ (add-entry! {:kind :birth :from {} :to {:region-id rid :slot meta-slot}
                                       :phase-rank 1
                                       :state-transfer {:mode :fresh :summary {:members members}}})
                        _ (add-entry! {:kind :slot-alloc :from {}
                                       :to {:region-id rid :slot meta-slot :block-index 0}
                                       :phase-rank 1
                                       :state-transfer {:mode :fresh}})]
                    [st (conj born rid)]))
                [st5 []] birth-eligible)
        ;; --- PHASE 3: MERGE ------------------------------------------------
        active-rids (sort-ids (keys (:regions st6)))
        region-of-col (into {} (for [[rid r] (:regions st6) cid (:members r)] [cid rid]))
        cross-pairs (->> (:edges (:affinity st6))
                         (keep (fn [[[a b] _]]
                                 (let [ra (get region-of-col a) rb (get region-of-col b)]
                                   (when (and ra rb (not= ra rb)) (region-pair ra rb)))))
                         distinct)
        ;; compute eligible pairs with current counters
        [st7 merge-candidates]
        (let [oldmc (:merge-counters st6)
              candidates (for [pair (sort-by pr-str (distinct cross-pairs))
                               :let [[ra rb] pair
                                     inter (aff/inter-region-affinity (:affinity st6)
                                                                       (get-in st6 [:regions ra :members])
                                                                       (get-in st6 [:regions rb :members]) t)]
                               :when (>= inter life/merge-link)]
                           [pair inter])
              candset (set (map first candidates))
              ;; old counters for pairs no longer eligible are dropped; touched pairs defer
              counters'
              (reduce (fn [m [pair inter]]
                        (let [[ra rb] pair
                              touched? (or (contains? @touched-regions ra)
                                           (contains? @touched-regions rb))]
                          (if touched?
                            (if-let [old (get oldmc pair)]
                              (assoc m pair (long old))
                              m)
                            (assoc m pair (inc (long (get oldmc pair 0)))))))
                      {} candidates)
              eligible-raw (for [[pair inter] candidates
                                 :let [[ra rb] pair
                                       touched? (or (contains? @touched-regions ra)
                                                    (contains? @touched-regions rb))
                                       cnt (long (get counters' pair 0))]
                                 :when (and (not touched?) (>= cnt life/merge-patience))]
                             {:pair pair :inter inter :counter cnt})]
          [(assoc st6 :merge-counters counters') eligible-raw])
        st7 (assoc st7 :merge-counters
                   (into {} (for [[pair cnt] (:merge-counters st7)]
                              [pair cnt])))
        st8
        (loop [st st7 elig (vec (sort-by (fn [{:keys [pair inter]}]
                                           [(- (double inter)) (mapv pr-str pair)])
                                         merge-candidates))]
          (if-let [{:keys [pair inter]} (first elig)]
            (let [[ra rb] pair]
              (if-not (and (contains? (:regions st) ra) (contains? (:regions st) rb))
                (recur st (rest elig))
                (let [inter-now (aff/inter-region-affinity (:affinity st)
                                                           (get-in st [:regions ra :members])
                                                           (get-in st [:regions rb :members]) t)]
                  (if (< inter-now life/merge-link)
                    (recur st (rest elig))
                    (let [ra-r (get-in st [:regions ra]) rb-r (get-in st [:regions rb])
                          [surv ret] (let [ca (count (:members ra-r)) cb (count (:members rb-r))]
                                       (cond (> ca cb) [ra rb]
                                             (> cb ca) [rb ra]
                                             :else (if (<= (compare (pr-str ra) (pr-str rb)) 0)
                                                     [ra rb] [rb ra])))
                          oldmc (:merge-counters st)
                          [st1 entries out? incompat?] (merge-regions st surv ret t)]
                      (vswap! region-map-change (constantly true))
                      (when out? (vreset! output-change true))
                      (doseq [e entries] (add-entry! (assoc e :phase-rank 2)))
                      (touch-region! surv)
                      (let [counters (reduce dissoc oldmc
                                             (filter (fn [pair]
                                      (or (or (some #(= surv %) pair) (some #(= ret %) pair))))
                                    (keys oldmc)))
                            ;; inherit max counters for new survivor pairs
                            other-rids (remove #(= surv %) (keys (:regions st1)))
                            counters2
                            (reduce (fn [cm cr]
                                      (let [inter2 (aff/inter-region-affinity (:affinity st1)
                                                                              (get-in st1 [:regions surv :members])
                                                                              (get-in st1 [:regions cr :members]) t)
                                            i1 (get oldmc (region-pair surv cr) 0)
                                            i2 (get oldmc (region-pair ret cr) 0)
                                            inherited (max (long i1) (long i2))]
                                        (if (and (>= inter2 life/merge-link) (pos? (long inherited)))
                                          (assoc cm (region-pair surv cr) inherited)
                                          cm)))
                                    counters other-rids)
                            new-elig (for [[pair cnt] counters2
                                           :let [[a b] pair
                                                 ia (aff/inter-region-affinity (:affinity st1)
                                                                               (get-in st1 [:regions a :members])
                                                                               (get-in st1 [:regions b :members]) t)]
                                           :when (and (not= a b)
                                                      (contains? (:regions st1) a)
                                                      (contains? (:regions st1) b)
                                                      (>= ia life/merge-link)
                                                      (>= cnt life/merge-patience)
                                                      (not= pair [ra rb]))]
                                       {:pair pair :inter ia :counter cnt})]
                        (recur (assoc st1 :merge-counters counters2)
                               (vec (sort-by (fn [{:keys [pair inter]}]
                                               [(- (double inter)) (mapv pr-str pair)])
                                             (concat (remove #(= (:pair %) pair) elig)
                                                     new-elig))))))))))
            st))
        ;; --- PHASE 4: SPLIT ------------------------------------------------
        active-rids (sort-ids (keys (:regions st8)))
        split-info (vec (for [rid active-rids
                              :let [r (get-in st8 [:regions rid])
                                    part (split-partition (:members r) (:columns st8) (:affinity st8) t)
                                    old (get (:split-counters st8) rid)]]
                          [rid part old]))
        ;; update split counters first
        split-counters-new
        (reduce (fn [m [rid part [old-part old-cnt]]]
                  (if-not part
                    m
                    (let [same? (and old-part (= part old-part))
                          cnt (if same? (inc (long old-cnt)) 1)]
                      (assoc m rid [part cnt]))))
                {} split-info)
        split-eligible (sort-by (fn [[rid _]] (pr-str rid))
                                (for [[rid part old] split-info
                                      :let [cnt (long (get-in split-counters-new [rid 1] 0))]
                                      :when (and part (not (contains? @touched-regions rid))
                                                 (>= cnt life/split-patience))]
                                  [rid part]))
        st9
        (reduce
         (fn [st [rid partition]]
           (let [r (get-in st [:regions rid])
                 comps (vec partition)
                 survivor (first (sort-by (fn [c] [(- (count c)) (mapv pr-str c)]) comps))
                 siblings (vec (remove #(= survivor %) (sort-by #(mapv pr-str %) comps)))
                 survset (set survivor)
                 prov-cols (or (:channel-provenance r)
                               (into {} (for [cid (keys (:channels r))]
                                          [cid (set (:members r))])))
                 sib-data
                 (vec (for [comp siblings]
                        (let [child-cols (set comp)
                              copied (vec (for [[cid node] (:channels r)
                                                :let [pv (set (get prov-cols cid #{}))]
                                                :when (and (seq pv) (set/subset? pv child-cols))]
                                            [cid node]))
                              fresh (vec (for [[cid node] (:channels r)
                                               :let [pv (set (get prov-cols cid #{}))]
                                               :when (and (seq (set/intersection pv child-cols))
                                                          (seq (set/intersection pv survset)))]
                                           cid))]
                          {:comp comp :copied copied :fresh fresh})))
                 [st sib-ids]
                 (reduce (fn [[st ids] _]
                           (let [[nid st] (ids/alloc-region st)]
                             [st (conj ids nid)]))
                         [st []] sib-data)
                 sib-chans (mapv (fn [sd]
                                   (merge (into {} (:copied sd))
                                          (into {} (for [cid (:fresh sd)]
                                                     [cid (get-in r [:channels cid])]))))
                                 sib-data)
                 req-list (vec (concat
                                (for [sid sib-ids]
                                  {:kind :meta :region-id sid})
                                (for [[sid chans] (map vector sib-ids sib-chans)
                                      cid (sort-by pr-str (keys chans))
                                      :let [node (get chans cid)]
                                      b (range (cs/block-count (:K node)))]
                                  {:kind :channel :region-id sid :channel-id cid
                                   :block-index b})))
                 [cs' allocs] (if (seq req-list)
                                (cs/allocate-requests (:codespace st) req-list)
                                [(:codespace st) []])
                 alloc-map (into {} (for [a allocs] [(:key a) (:slot a)]))
                 sib-exclusive (set (mapcat (fn [sd] (map first (:copied sd))) sib-data))
                 surv-exclusive? (fn [cid]
                                   (seq (set/intersection (set (get prov-cols cid #{}))
                                                          survset)))
                 drop-cids (vec (for [cid (keys (:channels r))
                                      :when (and (contains? sib-exclusive cid)
                                                 (not (surv-exclusive? cid)))]
                                  cid))
                 old-slots-to-drop (select-keys (:channel-slots r) drop-cids)
                 st (assoc-in st [:regions rid]
                              (assoc r
                                     :members (ids/sorted-ids survivor)
                                     :channels (apply dissoc (:channels r) drop-cids)
                                     :channel-slots (apply dissoc (:channel-slots r) drop-cids)))
                 st (update st :columns
                            (fn [cols] (into cols (for [cid survivor]
                                                    [cid (assoc (get cols cid) :region-id rid)]))))
                 st (assoc st :codespace cs')
                 st (reduce
                     (fn [st [sid sd]]
                       (let [meta-slot (get alloc-map (cs/request-key :meta sid nil 0))
                             copied (into {}
                                          (for [[cid node] (:copied sd)]
                                            [cid node]))
                             fresh (into {}
                                         (for [cid (:fresh sd)
                                               :let [node (get-in r [:channels cid])
                                                     schema (or (:schema node)
                                                                (get (:channel-schemas st) cid))]]
                                           [cid (assoc (belief/make-channel-node schema)
                                                       :partial-channel-split true
                                                       :partial_channel_split true)]))
                             channels (merge copied fresh)
                             ch-slots (into {}
                                            (for [[cid node] channels
                                                  :let [blocks (cs/block-count (:K node))]]
                                              [cid (mapv #(get alloc-map
                                                               (cs/request-key :channel sid cid %))
                                                         (range blocks))]))
                             sr {:id sid :members (ids/sorted-ids (:comp sd))
                                 :birth-event t :inactivity-count 0
                                 :channels channels :channel-slots ch-slots
                                 :meta-slot meta-slot
                                 :decision-head (decision/make-head)
                                 :channel-provenance
                                 (into {} (for [[cid cols] prov-cols]
                                            [cid (set/intersection (set cols)
                                                                   (set (:comp sd)))]))
                                 :placement {:placement-valid? false :placement-raw-cell nil
                                             :placement-cell nil :placement-candidate-cell nil
                                             :placement-stable-counter 0 :placement-pending? true}
                                 :schema-hashes
                                 {:lattice (schema/lattice-schema-hash channels)
                                  :decision (schema/decision-schema-hash)}
                                 :archived? false :parent-region-id rid}]
                         (vswap! region-map-change (constantly true))
                         (vreset! output-change true)
                         (vswap! ledger conj {:kind :split
                                              :from {:region-id rid :slot (:meta-slot r)}
                                              :to {:region-id sid :slot meta-slot}
                                              :phase-rank 3
                                              :state-transfer {:mode :fresh
                                                               :summary {:component (:comp sd)}}})
                         (when meta-slot
                           (vswap! ledger conj {:kind :slot-alloc :from {}
                                                :to {:region-id sid :slot meta-slot :block-index 0}
                                                :phase-rank 3
                                                :state-transfer {:mode :fresh}}))
                         (doseq [cid (sort-keys (keys channels))
                                 :let [node (get channels cid)
                                       slots (get ch-slots cid)]]
                           (doseq [[b slot] (map-indexed vector slots)]
                             (vswap! ledger conj
                                     {:kind :slot-alloc :from {}
                                      :to {:region-id sid :channel-id cid
                                           :slot slot :block-index b}
                                      :schema-hashes
                                      {:lattice (schema/digest (:schema node))
                                       :decision (get-in sr [:schema-hashes :decision])
                                       :output (schema/output-schema-hash
                                                (:version (:codespace st))
                                                (:capacity (:codespace st))
                                                (:slot-width (:codespace st)))}
                                      :phase-rank 3
                                      :state-transfer
                                      {:mode (if (contains? copied cid) :copy :fresh)
                                       :summary {:partial-channel-split
                                                 (contains? fresh cid)}}})))
                         (-> st
                             (assoc-in [:regions sid] sr)
                             (update :columns
                                     (fn [cols]
                                       (into cols (for [cid (:comp sd)]
                                                    [cid (assoc (get cols cid)
                                                                :region-id sid)])))))))
                     st (map vector sib-ids sib-data))
                 [st drop-entries]
                 (reduce (fn [[st es] [cid slots]]
                           (reduce (fn [[st es] [b slot]]
                                     (let [from {:region-id rid :channel-id cid
                                                 :slot slot :block-index b}
                                           sh {:lattice (schema/digest
                                                         (:schema (get-in r [:channels cid])))
                                               :decision (get-in r [:schema-hashes :decision] "")
                                               :output (schema/output-schema-hash
                                                        (:version (:codespace st))
                                                        (:capacity (:codespace st))
                                                        (:slot-width (:codespace st)))}
                                           st (update st :codespace cs/tombstone-slot slot
                                                      :kind :slot-retire
                                                      :from from :to {}
                                                      :schema-hashes sh)]
                                       [st (conj es {:kind :slot-retire
                                                     :from from
                                                     :to {} :schema-hashes sh
                                                     :phase-rank 3
                                                     :state-transfer {:mode :archive}})]))
                                   [st es] (map-indexed vector slots)))
                         [st []] old-slots-to-drop)
                 _ (when (seq drop-entries)
                     (vreset! output-change true)
                     (doseq [e drop-entries] (vswap! ledger conj e)))
                 st (-> st
                        (update :archived-snapshots conj
                                {:kind :split :region-id rid :epoch t :snapshot r})
                        (assoc-in [:regions rid :schema-hashes]
                                  {:lattice (schema/lattice-schema-hash
                                             (get-in st [:regions rid :channels]))
                                   :decision (schema/digest
                                              (:schema (get-in st [:regions rid :decision-head])))}))]
             (do (vswap! region-map-change (constantly true)) st)))
         st8 split-eligible)
        ;; reset split counters for split/merged modified regions
        st9 (assoc st9 :split-counters split-counters-new)
        ;; --- PHASE 5: PLACEMENT -------------------------------------------
        [st10 _]
        (let [rids (sort-ids (keys (:regions st9)))
              affmap (into {} (for [[pair e] (:edges (:affinity st9))] [pair e]))
              upd (vec (for [rid rids
                             :let [r (get-in st9 [:regions rid])
                                   cand (if (seq (:members r))
                                          (life/placement-candidate (:members r) (:columns st9) affmap)
                                          0)
                                   [p status] (life/update-placement-state (:placement r) cand)]]
                         {:rid rid :p p :status status :raw (:placement-raw-cell p)}))
              committers (vec (sort-by (comp pr-str :rid)
                                       (filter #(contains? #{:immediate :commit} (:status %)) upd)))
              non-comm (filter #(not (contains? #{:immediate :commit} (:status %))) upd)
              committer-set (set (map :rid committers))
              ;; apply non-comm updates first
              st (reduce (fn [st {:keys [rid p]}] (assoc-in st [:regions rid :placement] p)) st9 non-comm)
              ;; occupancy excludes committing regions so swaps/vacated cells resolve
              occ0 (set (keep (fn [[rid r]]
                                (when-not (contains? committer-set rid)
                                  (let [p (:placement r)]
                                    (when (:placement-valid? p) (:placement-cell p)))))
                              (:regions st)))
              [st _]
              (reduce (fn [[st occ] {:keys [rid raw status]}]
                        (let [raw (long raw)
                              assigned (if (contains? occ raw)
                                         (life/nearest-free-cell raw occ)
                                         raw)
                              displaced? (not= assigned raw)
                              p (life/apply-placement-address
                                 (get-in st [:regions rid :placement]) raw assigned displaced?)
                              _ (vswap! region-map-change (constantly true))
                              _ (add-entry! {:kind :placement
                                             :from {:region-id rid}
                                             :to {:region-id rid :cell assigned}
                                             :phase-rank 4
                                             :state-transfer {:mode :copy
                                                              :summary {:raw-cell raw
                                                                        :cell assigned
                                                                        :displaced displaced?}}})]
                          [(assoc-in st [:regions rid :placement] p)
                           (conj occ assigned)]))
                      [st occ0] committers)]
          [st (vec committers)])
        ;; --- channel observations / lazy attach / decision updates ---------
        st11
        (reduce (fn [st ce]
                  (let [rid (:region-id ce) cid (:channel-id ce) outcome (:outcome ce)
                        r (get-in st [:regions rid])]
                    (if-not r
                      st
                      (if (get-in st [:regions rid :channels cid])
                        (update-channel! st rid cid outcome)
                        (let [schema-map (or (:schema ce)
                                             (get (:channel-schemas st) cid)
                                             (get-in st [:regions rid :channels cid :schema]))]
                          (if-not schema-map
                            (throw (ex-info "lazy channel attach missing schema"
                                            {:error :missing-channel-schema :channel-id cid}))
                            (let [schema-map (cond-> schema-map
                                               (nil? (:channel-id schema-map))
                                               (assoc :channel-id cid))
                                  node (belief/make-channel-node schema-map)
                                  blocks (cs/block-count (:K node))
                                  reqs (vec (for [b (range blocks)]
                                              {:kind :channel :region-id rid
                                               :channel-id cid :block-index b}))
                                  [cs' allocs] (cs/allocate-requests (:codespace st) reqs)
                                  allocs (vec (sort-by :block-index allocs))
                                  slots (mapv :slot allocs)
                                  st (-> st
                                         (assoc :codespace cs')
                                         (assoc-in [:regions rid :channels cid] node)
                                         (assoc-in [:regions rid :channel-slots cid] slots)
                                         (assoc-in [:channel-schemas cid] (:schema node))
                                         (assoc-in [:regions rid :schema-hashes :lattice]
                                                   (schema/lattice-schema-hash
                                                    (assoc (get-in st [:regions rid :channels]) cid node))))
                                  _ (vreset! output-change true)
                                  _ (vswap! region-map-change (constantly true))]
                              (doseq [a allocs]
                                (vswap! ledger conj
                                        {:kind :slot-alloc :from {}
                                         :to {:region-id rid :channel-id cid
                                              :slot (:slot a)
                                              :block-index (long (:block-index a))}
                                         :schema-hashes
                                         {:lattice (schema/lattice-schema-hash
                                                    (assoc (get-in st [:regions rid :channels]) cid node))
                                          :decision (schema/digest
                                                     (:schema (get-in st [:regions rid :decision-head])))
                                          :output (schema/output-schema-hash
                                                   (:version cs') (:capacity cs') (:slot-width cs'))}
                                         :state-transfer {:mode :fresh}}))
                              (update-channel! st rid cid outcome))))))))
                st10 (:channel-events ev))
        ;; scalar channels map update existing region channels
        st12
        (reduce (fn [st [cid outcome]]
                  (reduce (fn [st rid]
                            (if (get-in st [:regions rid :channels cid])
                              (update-channel! st rid cid outcome)
                              st))
                          st (sort-ids (keys (:regions st)))))
                st11 (:channels ev))
        ;; inert decision head updates for all candidates
        st13 (update st12 :candidates
                     (fn [cands]
                       (into {} (for [[cid head] cands]
                                  [cid (if (:archived? head) head (decision/inert-advance head t))]))))
        ;; position schedule updates (applied after placement check before next event)
        st14
        (let [updates (filter #(= t (long (:at % 0))) (:position-schedule st13))]
          (if (empty? updates)
            st13
            (reduce (fn [st up]
                      (reduce (fn [st [cid pos]]
                                (if (contains? (:columns st) cid)
                                  (assoc-in st [:columns cid :position] (life/normalize3 pos))
                                  st))
                              st (:positions up)))
                    st13 updates)))
        ;; epochs and ledger
        rm-inc (if @region-map-change 1 0)
        out-inc (if @output-change 1 0)
        new-rm (+ (long (:region-map-epoch st14)) rm-inc)
        new-out (+ (long (:output-epoch st14)) out-inc)
        entries (vec (sort-by ledger-key @ledger))
        entries (mapv (fn [e]
                        (merge {:ledger-version 1
                                :tx-id t
                                :region-map-epoch new-rm
                                :output-epoch new-out
                                :kind (:kind e)
                                :from (:from e)
                                :to (:to e)
                                :schema-hashes (or (:schema-hashes e) {})
                                :state-transfer (or (:state-transfer e) {:mode :keep :summary {}})
                                :code-space-version (:version (:codespace st14))}
                               (dissoc e :phase-rank)))
                      entries)
        st15 (-> st14
                 (update :observation-epoch + 1)
                 (update :stream-event-index + 1)
                 (assoc :region-map-epoch new-rm :output-epoch new-out)
                 (update :ledger into entries)
                 (update :remap-ledger into entries)
                 (assoc :last-event-index t)
                 (assoc :last-merged-ledger-count (count entries)))]
    ;; initialize split counters for newly born split partitions? no
    (into {} st15)))

(defn expand-codespace
  "Explicit versioned code-space expansion amendment on a state. Tombstones old
  slots, allocates requested new-version slots, records code-space-expand remap
  entries, and bumps the output epoch. Request opts same as
  holon.region.codespace/expand-codespace."
  ([state opts] (expand-codespace state opts (:tx-id opts 0)))
  ([state opts tx-id]
   (let [cs0 (:codespace state)
         old-version (long (:version cs0))
         [cs' allocs] (cs/expand-codespace cs0 opts)
         new-version (long (:version cs'))
         out-epoch (inc (long (:output-epoch state 0)))
         entry {:ledger-version 1
                :tx-id (long tx-id)
                :region-map-epoch (long (:region-map-epoch state 0))
                :output-epoch out-epoch
                :kind :code-space-expand
                :from {:code-space-version old-version}
                :to {:code-space-version new-version}
                :schema-hashes {:output (schema/output-schema-hash
                                         (:version cs') (:capacity cs') (:slot-width cs'))}
                :state-transfer {:mode :copy :summary {:expanded true}}
                :code-space-version new-version}
         slot-entries (vec (for [a allocs]
                             {:ledger-version 1
                              :tx-id (long tx-id)
                              :region-map-epoch (long (:region-map-epoch state 0))
                              :output-epoch out-epoch
                              :kind :slot-alloc
                              :from {}
                              :to {:region-id (:region-id a)
                                   :channel-id (:channel-id a)
                                   :slot (:slot a)
                                   :block-index (:block-index a)}
                              :schema-hashes {}
                              :state-transfer {:mode :fresh}
                              :code-space-version new-version}))
         entries (vec (concat [entry] slot-entries))]
     (-> state
         (assoc :codespace cs' :output-epoch out-epoch)
         (update :ledger into entries)
         (update :remap-ledger into entries)))))

(defn step [state event] (commit state event))
