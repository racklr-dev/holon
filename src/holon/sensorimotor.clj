(ns holon.sensorimotor
  "Unified sensorimotor contract schemas and shared descriptors.

  Default-off and additive: no engine defaults change. Provides the single
  feature-space/block descriptor, action-space descriptor, versioned
  observation/state schemas and closed-loop stage order shared by sensory
  adapters, SP/TM, regions/beliefs/EFE, policy/Q/arbiter and telemetry.
  Higher-level loops and checkpoint/restore live in the dedicated stage
  integrations and the synthetic vertical slice."
  (:require [holon.agent.hierarchical-inference :as hierarchical-inference]
            [holon.agent.hierarchy-validation :as hierarchy-validation]
            [holon.arrays :as arrays]
            [holon.sdr :as sdr]
            [holon.sensory :as sensory]))

(set! *unchecked-math* true)

(def schema-version 1)
(def observation-schema-version 1)
(def state-schema-version 1)
(def closed-loop-stages
  [:perceive :fuse :spatial-pooler :temporal-memory :regions-belief
   :decision :act :learn :efference-copy])

(defn- fail! [msg data] (sensory/fail! msg data))

(defn- mask-words [n]
  (long-array (quot (+ (long n) 63) 64)))

(defn- set-mask-bit! [^longs words ^long bit]
  (aset words (quot bit 64)
        (bit-or (aget words (quot bit 64)) (bit-shift-left 1 (mod bit 64)))))

(defn- descriptor-masks [order blocks]
  (let [masks (reduce (fn [m id]
                        (let [mod (:modality (get blocks id))]
                          (if (contains? m mod) m
                              (assoc m mod (mask-words (count order))))))
                      {} order)]
    (doseq [i (range (count order))
            :let [id (nth order i)
                  mod (:modality (get blocks id))]]
      (set-mask-bit! (get masks mod) i))
    masks))

(defn- canonical-block-descriptor [b]
  (let [id (:id b) width (:width b) kind (or (:kind b) :bits)
        modality (or (:modality b) :unspecified)]
    (when-not (keyword? id) (fail! "block descriptor needs keyword :id" {:block b}))
    (when-not (sensory/positive-int? width)
      (fail! "block descriptor needs positive :width" {:block b}))
    (when-not (keyword? modality)
      (fail! "block descriptor :modality must be keyword" {:block b}))
    (when-not (contains? #{:bits :scalar} kind)
      (fail! "block descriptor :kind must be :bits or :scalar" {:block b}))
    {:id id :kind kind :width (long width) :modality modality}))

(defn- check-block-descriptors [blocks]
  (when-not (sequential? blocks)
    (fail! "feature blocks must be a sequence" {:blocks blocks}))
  (let [bs (mapv canonical-block-descriptor blocks)
        ids (mapv :id bs)]
    (when (not= (count ids) (count (distinct ids)))
      (fail! "duplicate feature block id" {:ids ids}))
    bs))

(defn- assign-block-offsets [bs]
  (reduce (fn [[off m] b]
            (let [b' (assoc b :offset off)]
              [(+ (long off) (long (:width b')))
               (assoc m (:id b') b')]))
          [0 {}] bs))

(defn feature-space-descriptor
  "Canonical shared feature-space descriptor from ordered block descriptors
  {:id :width :kind? :modality?}. Offsets are disjoint and sequential."
  [blocks]
  (let [bs (check-block-descriptors blocks)
        [n by-id] (assign-block-offsets bs)
        order (mapv :id bs)
        masks (descriptor-masks order by-id)]
    {:schema-version schema-version
     :n (long n)
     :block-order order
     :blocks by-id
     :modalities (vec (sort-by str (keys masks)))
     :modality-masks masks}))

(defn features-space->descriptor
  "Convert an existing holon.agent.features space map into the shared
  descriptor (bits/scalar blocks ordered by offset; modality :unspecified)."
  [space]
  (let [bs (->> (vals (:blocks space))
                (sort-by :offset)
                (mapv (fn [b] {:id (:id b) :kind (:kind b) :width (:width b)
                               :modality (or (:modality b) :unspecified)})))
        desc (feature-space-descriptor bs)]
    (when-not (= (long (:n desc)) (long (:n space)))
      (fail! "feature space width mismatch" {:descriptor (:n desc) :space (:n space)}))
    desc))

(defn observation-feature-descriptor
  "Shared descriptor for a canonical sensory observation (plus optional extra
  block descriptors such as scalar needs blocks)."
  ([obs] (observation-feature-descriptor obs []))
  ([obs extra-blocks]
   (let [obs (sensory/validate-observation obs)
         blocks (vec (for [id (:block-order obs)]
                       {:id id
                        :width (get-in obs [:blocks id :width])
                        :modality (get-in obs [:blocks id :modality])}))
         blocks (into blocks extra-blocks)]
     (feature-space-descriptor blocks))))

(defn- validate-action-groups [groups]
  (when-not (and (sequential? groups) (seq groups))
    (fail! "action space needs non-empty groups" {:groups groups}))
  (let [gs (mapv (fn [g]
                   (when-not (and (keyword? (:id g))
                                  (sensory/positive-int? (:actions g)))
                     (fail! "action group needs keyword :id and positive :actions"
                            {:group g}))
                   {:id (:id g) :actions (long (:actions g))})
                 groups)
        ids (mapv :id gs)]
    (when (not= (count ids) (count (distinct ids)))
      (fail! "duplicate action group id" {:ids ids}))
    gs))

(def default-action-bits 12)

(defn- assign-action-offsets [gs bits]
  (reduce (fn [[action-off bit-off m out] g]
            (let [na (long (:actions g))
                  g' (assoc g :offset (long action-off)
                            :bit-offset (long bit-off)
                            :bit-width (* na (long bits)))]
              [(+ (long action-off) na)
               (+ (long bit-off) (* na (long bits)))
               (assoc m (:id g') g') (conj out g')]))
          [0 0 {} []] gs))

(defn action-space
  "Shared action-space descriptor from ordered groups [{:id keyword
  :actions positive-int} ...] with disjoint action index ranges and disjoint
  multi-bit action SDR code blocks per action. Options map (second arity):
  :bits-per-action positive integer (default 12, recommended 8-16). Each
  action occupies a disjoint block of bits-per-action active bits at
  :bit-offset + action*bits-per-action, so wrong actions share no bits."
  ([groups] (action-space groups {}))
  ([groups {:keys [bits-per-action] :or {bits-per-action default-action-bits}}]
   (when-not (and (integer? bits-per-action) (pos? (long bits-per-action)))
     (fail! "action-space :bits-per-action must be a positive integer"
            {:bits-per-action bits-per-action}))
   (let [gs (validate-action-groups groups)
         bits (long bits-per-action)
         [n-actions n-bits by-id gs'] (assign-action-offsets gs bits)]
     {:schema-version schema-version
      :modality :action
      :bits-per-action bits
      :action-count (long n-actions)
      :n (long n-bits)
      :groups gs'
      :block-order (mapv :id gs)
      :blocks by-id})))

(defn joint-action-count
  "Number of joint action combinations across all action-space groups."
  ^long [aspace]
  (reduce * 1 (map #(long (:actions %)) (:groups aspace))))

(defn decode-joint-action
  "Decode a joint action index in [0, joint-action-count) to per-group action
  indices (row-major, last group fastest)."
  [aspace ^long idx]
  (let [gs (vec (reverse (:groups aspace)))
        n (joint-action-count aspace)]
    (when-not (and (integer? idx) (<= 0 (long idx) (dec n)))
      (fail! "joint action index out of range" {:index idx :joint-actions n}))
    (loop [r (long idx) gs gs out []]
      (if (empty? gs)
        (vec (reverse out))
        (let [sz (long (:actions (first gs)))
              a (mod r sz)
              q (quot r sz)]
          (recur q (rest gs) (conj out a)))))))

(defn action-vector [aspace actions]
  (let [gs (:groups aspace)
        acts (cond
               (map? actions) (mapv #(get actions (:id %)) gs)
               (sequential? actions) (vec actions)
               :else (fail! "actions must be a map or sequence" {:actions actions}))]
    (when-not (= (count acts) (count gs))
      (fail! "action vector length mismatch" {:groups (count gs) :actions acts}))
    (mapv (fn [g a]
            (when-not (and (integer? a) (<= 0 (long a) (dec (long (:actions g)))))
              (fail! "action index out of range"
                     {:group (:id g) :action a :actions (:actions g)}))
            (long a))
          gs acts)))

(defn encode-action-sdr
  "Sorted efference-copy multi-bit action SDR: for each action group the
  selected action activates its full disjoint bit block
  [bit-offset + action*bits-per-action, + bits-per-action)."
  ^longs [aspace actions]
  (let [acts (action-vector aspace actions)
        bits (long (:bits-per-action aspace))]
    (sdr/sdr (for [i (range (count acts))
                   :let [g (nth (:groups aspace) i)
                         base (+ (long (:bit-offset g))
                                 (* (long (nth acts i)) bits))]
                   j (range bits)]
               (+ base (long j))))))

(defn decode-action-sdr
  "Decode one shared action-space SDR back into action indices per group.
  Requires exactly one full action bit block active per group."
  [aspace ^longs bits]
  (let [gs (:groups aspace)
        n (long (:n aspace))
        code-bits (long (:bits-per-action aspace))
        sorted (vec (sort (distinct bits)))]
    (when-not (and (= (count sorted) (count bits))
                   (every? #(and (integer? %) (<= 0 (long %) (dec n))) bits))
      (fail! "action SDR bits must be distinct and in bounds"
             {:width n :bits (vec bits)}))
    (mapv (fn [g]
            (let [off (long (:bit-offset g))
                  width (long (:bit-width g))
                  end (+ off width)
                  hits (filterv #(<= off (long %) (dec end)) sorted)]
              (when (empty? hits)
                (fail! "action SDR missing active block for group"
                       {:group (:id g) :hits (vec hits)}))
              (let [first-bit (long (first hits))
                    action (quot (- first-bit off) code-bits)
                    block-start (+ off (* action code-bits))
                    expected (vec (range block-start (+ block-start code-bits)))]
                (when-not (and (>= action 0) (< action (long (:actions g)))
                               (= (vec hits) expected))
                  (fail! "action SDR must activate one full action block per group"
                         {:group (:id g) :hits (vec hits) :action action}))
                (long action))))
          gs)))

(defn- check-numeric-map [label m]
  (when-not (and (map? m) (every? keyword? (keys m))
                 (every? sensory/finite? (vals m)))
    (fail! "observation numeric map malformed" {:field label :value m})))

(defn- previous-action-record [aspace previous-action]
  (when (and aspace (some? previous-action))
    (let [acts (action-vector aspace previous-action)]
      {:actions acts :sdr (encode-action-sdr aspace acts)
       :width (long (:n aspace))})))

(defn encode-observation
  "Combine a canonical sensory observation with previous-action efference
  copy, need/drive scalars and attention focus into the versioned shared
  sensorimotor observation schema. Optional opts key :sensory-validated? true
  is an internal fast path when the caller already holds a canonical sensory
  observation from the pipeline; public callers keep default validation."
  [sensory-obs {:keys [action-space previous-action needs drives attention
                       drive-features sensory-validated?]
                :or {needs {} drives {} attention {}}}]
  (let [obs (if sensory-validated?
              sensory-obs
              (sensory/validate-observation sensory-obs))]
    (check-numeric-map :needs needs)
    (check-numeric-map :drives drives)
    (when-not (and (map? attention)
                   (or (nil? (:focus attention)) (sequential? (:focus attention))))
      (fail! "observation attention must be a map with sequential focus"
             {:attention attention}))
    (cond-> {:schema-version observation-schema-version
             :step (long (:step obs))
             :sensory obs
             :previous-action (previous-action-record action-space previous-action)
             :needs (into {} (for [[k v] needs] [k (double v)]))
             :drives (into {} (for [[k v] drives] [k (double v)]))
             :attention attention}
      (some? drive-features) (assoc :drive-features drive-features))))

(defn- valid-previous-action? [pa]
  (or (nil? pa)
      (and (map? pa) (sequential? (:actions pa))
           (sdr/sdr? (:sdr pa)) (sensory/positive-int? (:width pa)))))

(defn validate-observation
  "Validate a shared sensorimotor observation schema."
  [obs]
  (when-not (and (map? obs) (= observation-schema-version (:schema-version obs)))
    (fail! "unsupported sensorimotor observation schema" {:observation obs}))
  (let [s (:sensory obs)]
    (when-not (and (map? s) (= sensory/schema-version (:schema-version s)))
      (fail! "sensorimotor observation needs canonical sensory observation"
             {:sensory s}))
    (when-not (valid-previous-action? (:previous-action obs))
      (fail! "previous-action must be nil or a valid action map"
             {:observation obs})))
  obs)

(def state-keys
  "Required top-level keys of a closed-loop sensorimotor state snapshot."
  [:schema-version :step :observation :htm :regions :beliefs :decision
   :habitual :attention :credit :telemetry])

(def integrated-state-keys
  "Optional unified-loop state blocks owned by the agent integration:
  drive/need features, ranked priority agenda, curiosity/intrinsic motivation,
  grounded state/outcome bridge, short-term skill tables and logged reward
  channels. Present blocks are validated against their schema versions."
  [:need-values :drive-features :agenda :curiosity :curiosity-bonus
   :grounding :skill :credit-channels :credit-reward :hierarchy
   :inference])

(defn- finite-number? [x]
  (and (number? x)
       (let [d (double x)] (and (= d d) (< (Math/abs d) Double/POSITIVE_INFINITY)))))

(defn- check-need-values! [state k]
  (when-let [values (get state k)]
    (when-not (and (map? values)
                   (every? keyword? (keys values))
                   (every? finite-number? (vals values)))
      (fail! (str "state " k " must be a keyword->finite-number map")
             {k values}))))

(defn- check-drive-features! [state]
  (when (some? (:drive-features state))
    (let [df (:drive-features state)]
      (when-not (and (map? df) (map? (:needs df)) (map? (:drives df))
                     (finite-number? (:total-drive df))
                     (map? (:log-preference df)))
        (fail! "state :drive-features malformed" {:drive-features df})))))

(defn- check-agenda! [state]
  (when (some? (:agenda state))
    (let [a (:agenda state)]
      (when-not (and (map? a) (= 1 (:schema-version a))
                     (integer? (:tick a)) (not (neg? (long (:tick a))))
                     (map? (:entries a)))
        (fail! "state :agenda malformed" {:agenda a})))))

(defn- check-curiosity! [state]
  (when (some? (:curiosity state))
    (let [c (:curiosity state)]
      (when-not (and (map? c) (= 1 (:schema-version c))
                     (map? (:visits c)) (integer? (:total-visits c)))
        (fail! "state :curiosity malformed" {:curiosity c}))))
  (when (some? (:curiosity-bonus state))
    (when-not (and (finite-number? (:curiosity-bonus state))
                   (not (neg? (double (:curiosity-bonus state)))))
      (fail! "state :curiosity-bonus must be finite non-negative"
             {:curiosity-bonus (:curiosity-bonus state)}))))

(defn- valid-factored-schema? [schema]
  (and (= :factored (:mode schema))
       (sequential? (:modalities schema))
       (seq (:modalities schema))
       (every? (fn [m]
                 (and (map? m) (some? (:id m))
                      (integer? (:K m)) (pos? (long (:K m)))))
               (:modalities schema))))

(defn- valid-outcome-schema? [schema]
  (and (map? schema)
       (case (:schema-version schema)
         1 true
         2 (valid-factored-schema? schema)
         false)))

(defn- check-grounding! [state]
  (when (some? (:grounding state))
    (let [g (:grounding state)]
      (when-not (and (map? g) (map? (:registry g))
                     (= 1 (get-in g [:registry :schema-version]))
                     (valid-outcome-schema? (:outcome-schema g)))
        (fail! "state :grounding malformed" {:grounding g})))))

(defn- valid-skill-table? [t]
  (and (map? t) (= 1 (:schema-version t))
       (= :short-term-skill (:kind t))
       (sequential? (:counts t)) (sequential? (:means t))))

(defn- check-skill! [state]
  (when (some? (:skill state))
    (let [tables (:skill state)]
      (when-not (and (map? tables) (every? valid-skill-table? (vals tables)))
        (fail! "state :skill tables malformed" {:skill tables})))))

(defn- check-habitual-pending! [state]
  (when (some? (:habitual-pending state))
    (let [p (:habitual-pending state)]
      (when-not (and (map? p) (sequential? (:phi p))
                     (integer? (:action p))
                     (finite-number? (:reward p)))
        (fail! "state :habitual-pending malformed" {:habitual-pending p})))))

(defn- check-credit! [state]
  (when (some? (:credit-channels state))
    (let [ch (:credit-channels state)]
      (when-not (and (map? ch)
                     (every? keyword? (keys ch))
                     (every? #(or (nil? %) (finite-number? %)) (vals ch)))
        (fail! "state :credit-channels malformed" {:credit-channels ch}))))
  (when (some? (:credit-reward state))
    (when-not (finite-number? (:credit-reward state))
      (fail! "state :credit-reward must be finite" {:credit-reward (:credit-reward state)}))))

(defn- check-hierarchy! [state]
  (when (some? (:hierarchy state))
    (hierarchy-validation/validate-coordinator (:hierarchy state))))

(defn- check-inference! [state]
  (when (some? (:inference state))
    (hierarchical-inference/validate-state (:inference state))))

(defn- validate-integrated-state [state]
  (check-need-values! state :need-values)
  (check-need-values! state :prev-need-values)
  (doseq [check [check-drive-features! check-agenda! check-curiosity!
                 check-grounding! check-skill! check-credit!
                 check-habitual-pending! check-hierarchy! check-inference!]]
    (check state)))

(defn validate-state
  "Validate the versioned whole-loop state schema. Stage substructures are
  documented in docs/SENSORIMOTOR-ARCHITECTURE.md and owned by their stages."
  [state]
  (when-not (and (map? state) (= state-schema-version (:schema-version state)))
    (fail! "unsupported sensorimotor state schema" {:state state}))
  (doseq [k state-keys]
    (when-not (contains? state k)
      (fail! "sensorimotor state missing key" {:key k})))
  (when-not (and (integer? (:step state)) (not (neg? (long (:step state)))))
    (fail! "sensorimotor state :step must be a non-negative integer"
           {:step (:step state)}))
  (validate-observation (:observation state))
  (validate-integrated-state state)
  state)


(defn snapshot-state
  "Build an independent deep-copied snapshot of a validated whole-loop state.
  Primitive arrays in observations/columns/TM/SP/scope/region state are
  cloned; immutable values and callback specs are shared. Later steps on the
  original cannot mutate the snapshot."
  [state]
  (validate-state state)
  (arrays/clone-value state))

(defn restore-state
  "Restore an independent whole-loop state from snapshot-state output. The
  snapshot itself is not retained or mutated by later steps."
  [snapshot]
  (validate-state snapshot)
  (arrays/clone-value snapshot))


(defn sorted-sdr
  "Canonical sorted/deduplicated SDR long-array over shared bit indices."
  ^longs [bits]
  (sdr/sdr bits))
