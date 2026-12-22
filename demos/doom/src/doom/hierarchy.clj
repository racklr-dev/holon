(ns doom.hierarchy
  "Opt-in Doom adapter wiring for the generic hierarchy stage plus read-only
  diagnostics summaries. All Doom-side mapping stays here; the engine under
  holon remains domain-generic. Default sensorimotor runs are unchanged."
  (:require [doom.sensorimotor :as sm]
            [holon.columns.temporal-memory :as tm]
            [holon.sensorimotor.runtime :as rt]))

(set! *unchecked-math* true)

(def arm "sensorimotor-hierarchy")

(def apical-input-size 16)

(def config
  "Pre-registered Doom hierarchy config: engine defaults except
  :min-basin-size 1 so the adapter's at-most-three grounded phase states can
  form a metastable partition. Other values stay at engine defaults."
  {:enabled? true
   :min-basin-size 1})

(defn opt-in-config
  "Normalize an adapter :hierarchy option: nil/false disabled, true uses the
  fixed Doom config, maps merge over it; other values pass through for
  deterministic engine validation."
  [opt]
  (cond
    (nil? opt) nil
    (false? opt) nil
    (true? opt) config
    (map? opt) (merge config opt)
    :else opt))

(defn- active-config [hcfg]
  (when-not (and (map? hcfg) (false? (:enabled? hcfg)))
    hcfg))

(defn- reinit-tm-apical [htm apical]
  (tm/sequence-memory (assoc (:params htm)
                             :apical-input-size (long apical))))

(defn- wrap-episode-env [env-spec]
  {:initial (:initial env-spec)
   :observe (:observe env-spec)
   :step
   (fn [env-map action-ctx]
     (let [fresh? (boolean (:episode-start? env-map))
           env-in (if fresh?
                    (assoc env-map :step 0 :episode-raw-reward 0.0)
                    env-map)
           res ((:step env-spec) env-in action-ctx)
           ended? (boolean (or (:terminal? res) (:truncated? res)))]
       (cond-> res
         ended? (assoc-in [:env :episode-start?] true))))})

(defn runtime-opts
  "Build runtime options for one Doom scenario/session, applying the opt-in
  hierarchy config, goal-block TM apical width and optional cross-episode
  continuation env wrapper."
  [scenario session {:keys [seed hierarchy episode-reset? model] :as opts}]
  (let [ro (sm/runtime-opts scenario session {:seed seed :model model})
        hcfg (active-config (opt-in-config hierarchy))
        apical (or (:apical-input-size opts) apical-input-size)]
    (cond-> ro
      (some? hcfg) (assoc-in [:config :hierarchy] hcfg)
      (some? hcfg) (update-in [:initial :htm] reinit-tm-apical apical)
      episode-reset? (update :env wrap-episode-env))))

(defn make-runtime
  "Construct the opt-in hierarchy Doom runtime over a scenario/session.
  Default options match doom.sensorimotor/make-runtime."
  ([scenario session] (make-runtime scenario session {}))
  ([scenario session opts]
   (rt/make-runtime (runtime-opts scenario session opts))))

(defn- level-summary [level]
  {:level (:level level)
   :kind (:kind level)
   :basin-count (count (get-in level [:basin-map :basin->micros] {}))
   :option-count (count (:options level))
   :option-kinds (frequencies (map :kind (:options level)))
   :transition-rows (count (get-in level [:semimarkov :transition-counts] {}))
   :failure-count (reduce + 0.0
                          (vals (get-in level [:semimarkov :failure-counts] {})))
   :damage-total (reduce + 0.0
                         (vals (get-in level [:semimarkov :damage-totals] {})))
   :current (select-keys (:current level)
                         [:basin :option :target :sojourn :kind])
   :confidence (select-keys (:confidence level)
                            [:efe-margin :efe-confidence
                             :planning-uncertainty :visits])})

(defn- duration-node-stats [node]
  (let [shape (double (:shape node 1.0))
        rate (double (:rate node 1.0))
        mean (+ 1.0 (/ shape rate))
        var (/ (* shape (+ rate 1.0)) (* rate rate))]
    {:mean mean
     :upper (max 1 (long (Math/ceil (+ mean (* 2.0 (Math/sqrt var))))))
     :observations (long (:observations node 0))}))

(defn- duration-summary [levels]
  (let [nodes (mapcat (fn [level]
                        (vals (get-in level [:semimarkov :durations] {})))
                      (rest levels))
        stats (map duration-node-stats nodes)
        n (count stats)
        means (map :mean stats)]
    {:nodes n
     :observations (reduce + 0 (map :observations stats))
     :mean (if (pos? n) (/ (reduce + 0.0 means) (double n)) 0.0)
     :max-mean (if (pos? n) (reduce max 0.0 means) 0.0)
     :max-upper (if (pos? n) (reduce max 0 (map :upper stats)) 0)}))

(defn- spawn-summary [h]
  (let [spawn (:spawn h {})
        rejected (:rejected spawn [])]
    {:candidates (count (:candidates spawn []))
     :rejected-count (count rejected)
     :rejected-reasons (frequencies (mapcat :reasons rejected))
     :last-result (:last-result spawn)}))

(defn- stat-counts [stats]
  (into {}
        (for [k [:spawns :splits :merges :interrupts :relabels :consolidations
                 :boundary-crossings :events-processed :top-down-applied]]
          [k (long (get stats k 0))])))

(defn- model-total [levels counts-key]
  (reduce + 0.0
          (map #(reduce + 0.0
                        (vals (get-in % [:semimarkov counts-key] {})))
               levels)))

(defn hierarchy-summary
  "Read-only summary of a runtime hierarchy coordinator map."
  [h]
  (let [levels (:levels h [])]
    {:level-count (count levels)
     :max-level (dec (count levels))
     :levels (mapv level-summary levels)
     :stats (stat-counts (:stats h {}))
     :failure-count (model-total levels :failure-counts)
     :damage-total (model-total levels :damage-totals)
     :durations (duration-summary levels)
     :spawn (spawn-summary h)
     :shock (select-keys (:shock h {}) [:shock-count :cusum-state])}))

(defn goal-block-summary
  "Read-only summary of hierarchy goal-ID registry and active goal-block SDRs
  for learning diagnostics."
  [h]
  (when h
    (let [gids (:goal-ids h {})
          sdrs (:goal-sdrs h {})
          by-level (into (sorted-map)
                         (for [[lvl bits] sdrs]
                           [(long lvl) (count bits)]))]
      {:width (long (:width gids 0))
       :active-bits (long (:active-bits gids 0))
       :next-slot (long (:next-slot gids 0))
       :active-ids (count (:id->slot gids {}))
       :archived-ids (count (:archived gids {}))
       :goal-levels (count (filter pos? (vals by-level)))
       :sdr-bits-total (reduce + 0 (vals by-level))
       :sdr-bits-by-level by-level})))

(defn habitual-stats
  "Habitual confidence, selectivity and greedy/chosen agreement from a
  decision map (runtime :decision)."
  [decision]
  (let [prop (:habitual-proposal decision)
        probs (sort > (mapv (comp double val) (:probs prop {})))
        top (double (or (first probs) 0.0))
        gap (if (>= (count probs) 2)
              (- top (double (second probs)))
              0.0)
        greedy (:greedy-action prop)
        chosen (:action decision)]
    {:selectivity top
     :gap gap
     :confidence (double (or (get-in decision [:selection :weights :habitual])
                             0.0))
     :agreed? (and (some? greedy) (some? chosen)
                   (= (long greedy) (long chosen)))}))
