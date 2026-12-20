(ns holon.agent.hierarchy-telemetry
  "Derived telemetry summary for hierarchy coordinator state (read-only).")

(set! *unchecked-math* true)

(defn- selected-risk [level]
  (let [res (get-in level [:cache :efe])
        terms (get-in res [:candidate-scores (:chosen res) :terms])]
    {:failure-risk (double (:failure-risk terms 0.0))
     :expected-damage (double (:expected-damage terms 0.0))
     :risk-penalty (double (:risk-penalty terms 0.0))}))

(defn- summarize-level [idx level]
  {:level (long idx) :kind (:kind level)
   :current-basin (get-in level [:current :basin])
   :current-micro (get-in level [:current :micro])
   :option (get-in level [:current :option])
   :target (get-in level [:current :target])
   :sojourn (long (get-in level [:current :sojourn] 0))
   :confidence (select-keys (:confidence level)
                            [:efe-margin :planning-uncertainty :visits
                             :efe-confidence])
   :risk (selected-risk level)
   :stats (:stats level)})

(defn- summarize-topdown [td]
  {:source-level (:source-level td)
   :target-level (:target-level td)
   :option (:option td)
   :target-basin (:target-basin td)
   :support (count (:V td))
   :precision-raw (double (:precision-raw td 0.0))
   :precision-effective (double (:precision-effective td 0.0))
   :attenuation (:attenuation td)
   :updated-tick (:updated-tick td)})

(defn- goal-summary [coord]
  {:width (get-in coord [:goal-ids :width])
   :next-slot (get-in coord [:goal-ids :next-slot] 0)
   :active (count (get-in coord [:goal-ids :id->slot]))
   :archived (count (get-in coord [:goal-ids :archived]))})

(defn- stats-summary [stats]
  {:spawns (:spawns stats 0) :splits (:splits stats 0)
   :merges (:merges stats 0) :interrupts (:interrupts stats 0)
   :relabels (:relabels stats 0)
   :consolidations (:consolidations stats 0)
   :boundary-crossings (:boundary-crossings stats 0)
   :events-processed (:events-processed stats 0)
   :top-down-applied (:top-down-applied stats 0)})

(defn- consolidation-summary [coord]
  {:next-due-tick (get-in coord [:consolidation :next-due-tick])
   :interval (get-in coord [:consolidation :interval])
   :last-result (get-in coord [:consolidation :last-result])
   :last-consolidation (get-in coord [:consolidation :last-consolidation])})

(defn- failure-damage-summary [levels]
  (reduce (fn [{:keys [failures damage]} level]
            (let [m (:semimarkov level)]
              {:failures (+ failures (reduce + 0.0
                                             (vals (:failure-counts m {}))))
               :damage (+ damage (reduce + 0.0
                                         (vals (:damage-totals m {}))))}))
          {:failures 0.0 :damage 0.0} levels))

(defn- level-summaries [levels]
  (mapv (fn [[i l]] (summarize-level i l))
        (map-indexed vector levels)))

(defn- active-summary [coord]
  (let [active (:active coord)]
    {:active-level (:top-level active)
     :active-basin (:basin active)
     :active-option (:option active)
     :active-target (:target active)
     :top-level-option
     (get-in coord [:levels (or (:top-level active) 0) :current :option])}))

(defn- core-summary [coord]
  (let [levels (:levels coord)
        stats (:stats coord)
        spawn (:spawn coord)]
    {:enabled? true
     :level-count (count levels)
     :levels (level-summaries levels)
     :top-down (summarize-topdown (:top-down coord))
     :goal-ids (goal-summary coord)
     :goal-sdrs (:goal-sdrs coord)
     :clock (:clock coord)
     :events (vec (take-last 8 (:events coord)))
     :dormant-ticks (:dormant-ticks stats)
     :efe (select-keys (get-in levels [1 :confidence] {})
                       [:efe-margin :planning-uncertainty :visits
                        :efe-confidence])
     :stats (stats-summary stats)
     :shock (:shock coord)
     :spawn {:candidates (count (:candidates spawn))
             :rejected (count (:rejected spawn))}}))

(defn telemetry-summary
  "Compact derived telemetry block for runtime telemetry :hierarchy."
  [coord]
  (merge (core-summary coord)
         (active-summary coord)
         (failure-damage-summary (:levels coord))
         {:consolidation (consolidation-summary coord)}))
