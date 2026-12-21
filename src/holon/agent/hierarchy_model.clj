(ns holon.agent.hierarchy-model
  "Shared basin/option indexing and deterministic preference validation for
  hierarchy DecisionLevels and option-aware planners."
  (:require [holon.agent.semimarkov :as sm]
            [holon.canonical :as canon]))

(set! *unchecked-math* true)

(defn invalid! [msg data]
  (throw (ex-info msg (merge {:error :invalid-hierarchy} data))))

(defn basin-ids [level]
  (canon/sort-canonical (keys (:basin->micros (:basin-map level)))))

(defn basin-index-map [level]
  (into {} (map-indexed (fn [i b] [b (long i)]) (basin-ids level))))

(defn available-option-ids [level basin]
  (if (some? basin)
    (sm/available-options (:semimarkov level) basin)
    []))

(defn option-records [model]
  (let [opts (:options model {})]
    (vec (sort-by (comp canon/canonical-key :id) (vals opts)))))

(defn outcomes-count [level]
  (max 1 (long (or (get-in level [:outcome-schema :size])
                   (:outcomes (:semimarkov level)) 1))))

(defn preference-vector [ctx outcomes]
  (let [p (:preferences ctx)]
    (cond
      (nil? p) (vec (repeat (long outcomes) 0.0))
      (and (sequential? p) (= (long outcomes) (count p))
           (every? canon/finite-number? p)) (mapv double p)
      :else (invalid! "hierarchy preferences must be finite vector"
                      {:preferences p :outcomes outcomes}))))

(defn- checked-modality-preference [m prefs]
  (let [p (get prefs (:id m))
        K (long (:K m))]
    (when-not (and (sequential? p) (= K (count p))
                   (every? canon/finite-number? p))
      (invalid! "factored hierarchy preferences must map every modality to a finite vector"
                {:preferences prefs :modality (:id m) :K K}))
    (mapv double p)))

(defn factored-preferences [prefs modalities]
  (when-not (map? prefs)
    (invalid! "factored hierarchy preferences must be a modality map"
              {:preferences prefs}))
  (let [ids (set (map :id modalities))]
    (when-not (= ids (set (keys prefs)))
      (invalid! "factored hierarchy preferences must cover every modality"
                {:modalities ids :got (set (keys prefs))}))
    (into {} (for [m modalities]
               [(:id m) (checked-modality-preference m prefs)]))))

(defn default-factored-preferences [modalities]
  (into {}
        (for [m modalities]
          [(:id m) (vec (repeat (long (:K m)) 0.0))])))

(defn planning-preferences [ctx sm-model]
  (if (sm/factored? sm-model)
    (let [prefs (:preferences ctx)]
      (if (nil? prefs)
        (default-factored-preferences (:modalities sm-model))
        (factored-preferences prefs (:modalities sm-model))))
    (preference-vector ctx (long (:outcomes sm-model)))))
