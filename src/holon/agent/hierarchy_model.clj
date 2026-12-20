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
