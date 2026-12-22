(ns holon.agent.efe-reactive
  "Observation conditioning for expected-free-energy policy trees."
  (:require [holon.agent.efe-math :as math]))

(set! *unchecked-math* true)

(def default-observation-beam-width 32)

(defn- observation-beam-width [opts]
  (let [width (or (:observation-beam-width opts) default-observation-beam-width)]
    (when-not (and (integer? width) (pos? (long width)))
      (throw (ex-info "EFE :observation-beam-width must be a positive integer"
                      {:error :invalid-efe-input :observation-beam-width width})))
    (long width)))

(defn- conditioned-branch [observation b-next likelihoods]
  (let [numerator (mapv (fn [belief likelihood]
                          (* (double belief) (double likelihood)))
                        b-next likelihoods)
        probability (reduce + 0.0 numerator)]
    (when (> probability 1e-300)
      {:observation observation
       :probability probability
       :state-belief (mapv #(/ (double %) probability) numerator)})))

(defn- flat-branches [prep action b-next]
  (let [rows (get-in prep [:outcome-likelihoods action])
        outcomes (long (:outcomes prep))]
    (keep (fn [outcome]
            (conditioned-branch
             outcome b-next
             (mapv #(double (nth % outcome)) rows)))
          (range outcomes))))

(defn- joint-outcomes [modalities]
  (reduce (fn [observations modality]
            (for [observation observations
                  outcome (range (long (:K modality)))]
              (assoc observation (:id modality) outcome)))
          [{}] modalities))

(defn- factored-branches [prep action b-next]
  (let [modalities (:modalities prep)
        states (count b-next)]
    (keep (fn [observation]
            (conditioned-branch
             observation b-next
             (vec (for [state (range states)]
                    (reduce * 1.0
                            (for [modality modalities]
                              (double (get-in prep [:modality-outcome-likelihoods
                                                    (:id modality) action state
                                                    (get observation (:id modality))]))))))))
          (joint-outcomes modalities))))

(defn- normalized-retention [branches width]
  (if (empty? branches)
    {:branches [] :mass 0.0}
    (let [total (reduce + 0.0 (map :probability branches))
          ordered (sort-by (fn [branch]
                             [(- (double (:probability branch)))
                              (pr-str (:observation branch))])
                           branches)
          retained (vec (take width ordered))
          retained-mass (reduce + 0.0 (map :probability retained))]
      {:branches (mapv (fn [branch]
                         (assoc branch :probability
                                (/ (double (:probability branch)) retained-mass)))
                       retained)
       :mass (/ retained-mass total)})))

(defn observation-branches
  "Condition a predicted next-state belief on flat or joint-factored outcomes.
  Retained branch probabilities are normalized after deterministic pruning;
  :mass is the fraction of the original observation probability retained."
  [prep action b-next opts]
  (let [action (long action)
        states (long (:states prep))
        belief (math/check-vector :next-state-belief b-next states)
        width (observation-beam-width (or opts {}))]
    (when-not (and (>= action 0) (< action (long (:actions prep))))
      (throw (ex-info "EFE action out of range"
                      {:error :invalid-efe-input :action action})))
    (normalized-retention
     (vec (if (= :factored (:mode prep))
            (factored-branches prep action belief)
            (flat-branches prep action belief)))
     width)))
