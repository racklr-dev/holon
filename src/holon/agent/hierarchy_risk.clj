(ns holon.agent.hierarchy-risk
  "Generic predictive failure/damage risk penalties for relational options.

  For each sparse (basin, option) row:
    attempts        = sum of transition counts for the row (failed
                      self-transitions are already recorded once there; no
                      extra self-transition probability is charged)
    failure-risk    = min(1, failure-count / (1 + attempts))
    raw-damage      = damage-total / (1 + attempts)
    expected-damage = raw-damage / (1 + raw-damage), bounded in [0, 1)
    risk-penalty    = failure-risk-weight * failure-risk
                    + damage-risk-weight * expected-damage

  Zero failure/damage rows have zero penalty; decay or successful observations
  reduce the counts and penalty; non-negative weights in config can disable
  either term or the whole penalty. Non-finite or negative inputs throw."
  (:require [holon.canonical :as canon]))

(set! *unchecked-math* true)

(defn- invalid! [msg data]
  (throw (ex-info msg (merge {:error :invalid-hierarchy} data))))

(defn- nonneg-value [label v default]
  (let [v (if (nil? v) default v)
        x (double v)]
    (when-not (and (number? v) (canon/finite-number? x) (>= x 0.0))
      (invalid! "invalid hierarchy option risk statistic"
                {:field label :value v}))
    x))

(defn- attempts [transition-counts]
  (reduce (fn [acc v] (+ acc (nonneg-value :transition-count v 0.0)))
          0.0
          (vals transition-counts)))

(defn row-stats
  "Return bounded predictive failure/damage risk statistics for a row."
  [model basin oid]
  (let [k [basin oid]
        n (attempts (get-in model [:transition-counts k] {}))
        f (nonneg-value :failure-count (get-in model [:failure-counts k]) 0.0)
        d (nonneg-value :damage-total (get-in model [:damage-totals k]) 0.0)
        failure-risk (min 1.0 (/ f (+ 1.0 n)))
        raw-damage (/ d (+ 1.0 n))]
    {:failure-risk failure-risk
     :expected-damage (/ raw-damage (+ 1.0 raw-damage))}))

(defn risk-penalty
  "Weighted additive risk penalty from bounded row stats and config weights."
  [stats cfg]
  (let [wf (nonneg-value :failure-risk-weight
                         (get cfg :failure-risk-weight) 1.0)
        wd (nonneg-value :damage-risk-weight
                         (get cfg :damage-risk-weight) 1.0)]
    (+ (* wf (double (:failure-risk stats 0.0)))
       (* wd (double (:expected-damage stats 0.0))))))

(defn scored-risk
  "Return row stats augmented with weighted :risk-penalty."
  [stats cfg]
  (assoc stats :risk-penalty (risk-penalty stats cfg)))
