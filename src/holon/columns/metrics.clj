(ns holon.columns.metrics
  "Read-only signals from a temporal memory, used to feed lattice node
  channels: burst rate (surprise) and prediction overlap."
  (:require [holon.columns.temporal-memory :as tm]))

(set! *unchecked-math* true)

(defn- predicted-and-active-columns [model]
  (let [cpc (long (tm/get-cells-per-column model))
        pred (set (map (fn [c] (quot (long c) cpc)) (vec (tm/get-predicted-cells model))))
        act (set (map (fn [c] (quot (long c) cpc)) (vec (tm/get-active-cells model))))]
    [pred act]))

(defn burst-rate
  "Fraction of currently active columns that were not predicted: 0 when
  every active column was predicted, 1 when everything bursts (and 0 when
  nothing is active)."
  ^double [model]
  (let [[pred act] (predicted-and-active-columns model)
        n (count act)]
    (if (zero? n)
      0.0
      (/ (double (count (filter #(not (contains? pred %)) act))) (double n)))))

(defn predicted-active-fraction
  "Fraction of active columns that were predicted (1 - burst-rate for
  non-empty input, 1.0 when nothing is active)."
  ^double [model]
  (let [[pred act] (predicted-and-active-columns model)
        n (count act)]
    (if (zero? n)
      1.0
      (/ (double (count (filter #(contains? pred %) act))) (double n)))))
