(ns holon.columns.metrics
  "Read-only signals from a temporal memory, used to feed lattice node
  channels: burst rate (surprise) and prediction overlap."
  (:require [holon.columns.temporal-memory :as tm]
            [jolt.native :refer [native]]))

(set! *unchecked-math* true)

(defn- burst-counts-region ^long
  [^longs active ^longs pred ^long cpc]
  (native ^:hold-gc [^longs active ^longs pred ^long cpc]
    (let [na (alength active) np (alength pred)]
      (loop [i 0 p 0 n 0 bursts 0 last-col -1]
        (if (< i na)
          (let [col (quot (aget active i) cpc)]
            (if (= col last-col)
              (recur (inc i) p n bursts last-col)
              (let [p1 (loop [q p]
                         (if (< q np)
                           (let [pc (quot (aget pred q) cpc)]
                             (if (< pc col) (recur (inc q)) q))
                           q))
                    pred? (and (< p1 np) (= (quot (aget pred p1) cpc) col))]
                (recur (inc i) p1 (inc n)
                       (if pred? bursts (inc bursts))
                       col))))
          (bit-or (bit-shift-left bursts 32) (bit-and n 0xffffffff)))))))

(defn- fraction [model predicted-fraction?]
  (let [cpc (long (tm/get-cells-per-column model))
        active (tm/get-active-cells model)
        pred (tm/get-predicted-cells model)]
    (if (zero? (alength active))
      (if predicted-fraction? 1.0 0.0)
      (let [packed (burst-counts-region active pred cpc)
            n (bit-and packed 0xffffffff)
            bursts (bit-shift-right packed 32)]
        (if predicted-fraction?
          (/ (double (- n bursts)) (double n))
          (/ (double bursts) (double n)))))))

(defn burst-rate
  "Fraction of currently active columns that were not predicted: 0 when
  every active column was predicted, 1 when everything bursts (and 0 when
  nothing is active)."
  ^double [model]
  (fraction model false))

(defn predicted-active-fraction
  "Fraction of active columns that were predicted (1 - burst-rate for
  non-empty input, 1.0 when nothing is active)."
  ^double [model]
  (fraction model true))
