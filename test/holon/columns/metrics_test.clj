(ns holon.columns.metrics-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.metrics :as metrics]
            [holon.columns.temporal-memory :as tm]
            [holon.lattice.model :as lat]
            [holon.rng :as rng]
            [holon.sdr :as sdr]))

(deftest burst-rate-is-low-for-learned-sequences-and-high-for-novel-ones
  (let [r (rng/make-rng 81)
        n 64
        symbols (mapv (fn [_] (sdr/sdr (rng/sample-indices r n 6))) (range 5))
        seq [0 1 2 3 4]
        params {:column-count n :cells-per-column 4 :min-threshold 3 :activation-threshold 3
                :reduced-basal-threshold 3 :sample-size 5 :initial-permanence 0.5
                :connected-permanence 0.6 :permanence-increment 0.1
                :permanence-decrement 0.02 :seed 8 :apical-input-size 0}
        model (reduce (fn [m _]
                        (let [m (reduce (fn [m sym] (tm/compute m (nth symbols sym) nil nil true))
                                        (tm/reset m) seq)]
                          m))
                      (tm/sequence-memory params) (range 10))
        ;; replay the trained sequence: after the first symbol predictions are exact
        [model rates] (reduce (fn [[m rs] sym]
                                (let [m (tm/compute m (nth symbols sym) nil nil false)]
                                  [m (conj rs (metrics/burst-rate m))]))
                              [(tm/reset model) []] seq)
        novel (sdr/sdr (rng/sample-indices r n 6))
        m-novel (tm/compute (tm/reset model) novel nil nil false)]
    (testing "learned sequence bursts only at the first symbol; novel input bursts fully"
      (is (< (metrics/burst-rate model) 0.35) (str "trained sequence mean burst " (metrics/burst-rate model)))
      (is (> (metrics/burst-rate m-novel) 0.8) (str "novel burst " (metrics/burst-rate m-novel))))))

(deftest tm-burst-rate-feeds-a-lattice-node-channel
  (testing "a node observing TM burst rates learns to predict a high-burst regime"
    (let [cfg {:channels 1 :decays [0.5 0.93] :forget 0.995 :level-discount 0.95
               :prior-weight 6.0 :scale-split [0.6 0.4]
               :share {:mu 0.8 :self-same 0.6 :self-cross 0.01
                       :parent-same 0.05 :parent-cross 0.002
                       :neighbor-same 0.03 :neighbor-cross 0.001}}
          m0 (lat/create {:nodes [{:id "tm" :level 0}]} cfg)
          step (fn [m t v] (lat/observe! m t {"tm" (double-array [v])}))
          m (reduce (fn [m t] (step m t 0.05)) m0 (range 100))
          rate-low (aget ^doubles (get (lat/predict-rates m) "tm") 0)
          m (reduce (fn [m t] (step m (+ 100 t) 0.95)) m (range 100))
          rate-high (aget ^doubles (get (lat/predict-rates m) "tm") 0)]
      (is (< rate-low 0.2) (str "learned low-burst rate " rate-low))
      (is (> rate-high 0.6) (str "learned high-burst rate " rate-high)))))

(deftest native-burst-rate-matches-column-set-semantics
  (let [tm {:params {:cells-per-column 2 :mode :pair}
            :active-cells (long-array [0 1 5 7])
            :predicted-cells (long-array [6])}]
    (is (< (Math/abs (- (/ 2.0 3.0) (metrics/burst-rate tm))) 1e-15))
    (is (< (Math/abs (- (/ 1.0 3.0) (metrics/predicted-active-fraction tm))) 1e-15)))
  (let [tm {:params {:cells-per-column 4 :mode :pair}
            :active-cells (long-array [])
            :predicted-cells (long-array [1 2])}]
    (is (= 0.0 (metrics/burst-rate tm)))
    (is (= 1.0 (metrics/predicted-active-fraction tm)))))

(deftest burst-rate-order-independent-unsorted-cells
  (let [tm1 {:params {:cells-per-column 2 :mode :pair}
             :active-cells (long-array [5 0 1])
             :predicted-cells (long-array [0])}
        tm2 {:params {:cells-per-column 2 :mode :pair}
             :active-cells (long-array [0 4 1 5])
             :predicted-cells (long-array [0])}]
    (is (< (Math/abs (- 0.5 (metrics/burst-rate tm1))) 1e-15))
    (is (< (Math/abs (- 0.5 (metrics/predicted-active-fraction tm1))) 1e-15))
    (is (< (Math/abs (- 0.5 (metrics/burst-rate tm2))) 1e-15))
    (is (< (Math/abs (- 0.5 (metrics/predicted-active-fraction tm2))) 1e-15))))
