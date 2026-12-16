(ns holon.readout-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.temporal-memory :as tm]
            [holon.readout :as ro]
            [holon.rng :as rng]
            [holon.sdr :as sdr]))

(deftest probabilities-are-a-distribution
  (let [rd (ro/make-readout 4 20)]
    (is (every? #(<= 0.0 % 1.0) (vec (ro/predict rd (long-array [1 5 9])))))
    (is (< (Math/abs (- 1.0 (reduce + (vec (ro/predict rd (long-array [0 3])))))) 1e-9))
    (let [p (ro/predict rd (long-array [1 2 3]))]
      (is (every? #(< (Math/abs (- 0.25 %)) 1e-12) (vec p))))))

(deftest online-softmax-learns-sparse-classes
  (let [r (rng/make-rng 17)
        codes (mapv (fn [_] (sdr/sdr (rng/sample-indices r 128 12))) (range 5))
        rd (ro/make-readout 5 128)]
    (doseq [epoch (range 30) c (range 5)]
      (ro/observe! rd (nth codes c) c 0.5))
    (let [clean (mapv (fn [c] [(nth codes c) c]) (range 5))]
      (is (> (ro/accuracy rd clean) 0.99)))
    (let [p (ro/predict rd (nth codes 2))]
      (is (> (aget p 2) 0.99)))))

(deftest readout-on-temporal-memory-predictions
  (testing "an online readout over temporal-memory predictions learns to name the next symbol"
    (let [r (rng/make-rng 18)
          n 256
          w 16
          symbols (mapv (fn [_] (sdr/sdr (rng/sample-indices r n w))) (range 8))
          seq [0 1 2 3 4 5 6 7]
          params {:column-count n :cells-per-column 8
                  :min-threshold 5 :activation-threshold 5
                  :reduced-basal-threshold 5 :sample-size 8
                  :initial-permanence 0.5 :connected-permanence 0.6
                  :permanence-increment 0.1 :permanence-decrement 0.02
                  :seed 5 :apical-input-size 0}
          rd (ro/make-readout 8 (* n 8))
          ;; one pass: learn TM and, from its next-step prediction, train the readout
          learn-pass (fn [m]
                       (let [m (tm/reset m)]
                         (loop [i 0 m m]
                           (if (< i (count seq))
                             (let [sym (nth seq i)
                                   m (tm/compute m (nth symbols sym) nil nil true)
                                   pred (tm/get-next-predicted-cells m)
                                   target (nth seq (inc i) -1)]
                               (when (and (< (inc i) (count seq))
                                          (pos? (alength ^longs pred)))
                                 (ro/observe! rd pred target 0.2))
                               (recur (inc i) m))
                             m))))
          model (reduce (fn [m _] (learn-pass m)) (tm/sequence-memory params) (range 12))
          ;; evaluate on a clean pass: predict the next symbol from the current prediction
          eval-pass (fn [m]
                      (let [m (tm/reset m)]
                        (loop [i 0 m m correct 0 total 0]
                          (if (< i (count seq))
                            (let [sym (nth seq i)
                                  m (tm/compute m (nth symbols sym) nil nil false)
                                  pred (tm/get-next-predicted-cells m)
                                  target (nth seq (inc i) -1)]
                              (if (and (< (inc i) (count seq))
                                       (pos? (alength ^longs pred)))
                                (let [p (ro/predict rd pred)
                                      guess (loop [j 0 bj 0 bv (- (Double/MAX_VALUE))]
                                              (if (< j (alength p))
                                                (if (> (aget p j) bv) (recur (inc j) j (aget p j)) (recur (inc j) bj bv))
                                                bj))]
                                  (recur (inc i) m (if (= guess target) (inc correct) correct) (inc total)))
                                (recur (inc i) m correct total)))
                            [m correct total]))))
          [_ correct total] (eval-pass model)]
      (is (>= total 6))
      (is (>= (/ (double correct) (double total)) 0.8)
          (str "readout accuracy " correct "/" total)))))
