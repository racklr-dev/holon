(ns holon.columns.two-part-segments-test
  "Segments with a context part and an action part. Ports htmresearch's
  adtm_sequence_memory_test.py (Numenta, AGPL-3.0): the shared sequence memory
  tests run again with one constant second input, which must change nothing."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.temporal-memory :as tm]
            [holon.columns.temporal-memory-test :as shared]
            [holon.rng :as rng]))

(def ^:private action-size 1024)

(defn- with-constant-action [test-fn]
  (binding [shared/*constant-action*
            (vec (sort (rng/sample-indices (rng/make-rng 5) action-size 40)))]
    (test-fn)))

(deftest first-order-sequences-with-a-constant-action
  (with-constant-action
    (fn []
      (shared/B1-basic-first-order-sequence)
      (shared/B3-long-first-order-sequence)
      (shared/B4-B6-multiple-first-order-sequences)
      (shared/B5-first-order-with-32-cells)
      (shared/B7-B8-slow-learning)
      (shared/B9-not-enough-training)
      (shared/B11-spatial-noise-in-inference))))

(deftest high-order-sequences-with-a-constant-action
  (with-constant-action
    (fn []
      (shared/H1-shared-subsequence-with-one-cell-per-column)
      (shared/H2-shared-subsequence-in-the-middle)
      (shared/H3-shared-subsequence-at-the-beginning)
      (shared/H4-shared-patterns-shuffled)
      (shared/H5-shared-patterns-and-shared-subsequence)
      (shared/H9-spatial-noise-with-shared-subsequence)
      (shared/H10-predicted-segment-decrement-reduces-orphan-predictions))))

(deftest shared-actions-do-not-hide-context
  (testing "A X -> B and C X -> D, with the same actions throughout"
    (doseq [params [{:activation-threshold 13 :min-threshold 10 :sample-size 20
                     :width 20}
                    {:activation-threshold 6 :min-threshold 5 :sample-size 8
                     :width 8}]]
      (let [w (long (:width params))
            pattern (fn [i] (vec (range (* i w) (* (inc i) w))))
            [A B C D X] (map pattern (range 5))
            act [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15]
            mem (tm/sequence-memory
                 (merge {:column-count (* 5 w) :cells-per-column 8
                         :initial-permanence 0.21 :connected-permanence 0.5
                         :action-input-size 16 :seed 3}
                        (dissoc params :width)))
            show (fn [m cols learn?]
                   (tm/compute-action m {:active-columns cols :action-sdr act
                                         :learn? learn?}))
            trained (reduce (fn [m _]
                              (reduce (fn [m xs]
                                        (reduce #(show %1 %2 true) (tm/reset m) xs))
                                      m [[A X B] [C X D]]))
                            mem (range 30))
            predicted (fn [xs]
                        (let [m (reduce #(show %1 %2 false) (tm/reset trained) xs)]
                          (set (map #(quot (long %) 8) (:predicted-cells m)))))]
        (is (= (set B) (predicted [A X])))
        (is (= (set D) (predicted [C X])))
        (is (= (set X) (predicted [A])))))))

(deftest an-action-alone-predicts-nothing
  (let [mem (tm/sequence-memory
             {:column-count 40 :cells-per-column 4 :activation-threshold 6
              :min-threshold 5 :sample-size 8 :action-input-size 16 :seed 3})
        act (vec (range 16))
        show (fn [m cols learn?]
               (tm/compute-action m {:active-columns cols :action-sdr act
                                     :learn? learn?}))
        a (vec (range 8)) b (vec (range 8 16)) other (vec (range 24 32))
        trained (reduce (fn [m _] (show (show (tm/reset m) a true) b true))
                        mem (range 20))]
    (is (seq (:predicted-cells (show (tm/reset trained) a false))))
    (is (empty? (:predicted-cells (show (tm/reset trained) other false))))))
