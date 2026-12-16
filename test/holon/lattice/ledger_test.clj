(ns holon.lattice.ledger-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.lattice.ledger :as ledger]))

(deftest issue-resolve-and-score
  (let [[l1 id1] (ledger/issue! (ledger/make-ledger) {:prob 0.7 :node "a" :t 0})
        [l2 id2] (ledger/issue! l1 {:prob 0.2 :node "a" :t 1})
        l3 (ledger/resolve! l2 id1 1)
        l4 (ledger/resolve! l3 id2 0)
        s (ledger/scores l4)]
    (is (= 1 id1))
    (is (= 2 id2))
    (is (= 2 (:n s)))
    (is (< (Math/abs (- (:mean-brier s) (/ (+ 0.09 0.04) 2.0))) 1e-12))
    (is (< (Math/abs (- (:mean-log-loss s) (/ (+ (- (Math/log 0.7)) (- (Math/log 0.8))) 2.0))) 1e-12))
    (is (= 2 (count (ledger/resolved l4))))
    (is (= 1 (count (ledger/resolved l3))) "unresolved entries are not scored yet")))

(deftest resolved-forecasts-are-write-once
  (let [[l id] (ledger/issue! (ledger/make-ledger) {:prob 0.5 :t 0})
        l (ledger/resolve! l id 1)]
    (is (thrown? Exception (ledger/resolve! l id 0)))
    (is (thrown? Exception (ledger/resolve! l 999 1)))
    (is (= 1 (:outcome (first (ledger/resolved l)))))))

(deftest probabilities-must-be-valid
  (is (thrown? Exception (ledger/issue! (ledger/make-ledger) {:prob 1.2})))
  (is (thrown? Exception (ledger/issue! (ledger/make-ledger) {:prob -0.1}))))

(deftest calibration-bins
  (let [l (reduce (fn [l [p y]]
                    (let [[l id] (ledger/issue! l {:prob p})]
                      (ledger/resolve! l id y)))
                  (ledger/make-ledger)
                  [[0.9 1] [0.8 1] [0.85 0] [0.1 0] [0.2 0]])
        s (ledger/scores l)]
    (is (= 5 (:n s)))
    (is (= 3 (count (:calibration s))))
    (doseq [bin (:calibration s)]
      (is (<= 0.0 (:mean-p bin) 1.0))
      (is (<= 0.0 (:freq bin) 1.0)))))
