(ns holon.bench.lm-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.bench.lm :as lm]))

(deftest lm-run-and-bigram-on-tiny-token-stream
  (let [tokens (vec (take 120 (cycle (map int "the quick brown fox jumps "))))
        opts {:tokens tokens :train-end 80 :val-start 80 :seq-len 8
              :steps 12 :lr 0.05 :dims {:vocab 123 :d-in 6 :d-k 4 :d-v 4}
              :seed 1 :val-seqs 3 :log-every nil}
        g (lm/run-gla opts)
        b (lm/run-bigram opts)]
    (is (number? (:bpb (:final g))))
    (is (pos? (:bpb b)))
    (is (< (:loss (:final g)) (:loss (:initial g)))
        (str "initial " (:loss (:initial g)) " final " (:loss (:final g))))))

(deftest long-passage-run-scores-identical-bytes
  (let [tokens (vec (take 420 (cycle (map int "the quick brown fox jumps over the lazy dog "))))
        res (lm/run-long-passage {:tokens tokens :train-end 260 :val-start 300
                                  :seq-len 8 :train-steps 2 :lr 0.05
                                  :dims {:vocab 123 :d-in 4 :d-k 3 :d-v 2}
                                  :passage-len 16 :passage-count 4 :seed 1 :log-every nil})]
    (is (= 4 (:passages res)))
    (is (= 64 (:bytes res)))
    (is (= 300 (:val-start res)))
    (is (= 4 (count (:gla-passages res))))
    (is (pos? (:gla-bpb res)))
    (is (pos? (:bigram-bpb res)))
    (is (= 4 (count (:gla-passages res))))
    (is (= (:bytes res) (* (:passage-len res) (:passages res))))))
