(ns holon.rng-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.rng :as rng]))

(deftest sample-indices-validates-negative-bounds
  (testing "negative k fails fast instead of entering the rejection loop"
    (doseq [n [0 1 10 100]
            k [-1 -2 -100]]
      (is (thrown-with-msg? Exception #"k must be non-negative"
                            (rng/sample-indices (rng/make-rng 7) n k))
          (str "n=" n " k=" k)))
    (is (thrown-with-msg? Exception #"k must be non-negative"
                          (rng/sample-vector (rng/make-rng 7) [1 2 3] -1))))
  (testing "negative n is rejected"
    (doseq [k [0 1 5]]
      (is (thrown-with-msg? Exception #"n must be non-negative"
                            (rng/sample-indices (rng/make-rng 7) -4 k))
          (str "n=-4 k=" k)))))

(deftest sample-indices-boundary-and-full-selection
  (testing "zero selection returns empty without consuming randomness"
    (let [r (rng/make-rng 12)
          before (rng/state r)]
      (is (= [] (rng/sample-indices r 16 0)))
      (is (= before (rng/state r)))))
  (testing "full and oversized selections return every index once"
    (doseq [n [1 5 32]
            k [n (inc n) (* 3 n)]]
      (let [r (rng/make-rng 13)
            out (rng/sample-indices r n k)]
        (is (= n (count out)) (str "n=" n " k=" k))
        (is (= (set (range n)) (set out)))
        (is (= n (count (distinct out)))))))
  (testing "sparse and partial branches around the k*8 < n threshold"
    (doseq [[n k] [[8 1] [9 1] [32 3] [32 4] [32 5] [33 4] [64 8] [64 9]]]
      (let [out1 (rng/sample-indices (rng/make-rng 21) n k)
            out2 (rng/sample-indices (rng/make-rng 21) n k)]
        (is (= k (count out1)) (str "n=" n " k=" k))
        (is (= k (count (distinct out1))))
        (is (every? #(<= 0 % (dec n)) out1))
        (is (= out1 out2) "same seed yields deterministic selection"))))
  (testing "a threshold-adjacent n=0 with positive k clamps to empty"
    (let [r (rng/make-rng 1)]
      (is (= [] (rng/sample-indices r 0 0)))
      (is (= [] (rng/sample-indices r 0 3))))))
