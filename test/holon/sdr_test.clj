(ns holon.sdr-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.rng :as rng]
            [holon.sdr :as sdr]))

(deftest rng-is-reproducible
  (let [a (rng/make-rng 7)
        b (rng/make-rng 7)
        xs (repeatedly 5 #(rng/next-long! a))
        ys (repeatedly 5 #(rng/next-long! b))]
    (is (= xs ys))
    (is (= (rng/sample-indices (rng/make-rng 1) 100 10)
           (rng/sample-indices (rng/make-rng 1) 100 10)))
    (let [d (rng/make-rng 3)]
      (dotimes [_ 100]
        (let [x (rng/next-double! d)]
          (is (and (<= 0.0 x) (< x 1.0)))))
      (dotimes [_ 100]
        (let [x (rng/next-int! d 10)]
          (is (and (<= 0 x) (< x 10))))))))

(deftest sdr-basics
  (let [a (sdr/sdr [5 1 9 1 3])
        b (sdr/sdr [3 4 5 6])]
    (is (sdr/sdr? a))
    (is (= [1 3 5 9] (sdr/bits a)))
    (is (sdr/contains-bit? a 5))
    (is (not (sdr/contains-bit? a 4)))
    (is (= 2 (sdr/overlap a b)))
    (is (= [3 5] (sdr/bits (sdr/intersect-sdr a b))))
    (is (= [1 3 4 5 6 9] (sdr/bits (sdr/union-sdr a b))))
    (is (= [1 3 4 5 6 9] (sdr/bits (sdr/union-many [a b]))))
    (is (= [1 3 4 5 6 7 9] (sdr/bits (sdr/union-many [a b (sdr/sdr [7])]))))))

(deftest random-sdrs
  (let [r (rng/make-rng 42)
        a (sdr/random-sdr 2048 40 r)]
    (is (= 40 (sdr/size a)))
    (is (apply < (sdr/bits a)))
    (is (every? #(and (<= 0 %) (< % 2048)) (sdr/bits a)))
    (let [r2 (rng/make-rng 42)]
      (is (= (sdr/bits a) (sdr/bits (sdr/random-sdr 2048 40 r2)))))))
