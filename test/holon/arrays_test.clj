(ns holon.arrays-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.arrays :as arrays]))

(deftest clone-value-deep-copies-primitive-arrays
  (let [d (double-array [1.0 2.0])
        l (long-array [3 4])
        i (int-array [5 6])
        nested {:a [d {:b l}] :s #{(double-array [7.0])}}
        copy (arrays/clone-value nested)]
    (is (not (identical? d (get-in copy [:a 0]))))
    (is (not (identical? l (get-in copy [:a 1 :b]))))
    (is (= [1.0 2.0] (vec (get-in copy [:a 0]))))
    (is (= [3 4] (vec (get-in copy [:a 1 :b]))))
    (is (= [7.0] (vec (first (:s copy)))))
    (is (not (identical? (first (:s nested)) (first (:s copy)))))
    (aset d 0 9.0)
    (aset l 0 9)
    (is (= 1.0 (aget ^doubles (get-in copy [:a 0]) 0)) "snapshot isolated from original")
    (is (= 3 (aget ^longs (get-in copy [:a 1 :b]) 0)))
    (is (arrays/primitive-array? (arrays/clone-array i)))
    (is (not (arrays/primitive-array? :kw)))))
