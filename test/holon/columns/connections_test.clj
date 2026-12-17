(ns holon.columns.connections-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.connections :as conn]
            [holon.rng :as rng]))

(deftest cell-query-helpers-accept-unsorted-long-arrays
  (testing "filter-segments-by-cell sorts and dedupes long-array cells"
    (let [c {:seg-cell (long-array [17 2 0 17 2 17])}
          ids (long-array [5 4 3 2 1 0])]
      (is (= [0 1 2 3 4 5]
             (vec (conn/filter-segments-by-cell c ids (long-array [17 2 0])))))
      (is (= [0 2 3 5]
             (vec (conn/filter-segments-by-cell c ids (long-array [17 17 0])))))
      (is (= [0 1 2 3 4 5]
             (vec (conn/filter-segments-by-cell c ids [17 2 0]))))))
  (testing "choose-best-segment-per-cell is order-independent"
    (let [c {:seg-cell (long-array [2 0 2 0])}]
      (is (= [1 2]
             (vec (conn/choose-best-segment-per-cell
                   c (long-array [2 0]) (long-array [0 1 2 3]) (long-array [1 5 3 4])))))))
  (testing "choose-best-segment-per-column is order-independent"
    (let [c {:seg-cell (long-array [2 0 2 0])}]
      (is (= [1 2]
             (vec (conn/choose-best-segment-per-column
                   c (long-array [2 0]) (long-array [0 1 2 3])
                   (long-array [1 5 3 4]) 2))))))
  (testing "cells-with-fewest-segments sorts long-array dead-cells"
    (let [c {:cell-seg-count (long-array [9 0 0 2])}]
      (is (= [3]
             (vec (conn/cells-with-fewest-segments
                   c (rng/make-rng 1) (long-array [0]) 4 (long-array [2 1]))))))))

(deftest map-segments-to-cells-skips-invalid-segment-ids
  (let [c {:seg-cell (long-array [5 6 -1 7])}]
    (is (= [5]
           (vec (conn/map-segments-to-cells c (long-array [-3 0 2 9])))))
    (is (= []
           (vec (conn/map-segments-to-cells c (long-array [])))))))
