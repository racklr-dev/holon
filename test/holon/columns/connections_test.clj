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

(deftest add-synapses-dedupes-presynaptic-bits-within-call
  (let [[c ids] (conn/create-segments (conn/empty-connections 2 16) [0])
        seg (aget ^longs ids 0)
        c (conn/add-synapses c seg [1 2 2 3 1] [0.5 0.5 0.6 0.7 0.8])
        cnt (fn [c s] (get (conn/map-segments-to-synapse-counts c [s]) s))]
    (is (= 3 (cnt c seg)) "duplicates within one call create one synapse each")
    (is (= 3 (aget ^longs (:potential (conn/activity c (long-array [1 2 3]) 0.0)) seg)))
    (let [c (conn/add-synapses c seg [2 4] [0.9 0.9])]
      (is (= 4 (cnt c seg)) "existing presynaptic bits are still skipped")
      (is (= 4 (aget ^longs (:potential (conn/activity c (long-array [1 2 3 4]) 0.0)) seg))))))

(deftest recycled-synapse-slots-avoid-capacity-growth
  (let [churned (fn []
                  (let [[c ids] (conn/create-segments (conn/empty-connections 2 2048) [0 1])
                        seg0 (aget ^longs ids 0)
                        seg1 (aget ^longs ids 1)
                        c (conn/add-synapses c seg0 (vec (range 1024))
                                             (vec (repeat 1024 0.6)))]
                    (is (= 1024 (:syn-cap c)))
                    (is (= 1024 (:syn-count c)))
                    ;; destroying seg0 frees all 1024 synapses onto the free list
                    [(conn/destroy-segment c seg0) seg1]))
        add-pre (vec (range 100 110))]
    (testing "add-synapses reuses free slots without doubling arrays"
      (let [[c seg1] (churned)
            c-add (conn/add-synapses c seg1 add-pre (vec (repeat 10 0.75)))]
        (is (= 1024 (:syn-cap c-add))
            "recycled slots should not force synapse array doubling")
        (is (= 1024 (:syn-count c-add))
            "reusing free slots keeps the high-water syn-count")
        (is (= 10 (get (conn/map-segments-to-synapse-counts c-add [seg1]) seg1)))
        (let [act (conn/activity c-add (long-array add-pre) 0.0)]
          (is (= 10 (aget ^longs (:potential act) seg1)))
          (is (= 10 (aget ^longs (:connected act) seg1))))))
    (testing "grow-synapses-to-sample reuses free slots without doubling arrays"
      (let [[c seg1] (churned)
            c-grow (conn/grow-synapses-to-sample
                    c (rng/make-rng 1) (long-array [seg1]) add-pre 10 0.5)]
        (is (= 1024 (:syn-cap c-grow))
            "grow-one reuses free slots without doubling")
        (is (= 1024 (:syn-count c-grow)))
        (is (= 10 (get (conn/map-segments-to-synapse-counts c-grow [seg1]) seg1)))))))
