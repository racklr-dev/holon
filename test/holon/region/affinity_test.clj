(ns holon.region.affinity-test
  (:require [clojure.test :refer [deftest is]]
            [holon.region.affinity :as aff]
            [holon.bench.s1c-c0-fixtures :as fx]))

(defn- edge-of [s] (aff/edge (:affinity s) (fx/col 0) (fx/col 1)))

(deftest affinity-scheduler-fixtures
  (let [ev (fx/aff-evict)]
    (is (:active? (edge-of (:s68 ev))))
    (is (not (:active? (edge-of (:s69 ev)))))
    (is (= 69 (:event (first (:evictions (:affinity (:s100 ev))))))))
  (let [pr (fx/aff-promote)]
    (is (not (:active? (edge-of (:s19 pr)))))
    (is (:active? (edge-of (:s20 pr)))))
  (let [rr (fx/aff-promote-reset)
        e7 (edge-of (:s7 rr)) e8 (edge-of (:s8 rr))]
    (is (= 7 (:promote-counter (aff/effective-counters e7 7))))
    (is (= 0 (:promote-counter (aff/effective-counters e8 8))))
    (is (not (:active? e8))))
  (let [ar (fx/aff-reschedule)
        e55 (edge-of (:s55 ar)) e100 (edge-of (:s100 ar))]
    (is (< (Math/abs (- 0.11950379928413557 (:a e55))) 1e-9))
    (is (:active? e55)) (is (:active? e100))
    (is (= 234 (+ 55 (aff/first-k (fn [x] (<= x 0.10)) (:a e55))))))
  (let [lg (fx/aff-lifecycle-graph)]
    (is (not (contains? (:regions (:s68 lg)) (fx/reg 0))))
    (is (contains? (:regions (:s69 lg)) (fx/reg 0)))
    (is (= [:col:0 :col:1 :col:2 :col:3]
           (get-in (:s69 lg) [:regions (fx/reg 0) :members])))))
