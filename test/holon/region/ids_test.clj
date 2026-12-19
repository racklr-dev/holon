(ns holon.region.ids-test
  (:require [clojure.test :refer [deftest is]]
            [holon.region.ids :as ids]
            [holon.region.state :as st]))

(deftest ids-and-tombstones
  (let [[id r] (ids/allocate-col (ids/make-registry))
        [id2 r2] (ids/allocate-col r)
        r3 (ids/retire-col r2 id)]
    (is (= :col:0 id)) (is (= :col:1 id2))
    (is (ids/tombstoned? r3 :columns id))
    (is (= :col:2 (first (ids/allocate-col r3))))
    (is (thrown? Exception (ids/allocate-col (assoc-in (ids/make-registry) [:tombstones :columns] #{:col:0}))))))

(deftest scope-mapping-independent-and-stale
  (let [s0 (st/make-state {:seed 1})
        s1 (ids/add-scope-mapping s0 :scope/f1 {:columns [:col:0] :regions [:region:0]})
        s2 (st/commit s1 {})]
    (is (= #{:col:0} (:columns (ids/lookup-scope s2 :scope/f1))))
    (is (= 0 (:mapping-epoch (ids/lookup-scope s2 :scope/f1 0))))
    (is (thrown? Exception (ids/lookup-scope s2 :scope/f1 1)))
    (is (thrown? Exception (ids/lookup-scope s2 :scope/missing)))
    (is (not (ids/scope-id? :region:0)))))
