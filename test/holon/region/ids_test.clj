(ns holon.region.ids-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.region.ids :as ids]
            [holon.region.state :as st]
            [holon.region.checkpoint :as cp]
            [holon.bench.s1c-c0-fixtures :as fx]))

(defn- error-of [f]
  (try
    (f)
    nil
    (catch Throwable e
      (or (:error (ex-data e)) (ex-message e)))))

(deftest ids-counters-tombstones-never-reuse
  (let [r0 (ids/make-registry)
        [c0 r1] (ids/allocate-col r0)
        [c1 r2] (ids/allocate-col r1)
        r3 (ids/retire-col r2 c0)
        [c2 r4] (ids/allocate-col r3)
        [rg0 r5] (ids/allocate-region r4)
        [rg1 r6] (ids/allocate-region r5)
        r7 (ids/retire-region r6 rg0)
        [rg2 r8] (ids/allocate-region r7)]
    (is (= :col:0 c0))
    (is (= :col:1 c1))
    (is (= :col:2 c2))
    (is (= :region:0 rg0))
    (is (= :region:1 rg1))
    (is (= :region:2 rg2))
    (is (= 3 (:next-col r8)))
    (is (= 3 (:next-region r8)))
    (is (ids/tombstoned? r8 :columns :col:0))
    (is (ids/tombstoned? r8 :regions :region:0))
    (is (= {:kind :column :n 0} (ids/parse-id :col:0)))
    (is (= {:kind :region :n 2} (ids/parse-id :region:2)))
    (is (nil? (ids/parse-id :scope/f1)))
    (testing "canonical ID ordering is pr-str based"
      (is (neg? (ids/canonical-compare :col:10 :col:4)))
      (is (= [:col:0 :col:1 :col:10 :col:2]
             (ids/sorted-ids [:col:2 :col:10 :col:0 :col:1])))
      (is (= [[:col:0] [:col:10] [:col:4]]
             (ids/sort-id-vectors [[:col:4] [:col:0] [:col:10]]))))
    (testing "reuse of a tombstoned next id errors deterministically"
      (let [bad-col (assoc-in r0 [:tombstones :columns] #{:col:0})
            bad-reg (assoc-in r0 [:tombstones :regions] #{:region:0})]
        (is (= :id-reuse (error-of #(ids/allocate-col bad-col))))
        (is (= :id-reuse (error-of #(ids/allocate-region bad-reg))))
        (is (= :id-reuse (error-of #(ids/allocate-col bad-col))))))
    (testing "state helpers allocate monotonically"
      (let [s (st/make-state {:seed 1})
            [id1 s1] (ids/alloc-col s)
            [id2 s2] (ids/alloc-col s1)
            [rid1 s3] (ids/alloc-region s2)
            [rid2 s4] (ids/alloc-region s3)]
        (is (= [:col:0 :col:1 :region:0 :region:1] [id1 id2 rid1 rid2]))
        (is (= 2 (get-in s4 [:ids :next-col])))
        (is (= 2 (get-in s4 [:ids :next-region])))))))

(deftest scope-mapping-seed315-versioned-independent-stale
  (let [{:keys [state]} (fx/scope-mapping)
        f1 (ids/lookup-scope state :scope/f1)
        c1 (ids/lookup-scope state :scope/c1)]
    (is (= #{:col:0} (:columns f1)))
    (is (= #{:region:0} (:regions f1)))
    (is (= #{:col:1} (:columns c1)))
    (is (= #{:region:0} (:regions c1)))
    (is (= 1 (:mapping-epoch f1)))
    (is (= 1 (:mapping-epoch c1)))
    (is (= 1 (:schema-version f1)))
    (is (= 1 (:schema-version c1)))
    (is (= f1 (ids/lookup-scope state :scope/f1 1)))
    (is (true? (ids/scope-id? :scope/f1)))
    (is (true? (ids/scope-id? :scope/c1)))
    (is (false? (ids/scope-id? :region:0)))
    (is (false? (ids/scope-id? :col:0)))
    (testing "scope IDs never become column/region IDs or members"
      (is (= #{:col:0 :col:1 :col:2 :col:3} (set (keys (:columns state)))))
      (is (= :x (get-in state [:columns :col:3 :atom])))
      (is (= #{:region:0} (set (keys (:regions state)))))
      (is (= [:col:0 :col:1 :col:2]
             (get-in state [:regions :region:0 :members])))
      (is (nil? (ids/parse-id :scope/f1))))
    (testing "stale epoch and unknown scope reject deterministically"
      (is (= :stale-scope-epoch (error-of #(ids/lookup-scope state :scope/f1 0))))
      (is (= :stale-scope-epoch (error-of #(ids/lookup-scope state :scope/c1 0))))
      (is (= :unknown-scope (error-of #(ids/lookup-scope state :scope/missing))))
      (is (= :unknown-scope (error-of #(ids/lookup-scope state :region:0))))
      (is (= (error-of #(ids/lookup-scope state :scope/f1 2))
             (error-of #(ids/lookup-scope state :scope/f1 2)))))
    (testing "checkpoint restores the scope mapping table exactly"
      (let [r (cp/roundtrip state)]
        (is (= (:scope-mappings state) (:scope-mappings r)))
        (is (= (cp/encode (cp/checkpoint state))
               (cp/encode (cp/checkpoint r))))
        (is (= f1 (ids/lookup-scope r :scope/f1)))))))

(deftest scope-mapping-epoch-updates-and-rejections
  (let [s0 (st/make-state {:seed 9})
        ;; two observed events birth col:0 at t=2 -> region-map epoch 1
        s1 (st/commit (st/commit s0 {:observations [{:entity-id :a :features [0]}]})
                      {:observations [{:entity-id :a :features [0]}]})]
    (is (= 1 (:region-map-epoch s1)))
    (let [s2 (ids/add-scope-mapping s1 :scope/f1 {:columns [:col:0]
                                                  :regions []
                                                  :provenance [{:event 2}]})]
      (is (= 1 (:mapping-epoch (ids/lookup-scope s2 :scope/f1))))
      (testing "changing a mapping at the same region-map epoch errors"
        (is (= :scope-mapping-epoch
               (error-of #(ids/update-scope-mapping s2 :scope/f1
                                                    [:col:0 :col:1] [] []))))
        (is (= :scope-mapping-epoch
               (error-of #(ids/update-scope-mapping s2 :scope/f1
                                                    [:col:0] [:region:0] [])))))
      (testing "next structural epoch commits mapping update"
        (let [s3 (st/commit (st/commit s2 {:observations [{:entity-id :b :features [1]}]})
                            {:observations [{:entity-id :b :features [1]}]})
              _ (is (= 2 (:region-map-epoch s3)))
              s4 (ids/update-scope-mapping s3 :scope/f1 [:col:0 :col:1] [] [{:event 4}])]
          (is (= 2 (:mapping-epoch (ids/lookup-scope s4 :scope/f1))))
          (is (= #{:col:0 :col:1} (:columns (ids/lookup-scope s4 :scope/f1))))
          (is (= :stale-scope-epoch
                 (error-of #(ids/lookup-scope s4 :scope/f1 1))))))
      (testing "checkpoint preserves updated mapping and epoch"
        (let [r (cp/roundtrip s2)]
          (is (= (:scope-mappings s2) (:scope-mappings r)))
          (is (= 1 (:mapping-epoch (ids/lookup-scope r :scope/f1)))))))))
