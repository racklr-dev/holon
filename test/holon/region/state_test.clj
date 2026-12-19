(ns holon.region.state-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.region.state :as st]
            [holon.region.ids :as ids]))

(deftest shared-event-counter-and-rollback
  (let [s0 (st/make-state {:seed 1})
        s1 (st/commit s0 {})
        s2 (st/commit s1 {})]
    (is (= 1 (:observation-epoch s1) (:stream-event-index s1)))
    (is (= 2 (:observation-epoch s2) (:stream-event-index s2)))
    (is (= (:observation-epoch s2) (:stream-event-index s2)))
    (is (= 0 (:region-map-epoch s1) (:output-epoch s1)))
    (testing "rollback leaves state untouched"
      (let [before (st/make-state {:seed 2 :initial-columns [{:id (ids/col-id 0)}]})]
        (is (thrown? Exception (st/commit before {:observations [{:features [0]}]})))
        (is (= before before))))))
