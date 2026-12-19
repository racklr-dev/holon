(ns holon.region.checkpoint-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.region.state :as st]
            [holon.region.checkpoint :as cp]
            [holon.region.ids :as ids]
            [holon.region.codespace :as cs]))

(deftest checkpoint-roundtrip-and-errors
  (let [s0 (st/make-state {:seed 1 :initial-columns [{:id (ids/col-id 0) :atom :a}]
                           :initial-regions [{:id (ids/region-id 0) :members [(ids/col-id 0)]
                                              :channels {:c {:type :binary :K 2 :prior {:alpha 1 :beta 1}
                                                             :support-bins [{:outcome 0} {:outcome 1}]}}}]})
        s1 (st/commit s0 {})
        text (cp/encode (cp/checkpoint s1))
        restored (cp/restore text)]
    (is (= (cp/encode (cp/checkpoint s1)) (cp/encode (cp/checkpoint restored))))
    (is (= (:observation-epoch s1) (:observation-epoch restored)))
    (let [hashes (cp/serialize-value (:schema-hashes (cp/checkpoint s1)))
          epochs (:epochs (cp/checkpoint s1))]
      (is (thrown? Exception (cp/restore text {:expected-schema-hashes (assoc hashes :lattice "bad")})))
      (is (thrown? Exception (cp/restore text {:expected-epochs (assoc epochs :observation 99)})))
      (is (thrown? Exception (cp/restore text {:expected-checkpoint-version 2})))
      (let [r (cp/restore text {:expected-checkpoint-version 2
                                :explicit-remap {:from-version 1 :to-version 2 :entries [{:kind :schema-migrate}]}})]
        (is (some #(= :schema-migrate (:kind %)) (:ledger r)))))))
