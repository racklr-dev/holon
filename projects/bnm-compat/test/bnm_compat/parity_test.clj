(ns bnm-compat.parity-test
  (:require [bnm-compat.compare :as cmp]
            [bnm-compat.test-util :as tu]
            [bnm-scenario.interp :as interp]
            [bnm-scenario.synthetic :as synthetic]
            [bnm.store :as bstore]
            [clojure.test :refer [deftest is testing]]))

(deftest synthetic-daily-stream-parity
  (let [expected (tu/read-edn (tu/fixture "synthetic-parity.edn"))
        actual (interp/run synthetic/scenario (bstore/memory-store))
        d (cmp/diff expected actual 1e-9)]
    (is (= "synthetic" (:scenario actual)))
    (is (= (mapv :id (:steps expected)) (mapv :id (:steps actual))))
    (is (= (count (:steps expected)) (count (:steps actual))))
    (is (empty? d)
        (str "synthetic parity diffs: " (pr-str (vec (take 8 d)))))
    (is (< (cmp/max-number-diff expected actual) 1e-9))
    (testing "every recorded state checkpoint, outlook, record, risks, connections, labels and drivers matched"
      (is (some #(= "outlook-final" (:id %)) (:steps actual)))
      (is (some #(= "record-final" (:id %)) (:steps actual)))
      (is (some #(= "drivers-final" (:id %)) (:steps actual)))
      (is (some #(= "save-w7" (:id %)) (:steps actual)))
      (is (some #(= "load-w7" (:id %)) (:steps actual))))))
