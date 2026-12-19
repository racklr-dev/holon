(ns holon.region.codespace-test
  (:require [clojure.test :refer [deftest is]]
            [holon.region.codespace :as cs]
            [holon.bench.s1c-c0-fixtures :as fx]))

(deftest slots-and-support-hysteresis
  (let [{:keys [state slots meta codespace]} (fx/code-slots)]
    (is (= 0 meta))
    (is (= [1 2] (get slots :ch0-k16)))
    (is (= [3 4 5] (get slots :ch1-k31)))
    (is (= [6] (get slots :ch2-k1)))
    (is (= {:slot 3 :block 0 :bit 31} (cs/outcome-slot codespace (fx/reg 0) :ch1-k31 31 14)))
    (is (= {:slot 4 :block 1 :bit 17} (cs/outcome-slot codespace (fx/reg 0) :ch1-k31 31 15)))
    (is (= {:slot 5 :block 2 :bit 17} (cs/outcome-slot codespace (fx/reg 0) :ch1-k31 31 30)))
    (let [c1 (cs/update-support codespace (fx/reg 0) :ch1-k31 31
                                (assoc (vec (repeat 31 0.0)) 0 0.14))]
      (is (empty? (get-in c1 [:slots 3 :support-bits])))
      (let [c2 (cs/update-support c1 (fx/reg 0) :ch1-k31 31
                                  (assoc (vec (repeat 31 0.0)) 0 0.16))]
        (is (contains? (get-in c2 [:slots 3 :support-bits]) 17))
        (let [c3 (cs/update-support c2 (fx/reg 0) :ch1-k31 31
                                    (assoc (vec (repeat 31 0.0)) 0 0.06))]
          (is (contains? (get-in c3 [:slots 3 :support-bits]) 17))
          (let [c4 (cs/update-support c3 (fx/reg 0) :ch1-k31 31
                                      (assoc (vec (repeat 31 0.0)) 0 0.04))]
            (is (not (contains? (get-in c4 [:slots 3 :support-bits]) 17))))))))
  (let [{:keys [state exhaustion]} (fx/code-exhaustion)]
    (is (false? (:ok? exhaustion)))
    (is (= :region-code-space-exhausted (:error exhaustion)))
    (let [[cs' allocs] (cs/expand-codespace (:codespace state)
                                            {:version 2 :capacity 8
                                             :from-version 1
                                             :requests [{:kind :channel :region-id (fx/reg 0)
                                                         :channel-id :ch3 :block-index 0}]})]
      (is (= 2 (:version cs')))
      (is (= 1 (count allocs)))
      (is (some #(= :code-space-expand (:kind %)) (:ledger cs')))
      (is (thrown? Exception (cs/repair-without-version cs' {}))))))
