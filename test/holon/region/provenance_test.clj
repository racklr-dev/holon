(ns holon.region.provenance-test
  (:require [clojure.test :refer [deftest is]]
            [holon.region.provenance :as p]
            [holon.bench.s1c-c0-fixtures :as fx]))

(deftest hierarchy-scc-and-recurrent
  (let [r (fx/hier-chain-cycle)
        lv #(get-in r [:levels %])]
    (is (= [0 1 2 3 3 3 4] (mapv lv (map fx/reg (range 7)))))
    (is (= #{[(fx/reg 3) (fx/reg 4)] [(fx/reg 4) (fx/reg 5)] [(fx/reg 5) (fx/reg 3)]}
           (:recurrent r)))))
