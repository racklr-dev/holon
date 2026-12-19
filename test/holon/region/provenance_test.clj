(ns holon.region.provenance-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.region.provenance :as p]
            [holon.region.ids :as ids]
            [holon.bench.s1c-c0-fixtures :as fx]))

(deftest hierarchy-scc-and-recurrent
  (let [r (fx/hier-chain-cycle)
        lv #(get-in r [:levels %])
        r0 (fx/reg 0) r1 (fx/reg 1) r2 (fx/reg 2)
        r3 (fx/reg 3) r4 (fx/reg 4) r5 (fx/reg 5) r6 (fx/reg 6)]
    (is (= [0 1 2 3 3 3 4]
           (mapv lv [r0 r1 r2 r3 r4 r5 r6])))
    (is (= 0 (p/hierarchy-level r r0)))
    (is (= 4 (p/hierarchy-level r r6)))
    (is (= #{[r3 r4] [r4 r5] [r5 r3]} (:recurrent r)))
    (is (not (contains? (:recurrent r) [r0 r1])))
    (is (not (contains? (:recurrent r) [r0 r2])))
    (is (not (contains? (:recurrent r) [r1 r2])))
    (is (not (contains? (:recurrent r) [r2 r3])))
    (is (not (contains? (:recurrent r) [r3 r6])))
    (is (= 5 (count (:sccs r))))
    (is (= #{#{r0} #{r1} #{r2} #{r3 r4 r5} #{r6}}
           (set (map set (:sccs r)))))
    (testing "SCC members share level and order is deterministic"
      (is (= (lv r3) (lv r4) (lv r5)))
      (is (= r (fx/hier-chain-cycle)))
      (is (= (:sccs r)
             (vec (sort-by (fn [c] (mapv pr-str (sort-by pr-str c)))
                           (:sccs r))))))))

(deftest provenance-links-levels-and-join
  (let [r0 (fx/reg 0) r1 (fx/reg 1) r2 (fx/reg 2) r3 (fx/reg 3)
        prov (-> (p/make-provenance)
                 (p/add-link r0 r1 {:evidence :a})
                 (p/add-link r1 r2 {:evidence :b})
                 (p/add-link r2 r3 {:evidence :c}))
        res (p/analyze-provenance prov [r0 r1 r2 r3])]
    (is (= 3 (count (:links res))))
    (is (= {:levels {r0 0 r1 1 r2 2 r3 3}} (select-keys res [:levels])))
    (is (empty? (:recurrent res)))
    (testing "mixed raw inputs and cycle condensation"
      (let [prov2 (-> (p/make-provenance)
                      (p/add-link r0 r1 {})
                      (p/add-link r1 r0 {})
                      (p/add-link r0 r2 {}))
            res2 (p/analyze-provenance prov2 [r0 r1 r2])]
        (is (= #{[r0 r1] [r1 r0]} (:recurrent res2)))
        (is (= 1 (p/hierarchy-level res2 r2)))
        (is (= 0 (p/hierarchy-level res2 r0)))
        (is (= 0 (p/hierarchy-level res2 r1))))))
  (testing "spatial/temporal provenance join record"
    (let [j (p/join-record {:entity-id :e0 :region-id :region:1
                            :column-id :col:2 :event-id 7 :channel-id :ch
                            :spatial-evidence {:cell 9}
                            :temporal-evidence {:window [1 20]}})]
      (is (= {:entity-id :e0 :region-id :region:1 :column-id :col:2
              :event-id 7 :channel-id :ch :spatial-evidence {:cell 9}
              :temporal-evidence {:window [1 20]}} j)))))

(deftest provenance-kosaraju-parity-multiple-cycles
  (let [r0 (fx/reg 0) r1 (fx/reg 1) r2 (fx/reg 2) r3 (fx/reg 3)
        r4 (fx/reg 4) r5 (fx/reg 5)
        prov (-> (p/make-provenance)
                 (p/add-link r0 r1 {}) (p/add-link r1 r2 {})
                 (p/add-link r2 r0 {}) (p/add-link r1 r3 {})
                 (p/add-link r3 r4 {}) (p/add-link r4 r3 {})
                 (p/add-link r4 r5 {}) (p/add-link r5 r5 {}))
        res (p/analyze-provenance prov [r0 r1 r2 r3 r4 r5])
        res2 (p/analyze-provenance prov [r0 r1 r2 r3 r4 r5])]
    (is (= res res2))
    (is (= #{#{r0 r1 r2} #{r3 r4} #{r5}} (set (map set (:sccs res)))))
    (is (= #{[r0 r1] [r1 r2] [r2 r0] [r3 r4] [r4 r3]}
           (:recurrent res)))
    (is (= 2 (p/hierarchy-level res r5)))
    (is (= (:sccs res)
           (vec (sort-by (fn [c] (mapv pr-str (sort-by pr-str c))) (:sccs res)))))))
