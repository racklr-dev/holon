(ns bnm-ab.lattice-adapter-test
  "Concrete bnm adapter checks: bnm.geo kind mapping, explicit :kind
  annotation, wrapper pooling/restructure and bnm share defaults."
  (:require [bnm-ab.lattice-adapter :as la]
            [bnm.model :as bnm]
            [clojure.test :as t :refer [deftest is testing]]
            [holon.lattice.model :as lat]))

(deftest bnm-geo-kind-mapping
  (doseq [[id kind] [["world" :world]
                     ["r/asia" :region]
                     ["s/western-asia" :subregion]
                     ["USA|FRA" :dyad]
                     ["USA:GOV|USA:OPP" :pair]
                     ["USA:*" :rest]
                     ["USA:GOV" :actor]
                     ["USA.12" :province]
                     ["USA" :country]]]
    (is (= kind (la/kind-of id)) (str id " -> " (la/kind-of id)))
    (is (= kind (:kind (la/annotate-node {:id id :level 0}))))))

(deftest structure-annotation-preserves-fields-and-explicit-kind
  (let [st {:tracked {:dyads #{"USA|FRA"}}
            :nodes [{:id "USA" :level 2 :parents ["s/northern-america"]
                     :neighbors ["FRA"] :children ["USA:*"]}
                    {:id "USA|FRA" :level 0 :kind :custom :parents ["USA" "FRA"]
                     :neighbors [] :children []}]}
        a (la/annotate-structure st)]
    (is (= (:tracked st) (:tracked a)))
    (is (= :country (:kind (first (:nodes a)))))
    (is (= :custom (:kind (second (:nodes a))) ) "existing explicit :kind wins")
    (is (= ["s/northern-america"] (:parents (first (:nodes a)))))
    (is (= (first (:nodes st)) (dissoc (first (:nodes a)) :kind)))
    (is (= (second (:nodes st)) (second (:nodes a))))))

(deftest create-restructure-pooling-wrappers
  (is (= (:share bnm/defaults) la/bnm-share))
  (is (= 6 (:channels la/default-config)))
  (let [s0 {:nodes [{:id "USA" :level 2 :neighbors ["FRA"]}
                    {:id "FRA" :level 2 :neighbors ["USA"]}]}
        m0 (la/create-holon s0 {})
        obs (fn [t]
              {"USA" (double-array (for [c (range 6)] (+ 0.5 (double (mod (+ t c) 3)))))
               "FRA" (double-array (for [c (range 6)] (+ 0.2 (double (mod (+ t c 2) 2)))))})
        m (reduce (fn [mm t] (lat/observe! mm t (obs t))) m0 (range 30))
        pool (la/learn-pool m)]
    (is (= :country (:kind (lat/node m "USA"))))
    (is (= :country (:kind (lat/node m "FRA"))))
    (is (contains? (:mu pool) :country))
    (is (contains? (:shares pool) [:country :neighbor]))
    (is (= (:mu pool) (:mu (la/learn-pool m))))
    (is (= (set (keys (:shares pool)))
           (set (keys (:shares (la/learn-pool m))))))
    (let [s1 {:nodes [{:id "USA" :level 2 :neighbors ["FRA"]}
                      {:id "FRA" :level 2 :neighbors ["USA"]}
                      {:id "USA|FRA" :level 0 :parents ["USA" "FRA"]}]}
          m1 (la/restructure-holon m s1)
          new-node (lat/node m1 "USA|FRA")]
      (is (= :dyad (:kind new-node)))
      (is (= #{"USA" "FRA"} (set (:parents new-node))))
      (is (= [:self :parent :parent] (vec (:kinds new-node))))
      (is (every? #(< (Math/abs (- (double %) 0.8)) 1e-12) (vec (:mu-share new-node)))
          "new dyad kind falls back to hand-set mu share")
      (is (every? zero? (vec (:sa new-node))))
      (is (every? zero? (vec (:ta new-node))))
      (is (pos? (reduce + (vec (:ybar (lat/node m1 "USA")))))))))

(deftest core-kind-resolution-is-generic
  (let [plain (lat/create {:nodes [{:id "r/asia" :level 0}
                                   {:id "USA.12" :level 0}
                                   {:id "USA:GOV" :level 0}]} {:channels 1})]
    (is (every? #(= :default (:kind (lat/node plain %)))
                ["r/asia" "USA.12" "USA:GOV"])
        "core has no bnm id-pattern classification")
    (is (nil? (resolve 'holon.lattice.model/kind-of-id))))
  (let [m (lat/create {:nodes [{:id "x" :level 0}]}
                      {:channels 1 :kind-fn (fn [id] (if (= id "x") :thing :other))})]
    (is (= :thing (:kind (lat/node m "x"))))))

(defn -main [& _]
  (let [r (t/run-tests 'bnm-ab.lattice-adapter-test)]
    (System/exit (if (zero? (+ (:fail r) (:error r))) 0 1))))
