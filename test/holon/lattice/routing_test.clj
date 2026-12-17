(ns holon.lattice.routing-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.bench.hawkes :as hawkes]
            [holon.controller :as ctl]
            [holon.lattice.model :as lat]
            [holon.lattice.routing :as routing]
            [holon.rng]
            [holon.scope.discover :as scope]))

(defn- cfg
  ([] (cfg {}))
  ([overrides]
   (merge {:channels 1 :decays [0.5 0.93] :forget 0.995 :level-discount 0.95 :prior-weight 6.0
           :share {:mu 0.8 :self-same 0.6 :self-cross 0.01 :parent-same 0.05 :parent-cross 0.002
                   :neighbor-same 0.08 :neighbor-cross 0.001}
           :scale-split [0.6 0.4] :max-branching 0.95}
          overrides)))

(deftest controller-selects-active-lattice-nodes
  (let [spec {:channels 1
              :nodes [{:id "busy" :base [3.0]} {:id "quiet" :base [0.2]}]}
        bins (:bins (hawkes/simulate spec 80 66))
        model (lat/create {:nodes [{:id "busy" :level 0} {:id "quiet" :level 0}]} (cfg {}))
        model (reduce (fn [m t] (lat/observe! m t (nth bins t))) model (range 80))
        c1 (ctl/make-controller {:max-experts 1 :uncertainty-weight 0.0 :cost-weight 0.0})
        c2 (ctl/make-controller {:max-experts 2 :uncertainty-weight 0.0 :cost-weight 0.0})
        sel1 (routing/active-nodes c1 model)
        sel2 (routing/active-nodes c2 model)]
    (is (= ["busy"] (:selected sel1)))
    (is (= #{"busy" "quiet"} (set (:selected sel2))))))

(deftest discovered-scopes-become-lattice-structure
  (let [r (holon.rng/make-rng 92)
        fam-a (vec (range 0 20))
        fam-b (vec (range 40 60))
        noise (vec (range 80 120))
        mk-var (fn [base]
                 (let [keep (mapv base (holon.rng/sample-indices r (count base) 10))
                       fill (holon.rng/sample-indices r (count noise) 10)
                       bits (into (set keep) (map #(nth noise (long %)) fill))]
                   (vec (sort bits))))
        sc (reduce (fn [sc _]
                     (first (scope/observe! sc (mk-var fam-a))))
                   (scope/make-scope {:n 128 :fine-threshold 0.7 :coarse-threshold 0.25})
                   (range 3))
        sc (reduce (fn [sc _]
                     (first (scope/observe! sc (mk-var fam-b))))
                   sc (range 3))
        struct (scope/scope->structure sc)
        coarse (filter #(= 1 (:level %)) (:nodes struct))
        fine (filter #(= 0 (:level %)) (:nodes struct))]
    (is (= 2 (count coarse)))
    (is (> (count fine) 2))
    (is (every? #(pos? (count (:parents %))) fine)
        "every fine scope has a coarse parent")
    (is (= (count fine) (reduce + (map #(count (:children %)) coarse))))
    (testing "the structure can build a lattice model and route its nodes"
      (let [model (lat/create struct (cfg {}))]
        (is (= (count (:nodes struct)) (count (:nodes model))))
        (let [sel (routing/active-nodes (ctl/make-controller {:max-experts 1}) model)]
          (is (= 1 (count (:selected sel)))))))))

(deftest uncertainty-keeps-falling-past-the-level-discount-window
  (let [spec {:channels 1 :nodes [{:id "a" :base [1.0]}]}
        bins (:bins (hawkes/simulate spec 400 73))
        structure {:nodes [{:id "a" :level 0}]}
        short (reduce (fn [m t] (lat/observe! m t (nth bins t)))
                      (lat/create structure (cfg {})) (range 5))
        long (reduce (fn [m t] (lat/observe! m t (nth bins t)))
                     (lat/create structure (cfg {})) (range 400))
        unc-of (fn [m]
                 (:uncertainty (first (routing/node-candidates m))))]
    (is (> (unc-of short) (unc-of long)))
    (is (< (unc-of long) 0.01)
        "after 400 observations uncertainty is far below the old 1/(1+20) floor")))
