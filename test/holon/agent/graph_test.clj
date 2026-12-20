(ns holon.agent.graph-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.graph :as g]))

(defn- approx= [a b] (< (Math/abs (- (double a) (double b))) 1.0e-6))

(deftest graph-symmetric-eigen-known-spectrum
  (let [a [[2.0 1.0] [1.0 2.0]]
        res (g/symmetric-eigen a)
        vals (:values res)
        vecs (:vectors res)]
    (is (= 2 (count vals)))
    (is (approx= 3.0 (nth vals 0)))
    (is (approx= 1.0 (nth vals 1)))
    (is (= 2 (count vecs)))
    (doseq [[lam v] (map vector vals vecs)]
      (let [av (for [i (range 2)]
                 (reduce + 0.0 (for [j (range 2)]
                                 (* (double (get-in a [i j]))
                                    (double (nth v j))))))]
        (doseq [i (range 2)]
          (is (approx= (nth av i) (* (double lam) (double (nth v i)))))
          (is (approx= 1.0 (reduce + 0.0 (map #(* (double %) (double %)) v)))
              "eigenvector is unit length"))))
    (let [[v0 v1] vecs]
      (is (approx= 0.0 (reduce + 0.0 (map #(* (double %1) (double %2)) v0 v1)))
          "eigenvectors are orthogonal"))))

(deftest graph-transition-graph-pruning-stationary-and-components
  (let [ev {:states [:a :b :c :d :z]
            :edges [[:a :b 5.0] [:b :a 5.0] [:b :c 1.0]
                    [:c :d 5.0] [:d :c 5.0]]}
        gr (g/transition-graph ev {:min-edge-count 2.0})]
    (is (= [:a :b :c :d :z] (:states gr)))
    (is (= {:a {:b 5.0} :b {:a 5.0} :c {:d 5.0} :d {:c 5.0}}
           (:counts gr))
        "edges below min-edge-count are pruned")
    (is (= 1.0 (reduce + 0.0 (vals (get-in gr [:rows :a])))))
    (is (= 1.0 (reduce + 0.0 (vals (:stationary gr)))) "stationary sums to one")
    (is (contains? (:stationary gr) :z))
    (is (= [[:a :b] [:c :d] [:z]]
           (mapv vec (g/weak-components (:rows gr) (:states gr)))))
    (is (= 1 (g/shortest-path-diameter
              {:a #{:b} :b #{:a} :c #{} :d #{:c} :z #{}}))
        "diameter is the max finite shortest path across components")
    (testing "action-model evidence marginalizes actions"
      (let [model {:schema-version 1 :type :action-model :actions 2
                   :states 2 :outcomes 1 :prior 1.0 :forget 1.0
                   :transition-counts [10.0 0.0 0.0 10.0
                                       0.0 1.0 0.0 0.0]}
            gr2 (g/transition-graph {:action-model model :state-ids [:x :y]}
                                    {:min-edge-count 1.0})]
        (is (= [:x :y] (:states gr2)))
        (is (approx= 10.0 (get-in gr2 [:counts :x :x])))
        (is (approx= 1.0 (get-in gr2 [:counts :x :y])))
        (is (approx= 10.0 (get-in gr2 [:counts :y :y])))
        (is (approx= (/ 10.0 11.0) (get-in gr2 [:rows :x :x])))))
    (testing "invalid evidence fails deterministically"
      (is (thrown? Exception (g/transition-graph {:edges [[:a :b -1.0]]} {})))
      (is (thrown? Exception (g/transition-graph {:edges [[:a :b :bad]]} {}))))))
