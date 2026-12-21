(ns holon.bench.retirement-ablation-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is]]
            [holon.bench.retirement-ablation :as ablation]
            [holon.canonical :as canon]))

(defn- strip-latency [x]
  (cond
    (map? x) (into {}
                   (for [[k v] x
                         :when (not (contains? #{:latency :step-ms :elapsed-ms
                                                 :latency-ms :state-bytes} k))]
                     [k (strip-latency v)]))
    (sequential? x) (mapv strip-latency x)
    :else x))

(defn- small-opts []
  {:seeds [31 32] :episodes 1 :scenarios [:multi_room_sparse]
   :arms [(first ablation/arms)
          (nth ablation/arms 3)
          (nth ablation/arms 5)
          (nth ablation/arms 7)]})

(deftest retirement-ablation-deterministic-and-shaped
  (let [s1 (ablation/run-all (small-opts))
        s2 (ablation/run-all (small-opts))
        arms (mapv :arm (:arms (small-opts)))
        sc (get-in s1 [:scenarios :multi_room_sparse])]
    (is (= (strip-latency s1) (strip-latency s2)))
    (is (= :post-cutover-retirement (:benchmark s1)))
    (is (= [31 32] (:seeds s1)))
    (is (= arms (:arms s1)))
    (is (= (set arms) (set (keys (:arms sc)))))
    (is (true? (every? true? (vals (:checks sc)))))
    (doseq [arm (remove #{:hierarchical} arms)]
      (is (number? (get-in sc [:contrasts arm :mean])))
      (is (number? (get-in s1 [:aggregate-contrasts arm :mean]))))))

(deftest retirement-recorded-artifact-roundtrip
  (let [path "bench/results/retirement-ablation/summary.edn"
        text (slurp path)
        s (edn/read-string text)]
    (is (= text (str (canon/canonical-edn s) "\n")))
    (is (= :post-cutover-retirement (:benchmark s)))
    (is (= ablation/seeds (:seeds s)))
    (is (= (mapv :arm ablation/arms) (vec (:arms s))))
    (is (= (set ablation/scenarios) (set (keys (:scenarios s)))))
    (doseq [kind ablation/scenarios
            :let [sc (get-in s [:scenarios kind])]]
      (is (true? (every? true? (vals (:checks sc)))))
      (doseq [arm (remove #{:hierarchical} (map :arm ablation/arms))]
        (is (number? (get-in sc [:contrasts arm :mean]))))
      (is (pos? (double (get-in sc [:arms :hierarchical
                                    :mean-inference-free-energy])))))
    (doseq [arm (remove #{:hierarchical} (map :arm ablation/arms))]
      (is (number? (get-in s [:aggregate-contrasts arm :mean]))))))
