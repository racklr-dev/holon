(ns holon.bench.hierarchical-inference-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.bench.hierarchical-inference :as bench]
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
  {:seeds [11 12] :episodes 1
   :arms (take 5 bench/arms)})

(deftest hierarchical-inference-benchmark-is-deterministic
  (let [s1 (bench/run-all (small-opts))
        s2 (bench/run-all (small-opts))]
    (is (= (strip-latency s1) (strip-latency s2))
        "deterministic fields repeat across runs")
    (is (= 1 (:schema-version s1)))
    (is (= :hierarchical-inference-mode (:benchmark s1)))
    (is (= (set bench/scenarios) (set (keys (:scenarios s1)))))
    (is (= (mapv :arm (:arms (small-opts))) (:arms s1)))))

(deftest hierarchical-inference-benchmark-arms-contrasts-and-diagnostics
  (let [s (bench/run-all {:seeds [11 12] :episodes 1
                          :arms [(first bench/arms)
                                 (second bench/arms)
                                 (nth bench/arms 2)
                                 (nth bench/arms 3)
                                 (nth bench/arms 4)
                                 (nth bench/arms 5)]})]
    (doseq [kind bench/scenarios]
      (let [{:keys [config arms contrasts sweep]} (get-in s [:scenarios kind])]
        (is (= [11 12] (:seeds config)))
        (is (= 1 (long (:episodes config))))
        (is (pos? (long (:max-steps config))))
        (testing (str kind " hierarchical arm records inference telemetry")
          (let [h (get arms :hierarchical)
                l (get arms :legacy-hierarchy)]
            (is (pos? (double (:mean-inference-free-energy h))))
            (is (zero? (double (:mean-inference-free-energy l))))
            (is (number? (:mean-policy-complexity h)))
            (is (map? (:latency h)))
            (is (map? (:learning-diagnostics h)))
            (is (= 2 (count (:per-seed h))))
            (is (contains? (:latency h) :step-ms))
            (is (contains? (:latency h) :state-bytes))))
        (testing (str kind " paired-seed contrasts and capacity diagnostics")
          (doseq [arm [:legacy-hierarchy :legacy-noskill :frozen-hierarchical
                       :random-control :hierarchical-no-coupling]]
            (let [c (get contrasts arm)]
              (is (map? c) (str kind " " arm))
              (is (number? (:mean c)))
              (is (number? (:lo c)))
              (is (number? (:hi c)))))
          (is (contains? sweep :configs))
          (is (contains? sweep :comparisons)))))))

(deftest hierarchical-inference-recorded-artifact-roundtrip
  (let [path "bench/results/hierarchical-inference/summary.edn"
        text (slurp path)
        s (edn/read-string text)]
    (is (= text (str (canon/canonical-edn s) "\n")))
    (is (= 1 (:schema-version s)))
    (is (= :hierarchical-inference-mode (:benchmark s)))
    (is (= bench/seeds (:seeds s)))
    (is (= (mapv :arm bench/arms) (vec (:arms s))))
    (is (= (set bench/scenarios) (set (keys (:scenarios s)))))
    (is (true? (:held-out-seeds s)))
    (doseq [kind bench/scenarios]
      (let [{:keys [arms contrasts]} (get-in s [:scenarios kind])]
        (is (= (set (map :arm bench/arms)) (set (keys arms))))
        (doseq [arm [:hierarchical :legacy-hierarchy :legacy-noskill
                     :frozen-hierarchical :random-control
                     :hierarchical-no-coupling :hierarchical-no-emission
                     :hierarchical-zero-control :hierarchical-shuffled-goal
                     :hierarchical-no-precision]]
          (let [a (get arms arm)]
            (is (map? a) (str kind " " arm))
            (is (number? (:mean-reward a)))
            (is (<= 0.0 (double (:success-rate a)) 1.0))
            (is (= bench/seeds (vec (sort (keys (:per-seed a))))))
            (is (map? (:latency a)))
            (is (map? (:learning-diagnostics a)))))
        (doseq [arm [:legacy-hierarchy :legacy-noskill :frozen-hierarchical
                     :random-control :hierarchical-no-coupling
                     :hierarchical-no-emission :hierarchical-zero-control
                     :hierarchical-shuffled-goal :hierarchical-no-precision]]
          (is (number? (get-in contrasts [arm :mean]))))
        (testing (str kind " hierarchical path uses inference telemetry")
          (is (pos? (double (get-in arms [:hierarchical
                                          :mean-inference-free-energy]))))
          (is (zero? (double (get-in arms [:legacy-hierarchy
                                           :mean-inference-free-energy])))))))))
