(ns holon.bench.inference-promotion-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.bench.inference-promotion :as promo]
            [holon.canonical :as canon]))

(defn- strip-latency [x]
  (cond
    (map? x) (into {}
                   (for [[k v] x
                         :when (not (contains? #{:latency :step-ms :elapsed-ms
                                                 :latency-ms :state-bytes
                                                 :hierarchical-step-ms
                                                 :legacy-step-ms
                                                 :latency-ok?} k))]
                     [k (strip-latency v)]))
    (sequential? x) (mapv strip-latency x)
    :else x))

(defn- small-opts []
  {:seeds [21 22] :episodes 1 :scenarios [:multi_room_sparse]
   :arms [{:arm :hierarchical :inference-mode :hierarchical}
          {:arm :legacy-hierarchy :inference-mode :legacy}
          {:arm :legacy-noskill :inference-mode :legacy :noskill? true}
          {:arm :random-exploration :random? true}
          {:arm :fixed-G :inference-mode :hierarchical
           :ablate {:learn-coupling? false}}]})

(deftest promotion-matrix-deterministic-and-gate-shape
  (let [s1 (promo/run-all (small-opts))
        s2 (promo/run-all (small-opts))
        gate (:gate s1)]
    (is (= (strip-latency s1) (strip-latency s2)))
    (is (= :inference-promotion (:benchmark s1)))
    (is (= :5a (:stage s1)))
    (is (contains? #{:promote :do-not-promote} (:decision gate)))
    (is (true? (:pre-registered gate)))
    (is (false? (:defaults-changed? gate)))
    (is (= #{:all-non-inferior? :credible-gain? :latency-ok?
             :timeout-ok? :capacity-ok?}
           (set (keys (:checks gate)))))
    (let [sc (get-in gate [:scenario-checks :multi_room_sparse])]
      (is (map? sc))
      (is (number? (:hierarchical-step-ms sc)))
      (is (number? (:legacy-step-ms sc)))
      (is (map? (:legacy-contrast sc))))
    (is (map? (get-in gate [:ablation-contrasts :fixed-G
                            :multi_room_sparse])))
    (is (map? (get-in gate [:aggregate-contrasts :legacy-hierarchy])))
    (is (map? (get-in s1 [:scenarios :multi_room_sparse :checks])))))

(deftest promotion-recorded-artifact-roundtrip
  (let [path "bench/results/inference-promotion/summary.edn"
        text (slurp path)
        s (edn/read-string text)
        gate (:gate s)]
    (is (= text (str (canon/canonical-edn s) "\n")))
    (is (= :inference-promotion (:benchmark s)))
    (is (= :5a (:stage s)))
    (is (= promo/held-out-seeds (:seeds s)))
    (is (= (set promo/scenarios) (set (keys (:scenarios s)))))
    (is (= (mapv :arm promo/matrix-arms) (:arms s)))
    (is (true? (:pre-registered gate)))
    (is (contains? #{:promote :do-not-promote} (:decision gate)))
    (is (false? (:defaults-changed? gate)))
    (is (= (set (map :arm promo/matrix-arms))
           (set (keys (get-in s [:scenarios :basic :arms])))))
    (doseq [kind promo/scenarios]
      (let [sc (get-in s [:scenarios kind])]
        (is (= (set (map :arm promo/matrix-arms)) (set (keys (:arms sc))))
            (str kind " arms"))
        (is (map? (:checks sc)))
        (is (true? (every? true? (vals (:checks sc)))))
        (is (map? (:latency sc)))
        (doseq [arm [:legacy-hierarchy :legacy-noskill :fixed-G :fixed-Pi
                     :top-down-only :no-emission :no-habit-prior
                     :no-F-growth :shuffled-coupling :zero-Pi
                     :no-coupling :random-exploration]]
          (is (number? (get-in sc [:contrasts arm :mean]))
              (str kind " " arm)))))
    (doseq [arm promo/ablation-arms]
      (is (map? (get-in gate [:ablation-contrasts arm :multi_room_sparse])))
      (is (map? (get-in gate [:aggregate-ablation-contrasts arm]))))
    (is (= #{:all-non-inferior? :credible-gain? :latency-ok?
             :timeout-ok? :capacity-ok?}
           (set (keys (:checks gate)))))))
