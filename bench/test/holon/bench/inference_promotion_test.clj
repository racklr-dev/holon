(ns holon.bench.inference-promotion-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is]]
            [holon.canonical :as canon]))

(def ^:private stage5a-seeds [21 22 23 24 25 26 27 28])
(def ^:private stage5a-scenarios
  [:basic :health_gathering :defend_the_center
   :wide_multiroom :multi_room_sparse])
(def ^:private stage5a-arms
  [:hierarchical :legacy-hierarchy :legacy-noskill :legacy-scope-soft
   :frozen-hierarchical :random-exploration :fixed-G :fixed-Pi
   :top-down-only :no-emission :no-habit-prior :no-F-growth
   :shuffled-coupling :zero-Pi :no-coupling])
(def ^:private stage5a-ablation-arms
  [:fixed-G :fixed-Pi :top-down-only :no-emission :no-habit-prior
   :no-F-growth :shuffled-coupling :zero-Pi :no-coupling])

(deftest historical-stage5a-recorded-artifact-roundtrip
  (let [path "bench/results/inference-promotion/summary.edn"
        text (slurp path)
        s (edn/read-string text)
        gate (:gate s)]
    (is (= text (str (canon/canonical-edn s) "\n"))
        "pre-cutover Stage 5a artifact stays canonical and unchanged")
    (is (= :inference-promotion (:benchmark s)))
    (is (= :5a (:stage s)))
    (is (= stage5a-seeds (:seeds s)))
    (is (= (set stage5a-scenarios) (set (keys (:scenarios s)))))
    (is (= stage5a-arms (vec (:arms s))))
    (is (true? (:pre-registered gate)))
    (is (= :promote (:decision gate)))
    (is (false? (:defaults-changed? gate)))
    (is (= #{:all-non-inferior? :credible-gain? :latency-ok?
             :timeout-ok? :capacity-ok?}
           (set (keys (:checks gate)))))
    (is (true? (every? true? (vals (:checks gate)))))
    (doseq [kind stage5a-scenarios]
      (let [sc (get-in s [:scenarios kind])]
        (is (= (set stage5a-arms) (set (keys (:arms sc))))
            (str kind " arms"))
        (is (map? (:checks sc)))
        (is (true? (every? true? (vals (:checks sc)))))
        (is (map? (:latency sc)))
        (doseq [arm (remove #{:hierarchical} stage5a-arms)]
          (is (number? (get-in sc [:contrasts arm :mean]))
              (str kind " " arm)))))
    (doseq [arm stage5a-ablation-arms]
      (is (map? (get-in gate [:ablation-contrasts arm :multi_room_sparse])))
      (is (map? (get-in gate [:aggregate-ablation-contrasts arm]))))))
