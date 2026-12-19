(ns holon.agent.agenda-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.agenda :as ag]))

(deftest agenda-ranking-aging-expiry-and-capacity
  (let [a0 (ag/make-agenda {:max-entries 3 :ttl 5 :floor 0.1
                            :aging-rate 0.1 :aging-cap 1.0 :hysteresis 0.5})
        a1 (ag/update-agenda a0 {:health {:drive 0.4 :kind :health}
                                 :ammo {:drive 0.3 :kind :ammo}})
        scores (map :score (ag/ranking a1))
        a2 (reduce (fn [a _] (ag/update-agenda a {})) a1 (range 12))
        e-health (get-in a2 [:entries :health])]
    (is (= [:health :ammo] (map :id (ag/ranking a1))))
    (is (>= (first scores) (second scores)))
    (is (= :expired (:status e-health))
        "strong unserved concern ages then expires with a recorded reason, never silent drop")
    (is (some #(= :expired (:kind %)) (:log a2)))
    (is (empty? (ag/ranking a2)))))

(deftest agenda-hysteresis-promotion-and-preemption
  (let [a0 (ag/make-agenda {:hysteresis 0.2 :cooldown 1 :decay-rate 0.0})
        a1 (ag/update-agenda a0 {:health {:drive 0.6} :ammo {:drive 0.5}})
        a2 (ag/update-agenda a1 {:health {:drive 0.55} :ammo {:drive 0.7}})
        a3 (ag/resolve-concern (ag/update-agenda a2 {}) :health {:value 1.0})
        a4 (ag/update-agenda a3 {:ammo {:drive 0.4} :curiosity {:curiosity 0.3}})
        a5 (ag/update-agenda a4 {:health {:drive 0.1} :ammo {:drive 0.4}
                                 :curiosity {:curiosity 2.0}})]
    (is (= :health (:active a1)))
    (is (= :health (:active a2)) "dominant active stays within hysteresis margin")
    (is (= :ammo (:active (ag/update-agenda a2 {:health {:drive 0.1} :ammo {:drive 0.9}})))
        "critical challenger preempts past hysteresis")
    (is (= :ammo (:active a4))
        "after health resolves, next ranked concern (ammo) becomes active")
    (is (= :curiosity (:active a5))
        "strong curiosity can preempt once above margin")
    (is (= [:ammo] (ag/focus a4 1)))))

(deftest agenda-default-off-deterministic-edn
  (let [a0 (ag/make-agenda {})
        a1 (ag/update-agenda a0 {:a {:drive 0.5} :b {:drive 0.5}})]
    (is (= (ag/ranking a1) (ag/ranking a1)))
    (is (= a1 (edn/read-string (pr-str a1))))
    (is (= :a (:active a1)) "ties break deterministically by id")))
