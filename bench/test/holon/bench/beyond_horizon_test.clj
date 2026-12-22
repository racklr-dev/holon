(ns holon.bench.beyond-horizon-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.bench.beyond-horizon :as bench]
            [holon.agent.semimarkov :as sm]))

(deftest sparse-reward-beyond-primitive-horizon-gate
  (let [result (bench/run-all)
        arms (:arms result)
        learned (:hierarchical arms)
        primitive (:primitive arms)
        frozen (:frozen arms)
        shuffled (:shuffled-transitions arms)
        no-reward (:no-reward arms)]
    (is (= 12 (:distance result)))
    (is (= 3 (:primitive-horizon result)))
    (is (<= 3 (:option-horizon result)))
    (is (= (sm/reach-option-id :s0 :s1) (:initial-option learned))
        "learned option geometry and goal projection point toward the distal reward")
    (is (true? (:reached? learned)))
    (is (= 12 (:steps learned)))
    (is (= 1.0 (:reward learned)))
    (is (false? (:reached? primitive))
        "primitive horizon 3 cannot see a reward twelve transitions away")
    (is (false? (:reached? frozen))
        "without learned transitions no goal potential reaches the root")
    (is (false? (:reached? shuffled))
        "a placebo graph cannot substitute for learned transition geometry")
    (is (false? (:reached? no-reward))
        "identical geometry without reward cannot create an oracle subgoal")
    (is (true? (get-in result [:checks :hierarchical-beats-primitive])))
    (is (true? (get-in result [:checks :hierarchical-beats-frozen])))
    (is (true? (get-in result [:checks :hierarchical-beats-placebo])))
    (is (true? (get-in result [:checks :hierarchical-beats-no-reward])))))

(deftest beyond-horizon-report-is-deterministic-and-generic
  (let [a (bench/run-all)
        b (bench/run-all)]
    (is (= a b))
    (is (= :beyond-horizon (:benchmark a)))
    (is (= [:primitive :hierarchical :frozen :shuffled-transitions :no-reward]
           (mapv :arm (:config a))))
    (testing "the task contains only generic state, action, and reward signals"
      (is (= #{:s0 :s1 :s2 :s3 :s4 :s5 :s6 :s7 :s8 :s9 :s10 :s11 :s12}
             (set (:states a))))
      (is (= #{:reward/external}
             (set (keys (:preferences a))))))))
