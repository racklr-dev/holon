(ns holon.architecture-eow4-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.arbiter :as arb]
            [holon.agent.habitual :as habitual]
            [holon.sensorimotor.runtime :as rt]
            [holon.sensorimotor.runtime-test]))

(defn- approx= [a b]
  (< (Math/abs (- (double a) (double b))) 1e-9))

(defn- synthetic-opts []
  ((var-get (resolve 'holon.sensorimotor.runtime-test/synthetic-opts))))

(deftest habitual-soft-trace-cut-is-default-and-configurable
  (let [base (habitual/make-habitual {:actions 2 :n-inputs 2
                                      :gamma 1.0 :lambda 1.0 :eta 0.5
                                      :trace-prune 0.0})
        seeded (assoc base :weights {0 {0 0.0} 1 {0 1.0}}
                           :traces {0 {0 1.0} 1 {1 1.0}})
        default (habitual/learn seeded [0] 0 0.0 [0] false)
        watkins (habitual/learn seeded [0] 0 0.0 [0] false
                                {:trace-cut-mode :watkins})
        soft (habitual/learn seeded [0] 0 0.0 [0] false
                             {:trace-cut-mode :soft :trace-cut-decay 0.25})]
    (is (= 1.0 (get-in default [:traces 0 0])))
    (is (contains? (:traces default) 1)
        "default soft cut keeps off-policy trace instead of wiping it")
    (is (approx= 0.5 (get-in default [:traces 1 1]))
        "default soft decay is trace-cut-decay 0.5")
    (is (= {0 {0 1.0}} (:traces watkins))
        "legacy Watkins full wipe remains opt-in via config")
    (is (approx= 0.25 (get-in soft [:traces 1 1])))))

(deftest habitual-replacing-traces-bound-static-features
  (let [h0 (habitual/make-habitual {:actions 2 :n-inputs 4 :gamma 1.0
                                    :lambda 1.0 :eta 0.5 :trace-prune 0.0
                                    :trace-cap 64})
        static (reduce (fn [h _] (habitual/learn h [0 1] 0 0.0 [0 1] false))
                       h0 (range 100))
        legacy (reduce (fn [h _] (habitual/learn h [0 1] 0 0.0 [0 1] false
                                                  {:trace-update-mode :accumulate
                                                   :trace-max nil}))
                       h0 (range 100))
        bounded (reduce (fn [h _] (habitual/learn h [0 1] 0 0.0 [0 1] false
                                                   {:trace-update-mode :accumulate
                                                    :trace-max 2.0}))
                        h0 (range 100))]
    (is (approx= 1.0 (get-in static [:traces 0 0])))
    (is (approx= 1.0 (get-in static [:traces 0 1])))
    (is (every? #(<= (Math/abs (double %)) 1.0)
                (mapcat vals (vals (:traces static))))
        "default replacing traces stay bounded on static features")
    (is (approx= 100.0 (get-in legacy [:traces 0 0]))
        "legacy accumulating traces remain accessible")
    (is (approx= 2.0 (get-in bounded [:traces 0 0]))
        "accumulate mode clamps at trace-max")
    (is (every? #(Double/isFinite (double %))
                (mapcat vals (vals (:weights static)))))
    (is (= static (habitual/restore (habitual/snapshot static))))
    (is (thrown? Exception
                 (habitual/make-habitual {:actions 2 :n-inputs 4
                                          :trace-update-mode :bogus})))
    (is (thrown? Exception
                 (habitual/make-habitual {:actions 2 :n-inputs 4
                                          :trace-max 0.0})))))

(deftest arbiter-td-target-and-value-estimates-are-pure
  (let [a0 (-> (arb/make-arbiter {:feature-width 4 :prior-var 0.04
                                  :sigma2 0.02 :forget 1.0 :explore :greedy})
               (arb/add-candidate 0)
               (arb/add-candidate 1))
        a1 (arb/observe a0 0 [0] 1.0)
        a2 (arb/observe a1 1 [1] 2.0)
        before-state (arb/candidate-state a2 0)
        estimates (arb/value-estimates a2 {0 [0] 1 [1]})
        target (arb/td-target a2 0.5 0.9 {:next-features-by-id {0 [0] 1 [1]}})
        terminal (arb/td-target a2 0.5 0.9
                                {:next-features-by-id {0 [0] 1 [1]}
                                 :terminal? true})
        max-v (apply max (vals estimates))]
    (is (approx= (/ (* 0.04 1.0) 0.06) (get estimates 0)))
    (is (approx= (/ (* 0.04 2.0) 0.06) (get estimates 1)))
    (is (approx= (+ 0.5 (* 0.9 max-v)) target))
    (is (approx= 0.5 terminal))
    (is (approx= 0.5 (arb/td-target a0 0.5 0.9 {:next-features-by-id {}}))
        "empty/no-value bootstrap falls back to reward")
    (is (= before-state (arb/candidate-state a2 0))
        "value-estimates/td-target do not mutate posterior state")
    (is (thrown? Exception
                 (arb/td-target a2 0.5 1.5 {:next-features-by-id {0 [0]}})))
    (is (thrown? Exception
                 (arb/td-target a2 Double/NaN 0.9 {:next-features-by-id {0 [0]}})))))

(deftest runtime-default-policy-has-no-arbiter-voter
  (let [base (synthetic-opts)
        arb0 (get-in base [:initial :arbiter])
        opts (-> base
                 (assoc-in [:initial :arbiter] arb0)
                 (assoc-in [:config :arbiter-bootstrap?] true)
                 (assoc-in [:config :arbiter-gamma] 0.9))
        r1 (rt/step (rt/make-runtime opts))
        sel (get-in r1 [:decision :selection])]
    (is (nil? (:arbiter r1))
        "runtime no longer maintains a separate arbiter loop")
    (is (= (:arbiter arb0) (:arbiter (assoc base :seed 1)))
        "fixture arbiter state is ignored")
    (is (not (contains? (:proposal-scores sel) :arbiter)))
    (is (not (contains? (:weights sel) :arbiter)))
    (is (nil? (:arbiter-proposal (:decision r1))))))

