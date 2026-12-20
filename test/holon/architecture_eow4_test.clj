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
                (tree-seq coll? seq (:weights static))))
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
        vals (arb/value-estimates a2 {0 [0] 1 [1]})
        target (arb/td-target a2 0.5 0.9 {:next-features-by-id {0 [0] 1 [1]}})
        terminal (arb/td-target a2 0.5 0.9
                                {:next-features-by-id {0 [0] 1 [1]}
                                 :terminal? true})
        max-v (apply max (vals vals))]
    (is (approx= (/ (* 0.04 1.0) 0.06) (get vals 0)))
    (is (approx= (/ (* 0.04 2.0) 0.06) (get vals 1)))
    (is (approx= (+ 0.5 (* 0.9 max-v)) target))
    (is (approx= 0.5 terminal))
    (is (approx= 0.5 (arb/td-target a0 0.5 0.9 {:next-features-by-id {}}))
        "empty/no-value bootstrap falls back to reward")
    (is (= a2 (assoc a2 :rng (:rng a2))))
    (is (= (arb/candidate-state a2 0)
           (arb/candidate-state (arb/observe a2 0 [2] 1.0) 0))
        "value-estimates/td-target do not mutate posterior state")
    (is (thrown? Exception
                 (arb/td-target a2 0.5 1.5 {:next-features-by-id {0 [0]}})))
    (is (thrown? Exception
                 (arb/td-target a2 Double/NaN 0.9 {:next-features-by-id {0 [0]}})))))

(deftest runtime-arbiter-bootstrap-training-path
  (testing "explicit next-phi bootstraps target in the same step"
    (let [base (synthetic-opts)
          arb0 (get-in base [:initial :arbiter])
          arb-seeded (arb/observe arb0 0 [0] 5.0)
          opts (-> base
                   (assoc-in [:initial :arbiter] arb-seeded)
                   (assoc-in [:config :next-phi-fn] (fn [_] [0]))
                   (assoc-in [:config :arbiter-gamma] 0.5))
          r1 (rt/step (rt/make-runtime opts))
          chosen (get-in r1 [:decision :action])
          phi1 (vec (get-in r1 [:decision :phi]))
          credited (double (:credit-reward r1))
          next-fm {0 [0] 1 [0]}
          target (arb/td-target arb-seeded credited 0.5
                                {:next-features-by-id next-fm})
          expected (arb/observe arb-seeded chosen phi1 target)
          st-runtime (arb/candidate-state (:arbiter r1) chosen)
          st-expected (arb/candidate-state expected chosen)]
      (is (not (approx= target credited))
          "bootstrap target adds discounted next-state value")
      (is (= (:mu st-expected) (:mu st-runtime)))
      (is (= (:var st-expected) (:var st-runtime)))))
  (testing "opt-out preserves raw 1-step observe and custom feature hook"
    (let [base (synthetic-opts)
          feature-fn (fn [{:keys [action]}]
                       (if (zero? (long action)) [0 1] [2 3]))
          arb0 (get-in base [:initial :arbiter])
          opts (-> base
                   (assoc-in [:config :arbiter-bootstrap?] false)
                   (assoc-in [:config :arbiter-features-fn] feature-fn))
          r1 (rt/step (rt/make-runtime opts))
          chosen (long (get-in r1 [:decision :action]))
          credited (double (:credit-reward r1))
          expected (arb/observe arb0 chosen (feature-fn {:action chosen}) credited)
          st-runtime (arb/candidate-state (:arbiter r1) chosen)
          st-expected (arb/candidate-state expected chosen)]
      (is (= 1 (:clock (:arbiter r1))))
      (is (= (:mu st-expected) (:mu st-runtime)))
      (is (= (:var st-expected) (:var st-runtime)))))
  (testing "deferred default updates previous transition with next-state value"
    (let [base (synthetic-opts)
          opts (-> base
                   (assoc-in [:config :arbiter-gamma] 0.9)
                   (assoc-in [:config :arbiter-features-fn] (fn [_] [0])))
          r1 (rt/step (rt/make-runtime opts))
          snap1 (rt/snapshot r1)
          r2 (rt/step r1)
          r3 (rt/step r2)
          r2b (rt/step (rt/restore snap1))
          arb2 (:arbiter r2)
          pending2 (:habitual-pending r2)
          phi3 (vec (get-in r3 [:decision :phi]))
          target (arb/td-target arb2 (:reward pending2) 0.9
                                {:next-features-by-id {0 [0] 1 [0]}})
          expected (arb/observe arb2 (:action pending2)
                                [0] target)
          action2 (:action pending2)
          st-runtime (arb/candidate-state (:arbiter r3) action2)
          st-expected (arb/candidate-state expected action2)]
      (is (= 0 (:clock (:arbiter r1)))
          "default defers first update until next state is observed")
      (is (= 1 (:clock (:arbiter r2))))
      (is (= 2 (:clock (:arbiter r3))))
      (is (= [0] (:arbiter-features (:habitual-pending r1))))
      (is (= [0] (:arbiter-features pending2)))
      (is (seq phi3))
      (is (not (approx= target (:reward pending2)))
          "third-step target bootstraps from learned next-state value")
      (is (= (:mu st-expected) (:mu st-runtime)))
      (is (= (:var st-expected) (:var st-runtime)))
      (is (= (:clock (:arbiter r2)) (:clock (:arbiter r2b))))
      (is (= (vec (:rng (:arbiter r2))) (vec (:rng (:arbiter r2b)))))
      (is (= (:active (:arbiter r2)) (:active (:arbiter r2b)))))
    (let [base (synthetic-opts)
          desc-n (long (:n (:descriptor base)))
          arb0 (reduce arb/add-candidate
                       (arb/make-arbiter {:feature-width desc-n
                                          :prior-var 0.04 :sigma2 0.02
                                          :forget 0.99 :explore :thompson
                                          :tau 1.0 :seed 7})
                       [0 1])
          opts (assoc-in base [:initial :arbiter] arb0)
          r1 (rt/step (rt/make-runtime opts))
          snap1 (rt/snapshot r1)
          r2 (rt/step r1)
          r2b (rt/step (rt/restore snap1))]
      (is (not= (vec (:rng arb0)) (vec (:rng (:arbiter r1))))
          "Thompson arbiter RNG advances and is stored")
      (is (= (vec (:rng (:arbiter r2))) (vec (:rng (:arbiter r2b))))
          "snapshot/restore preserves arbiter RNG state"))))
