(ns holon.agent.efe-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.region.belief :as b]
            [holon.agent.efe :as efe]
            [holon.sensorimotor :as sm]))

(defn- approx= [a b] (< (Math/abs (- (double a) (double b))) 1e-7))

(defn- model-from [outcome-rows transition-rows]
  (let [A (count outcome-rows)
        S (count (first outcome-rows))
        O (count (first (first outcome-rows)))
        m (b/make-action-model {:actions A :states S :outcomes O
                                :prior 0.0001 :forget 1.0})
        tc (vec (for [a (range A) s (range S) s' (range S)]
                  (* 1000.0 (double (get-in transition-rows [a s s'] 0.0)))))
        oc (vec (for [a (range A) s (range S) o (range O)]
                  (* 1000.0 (double (get-in outcome-rows [a s o] 0.0)))))]
    (-> m
        (assoc :transition-counts tc)
        (assoc :outcome-counts oc)
        (assoc :observations (* 1000 A S)))))

(defn- informative-model []
  (model-from
   [[[0.5 0.5] [0.5 0.5]]
    [[0.9 0.1] [0.1 0.9]]]
   [[[1.0 0.0] [0.0 1.0]]
    [[1.0 0.0] [0.0 1.0]]]))

(deftest efe-decomposition-and-informative-preference
  (let [m (informative-model)
        opts {:state-belief [0.5 0.5] :preferences [0.0 0.0]
              :horizon 2 :gamma 0.95 :costs [0.0 0.0]}
        sel (efe/select-action m opts)
        s0 (get-in sel [:candidate-scores 0])
        s1 (get-in sel [:candidate-scores 1])
        d1 (efe/step-efe m 1 [0.5 0.5] [0.0 0.0] opts)
        t1 (:terms d1)]
    (is (= :recursive-efe-rollout (:method sel)))
    (is (= 2 (:horizon sel)))
    (is (< (double (:efe s1)) (double (:efe s0)))
        "informative action has lower EFE (higher score) under equal marginal outcomes")
    (is (= 1 (:chosen sel)))
    (is (> (double (:info-gain t1)) 0.0))
    (is (approx= 0.0 (get-in s0 [:terms :risk])))
    (is (approx= (- (double (:pragmatic-cost t1)) (double (:info-gain t1)))
                 (double (:efe t1))))
    (is (approx= (+ (double (:risk t1)) (double (:ambiguity t1)))
                 (double (:efe t1))))
    (is (approx= (+ (double (:kl t1)) (double (:entropy t1)))
                 (double (:pragmatic-cost t1))))
    (is (= 2 (count (:step-terms s1))))
    (is (= 2 (:rollout-depth s1)))
    (is (= 2 (count (:trace s1))))
    (is (= 2 (count (:action-probs sel))))
    (is (<= 0.0 (double (:uncertainty sel)) 1.0))
    (testing "action-space encoding returns one shared action-space action"
      (let [as (sm/action-space [{:id :act :actions 2}])
            sel2 (efe/select-action m (assoc opts :action-space as))]
        (is (= [1] (:action-vector sel2)))
        (is (= [1] (sm/decode-action-sdr as (:action-sdr sel2))))
        (is (= (vec (:action-sdr sel2)) (vec (sm/encode-action-sdr as [1]))))))))

(deftest efe-preferences-costs-and-horizon-rollout
  (let [m (model-from
           [[[0.9 0.1] [0.9 0.1]]
            [[0.1 0.9] [0.1 0.9]]]
           [[[1.0 0.0] [1.0 0.0]]
            [[1.0 0.0] [1.0 0.0]]])
        opts {:state 0 :horizon 2}]
    (is (= 1 (:chosen (efe/select-action m (assoc opts :preferences [0.0 2.0]))))
        "positive preference for outcome 1 selects the outcome-1 action")
    (is (= 0 (:chosen (efe/select-action m (assoc opts :preferences [2.0 0.0]))))
        "preference reversal changes the selected action")
    (is (= 0 (:chosen (efe/select-action m (assoc opts :preferences [0.0 2.0]
                                                 :costs {1 10.0}))))
        "action cost can override preference")
    (testing "recursive horizon reaches a preferred outcome on step 2"
      (let [m2 (model-from
                [[[0.9 0.1] [0.9 0.1]]
                 [[0.1 0.9] [0.1 0.9]]]
                [[[0.3 0.7] [0.3 0.7]]
                 [[0.3 0.7] [0.3 0.7]]])
            ;; states/outcomes: state0 any action yields outcome0; state1
            ;; action1 yields outcome1; action0 stays in state0, action1 moves
            ;; from state0 to state1.
            m3 (-> m2
                   (assoc :outcome-counts
                          (vec (for [a (range 2) s (range 2) o (range 2)]
                                 (* 1000.0 (if (and (= s 1) (= a 1) (= o 1))
                                             1.0
                                             (if (= o 0) 1.0 0.0))))))
                   (assoc :transition-counts
                          (vec (for [a (range 2) s (range 2) s' (range 2)]
                                 (* 1000.0
                                    (cond
                                      (= s 0) (if (= a 1) (if (= s' 1) 1.0 0.0)
                                                  (if (= s' 0) 1.0 0.0))
                                      (= s 1) (if (= s' 1) 1.0 0.0)
                                      :else 0.0))))))
            prefs [0.0 2.0]
            sel2 (efe/select-action m3 {:state 0 :preferences prefs
                                        :horizon 2 :planning-temperature 1.0})
            c2 (get-in sel2 [:candidate-scores 1])]
        (is (= 1 (:chosen sel2))
            "two-step rollout takes the state-changing action to reach preferred outcome")
        (is (= [1 1] (:continuation c2)))
        (is (= 2 (count (:trace c2))))))
    (is (thrown? Exception (efe/select-action m (assoc opts :horizon 1))))
    (is (thrown? Exception (efe/select-action m (assoc opts :horizon 6))))
    (is (thrown? Exception (efe/select-action m (assoc opts :preferences [1.0]))))
    (is (thrown? Exception (efe/select-action m (assoc opts :state 2))))
    (is (thrown? Exception (efe/select-action
                            m (assoc opts :action-space
                                     (sm/action-space [{:id :a :actions 3}])))))))

(deftest efe-tie-determinism-and-validate
  (let [m (model-from
           [[[0.5 0.5] [0.5 0.5]]
            [[0.5 0.5] [0.5 0.5]]]
           [[[0.5 0.5] [0.5 0.5]]
            [[0.5 0.5] [0.5 0.5]]])
        sel (efe/select-action m {:state 0 :preferences [0 0] :horizon 2})]
    (is (= 0 (:chosen sel)) "equal scores choose the lowest action")
    (is (approx= 0.0 (double (:margin sel))))
    (is (= 2 (count (efe/counterfactual-scores m {:state 0 :preferences [0 0]
                                                  :horizon 2}))))
    (is (thrown? Exception (efe/select-action m {:state 0})))
    (is (thrown? Exception (efe/select-action m {:state 0 :preferences [0 0]
                                                 :gamma 1.5})))))


(deftest efe-fallback-labels-insufficient-evidence
  (let [m (b/make-action-model {:actions 2 :states 2 :outcomes 2
                                :prior 1.0 :forget 1.0})
        d (efe/step-efe m 0 [0.5 0.5] [0.0 2.0] {})
        sel (efe/select-action m {:state 0 :preferences [0.0 2.0]
                                  :horizon 2})]
    (is (false? (boolean (:fallback? m))))
    (is (true? (:fallback? d)))
    (is (= :posterior-payoff (:method d)))
    (is (= :posterior-payoff (get-in d [:terms :method])))
    (is (true? (get-in d [:terms :fallback?])))
    (is (= 0 (long (:observations m))))
    (is (true? (:fallback? sel)))
    (is (= [:posterior-payoff] (:step-methods sel)))
    (is (number? (get-in sel [:scores 0])))
    (is (not (Double/isNaN (double (get-in sel [:scores 0])))))
    (testing "explicit fallback override even with observations"
      (let [m2 (reduce (fn [m _] (b/action-model-update m 0 0 1 1)) m (range 3))
            d2 (efe/step-efe m2 0 [0.5 0.5] [0.0 2.0] {:fallback? true})]
        (is (= :posterior-payoff (:method d2)))))))


(deftest efe-dirichlet-parameter-novelty-and-beam-bounds
  (let [m0 (b/make-action-model {:actions 2 :states 1 :outcomes 2
                                 :prior 1.0 :forget 1.0})
        balanced (reduce (fn [m _]
                           (-> m
                               (b/action-model-update 0 0 0 0)
                               (b/action-model-update 0 0 0 1)))
                         m0 (range 10))
        d0 (efe/step-efe balanced 0 [1.0] [0.0 0.0] {})
        d1 (efe/step-efe balanced 1 [1.0] [0.0 0.0] {})
        sel (efe/select-action balanced {:state 0 :preferences [0.0 0.0]
                                         :horizon 2})
        after (reduce (fn [m _]
                        (-> m
                            (b/action-model-update 1 0 0 0)
                            (b/action-model-update 1 0 0 1)))
                      balanced (range 10))
        d2 (efe/step-efe after 1 [1.0] [0.0 0.0] {})]
    (is (> (double (get-in d1 [:terms :parameter-novelty]))
           (double (get-in d0 [:terms :parameter-novelty])))
        "untried action has higher Dirichlet parameter novelty")
    (is (approx= (get-in d0 [:terms :efe]) (get-in d1 [:terms :efe]))
        "latent-state EFE terms are equal under uniform outcome rows")
    (is (= 1 (:chosen sel))
        "parameter novelty prefers the untried action under equal preferences")
    (is (< (double (get-in d2 [:terms :parameter-novelty]))
           (double (get-in d1 [:terms :parameter-novelty])))
        "parameter novelty decays with evidence")
    (testing "precomputed matrices and bounded beam width"
      (let [m6 (b/make-action-model {:actions 6 :states 2 :outcomes 2
                                     :prior 1.0 :forget 1.0})
            prep (efe/prepare-model m6)
            res (efe/rollout m6 {:state 0 :preferences [0.0 0.0]
                                 :horizon 5 :beam-width 4})
            res1 (efe/rollout m6 {:state 0 :preferences [0.0 0.0]
                                  :horizon 5 :beam-width 1})]
        (is (= 6 (count (:transition-matrices prep))))
        (is (= 6 (count (:outcome-likelihoods prep))))
        (is (= 4 (:beam-width res)))
        (is (< (long (:evaluated-steps res)) 1000)
            "beam width bounds rollout evaluations instead of A^H")
        (is (< (long (:evaluated-steps res1))
               (long (:evaluated-steps res)))
            "narrower beam evaluates fewer nodes")
        (is (some? (:chosen res)))
        (is (thrown? Exception (efe/rollout m6 {:state 0 :preferences [0 0]
                                                :horizon 2 :beam-width 0})))))))


(deftest efe-intrinsic-weight-is-independent-of-cost-weight
  (let [m (informative-model)
        base {:state 1 :preferences [0.0 0.0] :horizon 2 :gamma 0.95
              :costs [0.0 0.0] :cost-weight 0.0}
        d-none (efe/step-efe m 0 [1.0 0.0] [0.0 0.0] base)
        d-bonus (efe/step-efe m 0 [1.0 0.0] [0.0 0.0]
                              (assoc base :intrinsic-bonus {0 0.5}))
        d-zero (efe/step-efe m 0 [1.0 0.0] [0.0 0.0]
                             (assoc base :intrinsic-bonus {0 0.5}
                                    :intrinsic-weight 0.0))
        d-half (efe/step-efe m 0 [1.0 0.0] [0.0 0.0]
                             (assoc base :intrinsic-bonus {0 0.5}
                                    :intrinsic-weight 0.5))
        base-efe (double (get-in d-none [:terms :total-efe]))]
    (is (approx= (- base-efe 0.5) (get-in d-bonus [:terms :total-efe]))
        "intrinsic bonus is weighted by intrinsic-weight even when cost-weight is zero")
    (is (approx= base-efe (get-in d-zero [:terms :total-efe])))
    (is (approx= (- base-efe 0.25) (get-in d-half [:terms :total-efe])))
    (is (thrown? Exception
                 (efe/step-efe m 0 [1.0 0.0] [0.0 0.0]
                               (assoc base :intrinsic-bonus 0.5
                                      :intrinsic-weight -1.0))))))


(deftest efe-continuation-strips-root-intrinsic-bonus
  (let [m (informative-model)
        base {:state-belief [0.5 0.5] :preferences [0.0 0.0]
              :horizon 2 :gamma 0.95 :costs [0.0 0.0]}
        no-bonus (efe/rollout m base)
        with-bonus (efe/rollout m (assoc base :intrinsic-bonus {0 10.0}))
        c0-no (get-in no-bonus [:candidate-scores 0])
        c0-bonus (get-in with-bonus [:candidate-scores 0])
        c1-no (get-in no-bonus [:candidate-scores 1])
        c1-bonus (get-in with-bonus [:candidate-scores 1])]
    (is (= 1 (:chosen no-bonus)))
    (is (= 0 (:chosen with-bonus))
        "large root bonus selects the bonus action at depth zero")
    (is (approx= 10.0 (get-in c0-bonus [:trace 0 :terms :intrinsic-bonus])))
    (is (every? #(approx= 0.0 (get-in % [:terms :intrinsic-bonus]))
                (rest (:trace c0-bonus)))
        "continuation steps do not receive the root intrinsic bonus")
    (is (every? #(approx= 0.0 (get-in % [:terms :intrinsic-bonus]))
                (rest (:trace c1-bonus))))
    (is (approx= (- (double (:efe c0-no)) 10.0) (double (:efe c0-bonus)))
        "root bonus affects only depth-zero total")
    (is (= (:continuation c0-no) (:continuation c0-bonus))
        "continuation choices for root action 0 are unchanged by root bonus")
    (is (= (:continuation c1-no) (:continuation c1-bonus))
        "continuation choices for root action 1 are unchanged by root bonus")
    (is (= (mapv #(get-in % [:terms :total-efe]) (rest (:trace c0-no)))
           (mapv #(get-in % [:terms :total-efe]) (rest (:trace c0-bonus)))))
    (is (some #(pos? (double (get-in % [:terms :info-gain])))
              (rest (:trace c0-no)))
        "state-dependent info-gain still contributes at continuation depth")
    (is (thrown? Exception
                 (efe/rollout m (assoc base :intrinsic-bonus -1.0))))))
