(ns holon.architecture-eow3-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.decision :as decision]
            [holon.agent.habitual :as habitual]
            [holon.region.belief :as belief]
            [holon.sensorimotor.runtime :as rt]
            [holon.sensorimotor.runtime-test]))

(defn- approx= [a b]
  (< (Math/abs (- (double a) (double b))) 1e-9))

(defn- synthetic-opts []
  ((var-get (resolve 'holon.sensorimotor.runtime-test/synthetic-opts))))

(defn- uniform-model [actions]
  (belief/make-action-model {:actions actions :states 1 :outcomes 2
                             :prior 1.0 :forget 1.0}))

(deftest runtime-default-policy-has-no-skill-voter
  (let [base (synthetic-opts)
        r1 (rt/step (rt/make-runtime base))
        sel (get-in r1 [:decision :selection])
        skills (get-in r1 [:decision :skill-proposal])]
    (is (nil? skills))
    (is (nil? (:skill-proposal r1)))
    (is (not (contains? (:proposal-scores sel) :skill)))
    (is (not (contains? (:weights sel) :skill)))
    (is (= #{:efe :habitual} (set (keys (:proposal-scores sel)))))))

(deftest combine-proposals-uses-continuous-log-linear-precision
  (let [prefs-0 {:scores {0 1.0 1 -1.0} :uncertainty 0.1}
        hab {:scores {0 1.0 1 0.0}}
        arb {:scores {0 0.5 1 0.5}}
        confident (decision/combine-proposals
                   prefs-0 {:habitual hab :arbiter arb
                            :planning-uncertainty 0.1})
        uncertain (decision/combine-proposals
                   prefs-0 {:habitual hab :arbiter arb
                            :planning-uncertainty 0.9})
        floor-0 (decision/combine-proposals
                 {:scores {0 0.0 1 0.0} :uncertainty 1.0}
                 {:log-precision-floor 0.0})
        floor-2 (decision/combine-proposals
                 {:scores {0 0.0 1 0.0} :uncertainty 1.0}
                 {:log-precision-floor 0.2})]
    (is (= :precision-weighted (:planning-mode confident)))
    (is (= :precision-weighted (:planning-mode uncertain)))
    (is (approx= 0.9 (get-in confident [:weights :efe])))
    (is (approx= 0.1 (get-in uncertain [:weights :efe])))
    (is (> (Math/abs (- 0.9 (get-in uncertain [:weights :efe])))
           1.0e-3)
        "planning uncertainty scales EFE precision continuously")
    (is (< (get-in floor-0 [:weights :efe])
           (get-in floor-2 [:weights :efe]))
        "precision floor bounds EFE influence at maximal uncertainty")
    (is (= 0 (:action confident)))
    (is (contains? confident :policy-complexity))
    (let [lo (decision/combine-proposals
              prefs-0 {:habitual hab :log-habitual-weight 0.2
                       :log-arbiter-precision 0.0
                       :planning-uncertainty 0.1})
          hi (decision/combine-proposals
              prefs-0 {:habitual hab :log-habitual-weight 2.0
                       :log-arbiter-precision 0.0
                       :planning-uncertainty 0.1})]
      (is (> (get-in lo [:scores 1]) (get-in hi [:scores 1]))
          "higher habitual weight pulls probability toward habitual action 0"))))

(deftest combine-proposals-sampling-is-opt-in-and-deterministic
  (let [props {:habitual {:scores {0 1.0 1 1.0}}}
        props (assoc props :selection-mode :argmax)
        d1 (decision/combine-proposals nil props)
        d2 (decision/combine-proposals nil props)
        s1 (decision/combine-proposals
            nil (assoc props :selection-mode :sample :rng-state 7))
        s2 (decision/combine-proposals
            nil (assoc props :selection-mode :sample :rng-state 7))
        s3 (decision/combine-proposals
            nil (assoc props :selection-mode :sample :rng-state (:rng-state s1)))
        chain (take 40 (iterate
                        (fn [r]
                          (decision/combine-proposals
                           nil (assoc props :selection-mode :sample
                                      :rng-state (:rng-state r))))
                        s1))]
    (is (= :argmax (:selection-mode d1)) "explicit argmax remains deterministic")
    (is (= (:action d1) (:action d2)))
    (is (= (:action d1) (:chosen d1)))
    (is (nil? (:rng-state d1)) "explicit argmax does not consume RNG state")
    (is (= :sample (:selection-mode s1)))
    (is (= (:action s1) (:action s2)))
    (is (= (:rng-state s1) (:rng-state s2)))
    (is (not= 7 (:rng-state s1)) "sampling advances the supplied rng state")
    (is (not= (:rng-state s1) (:rng-state s3)))
    (is (= #{0 1} (set (map :action chain)))
        "sampling explores both actions over a seeded stream")
    (is (thrown? Exception
                 (decision/combine-proposals
                  nil (assoc props :selection-mode :bogus))))
    (is (= 0 (:action
              (decision/combine-proposals
               nil (assoc props :selection-mode :sample :rng-state 7
                          :combined-temperature 1.0)))))))

(deftest decide-and-runtime-persist-habitual-rng-state
  (let [h0 (habitual/make-habitual {:actions 3 :n-inputs 4 :epsilon 1.0
                                    :seed 9})
        p1 (habitual/propose h0 [0] {:explore? true})
        p2 (habitual/propose (assoc h0 :rng-state (:rng-state p1)) [0]
                             {:explore? true})
        base-opts {:action-model (uniform-model 3)
                   :efe-opts {:state 0 :preferences [0.0 0.0]
                              :horizon 2 :gamma 0.9 :costs [0.0 0.0 0.0]}
                   :phi [0]
                   :combine {:log-habitual-weight 1.0
                             :log-efe-precision 0.0
                             :log-arbiter-precision 0.0}}
        res1 (decision/decide (assoc base-opts :habitual h0))
        res2 (decision/decide (assoc base-opts
                                     :habitual (:habitual-state res1)))]
    (is (= (:action p1) (:action (:habitual res1))))
    (is (= (:action p2) (:action (:habitual res2))))
    (is (= (:rng-state p1) (get-in res1 [:habitual-state :rng-state])))
    (is (= (:rng-state h0) (get-in res1 [:habitual-state :rng-state]))
        "habitual proposals do not consume a separate exploration RNG")
    (is (some? (get-in res1 [:selection :rng-state]))
        "the unified policy sampler advances its own RNG")
    (is (= (:rng-state p2) (get-in res2 [:habitual-state :rng-state])))
    (testing "runtime writes updated rng-state back across steps and snapshots"
      (let [base (synthetic-opts)
            base (assoc-in base [:config :combine :selection-mode] :sample)
            opts (assoc-in base [:initial :habitual]
                           (assoc (get-in base [:initial :habitual])
                                  :epsilon 1.0 :seed 9))
            r0 (rt/make-runtime opts)
            r1 (rt/step r0)
            snap1 (rt/snapshot r1)
            r2 (rt/step r1)
            r2b (rt/step (rt/restore snap1))
            seed0 (long (get-in r0 [:habitual :rng-state]))]
        (is (= (:rng-state (:habitual-proposal (:decision r1)))
               (get-in r1 [:habitual :rng-state])))
        (is (= (:rng-state (:habitual-proposal (:decision r2)))
               (get-in r2 [:habitual :rng-state])))
        (is (not= seed0 (long (get-in r1 [:decision :action-rng-state]))))
        (is (not= (long (get-in r1 [:decision :action-rng-state]))
                  (long (get-in r2 [:decision :action-rng-state])))
            "policy sampling draws advance each step instead of repeating")
        (is (= (select-keys (:selection (:decision r2))
                            [:action :scores :weights :planning-mode :rng-state])
               (select-keys (:selection (:decision r2b))
                            [:action :scores :weights :planning-mode :rng-state]))
            "snapshot/restore preserves the habitual RNG stream")
        (is (= (select-keys (:head (:decision r2))
                            [:visits :option-values :confidence :last-event])
               (select-keys (:head (:decision r2b))
                            [:visits :option-values :confidence :last-event])))
        (is (= (:habitual r2) (:habitual r2b)))))
    (testing "habitual exploration can be opted out"
      (let [base (synthetic-opts)
            opts (-> base
                     (assoc-in [:initial :habitual]
                               (assoc (get-in base [:initial :habitual])
                                      :epsilon 1.0 :seed 9 :rng-state 9))
                     (assoc-in [:config :habitual-explore?] false))
            r1 (rt/step (rt/make-runtime opts))]
        (is (= 9 (long (get-in r1 [:habitual :rng-state])))
            "opt-out preserves the RNG state")))))

(deftest runtime-opt-in-sampled-selection-persists-rng
  (let [base (synthetic-opts)
        opts (-> base
                 (assoc-in [:config :combine :selection-mode] :sample)
                 (assoc-in [:config :scope-observation-fn]
                           (fn [ctx] (double-array [(max 0.0 (double (or (:last-reward ctx) 0.0)))]))))
        r0 (rt/make-runtime opts)
        r1 (rt/step r0)
        snap1 (rt/snapshot r1)
        r2 (rt/step r1)
        r2b (rt/step (rt/restore snap1))
        seed1 (long (get-in r1 [:decision :action-rng-state]))
        seed2 (long (get-in r2 [:decision :action-rng-state]))]
    (is (= :sample (get-in r1 [:decision :selection :selection-mode])))
    (is (= seed1 (long (get-in r1 [:decision :selection :rng-state]))))
    (is (not= 42 seed1))
    (is (not= seed1 seed2)
        "runtime sampling draws advance across ticks")
    (is (= seed2 (long (get-in r2b [:decision :action-rng-state])))
        "snapshot/restore preserves the action sampling RNG stream")))
