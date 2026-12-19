(ns holon.agent.habitual-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.arbiter :as arb]
            [holon.agent.habitual :as habitual]
            [holon.sdr :as sdr]
            [holon.sensorimotor :as sm]))

(deftest habitual-actor-critic-proposes-learns-and-checkpoints
  (let [h0 (habitual/make-habitual {:actions 2 :n-inputs 16
                                    :alpha 0.2 :eta 0.2 :gamma 0.9})
        p0 (habitual/propose h0 (long-array [1 3]))
        h1 (reduce (fn [h _] (habitual/learn h [1 3] 0 1.0 [] true))
                   h0 (range 5))
        p1 (habitual/propose h1 [1 3])
        h2 (reduce (fn [h _] (habitual/learn h [1 3] 1 0.2 [] true))
                   h0 (range 2))
        p2 (habitual/propose h2 [1 3])]
    (is (= 0 (:action p0)) "ties propose the lowest action")
    (is (= {0 0.0 1 0.0} (:scores p0)))
    (is (< (Math/abs (- 1.0 (reduce + (vals (:probs p0))))) 1e-9))
    (is (= 0 (:action p1)))
    (is (> (get-in p1 [:scores 0]) (get-in p1 [:scores 1])))
    (is (= 1 (:action p2)))
    (is (= 5 (:step h1)))
    (is (= 2 (long (:step h2))))
    (is (= h1 (edn/read-string (pr-str h1)))
        "habitual state is EDN-safe with no hidden arrays")
    (is (= (habitual/propose h1 [1 3]) p1)
        "proposal is deterministic and read-only")))

(deftest habitual-learn-bootstraps-and-validates
  (let [h0 (habitual/make-habitual {:actions 2 :n-inputs 8 :gamma 0.5
                                    :alpha 0.5 :eta 0.5})
        p1 (habitual/learn h0 [0 1] 0 1.0 [2] false)
        p2 (habitual/learn p1 [2] 0 1.0 [] true)]
    (is (number? (:last-v-delta p1)))
    (is (number? (:last-q-delta p1)))
    (is (not= (:weights p1) (:weights p2))
        "terminal update with zero bootstrap still updates only observed action features")
    (is (= 0 (long (:step h0))))
    (is (thrown? Exception (habitual/make-habitual {:actions 0 :n-inputs 4})))
    (is (thrown? Exception (habitual/make-habitual {:actions 2 :n-inputs 0})))
    (is (thrown? Exception (habitual/make-habitual {:actions 2 :n-inputs 4 :gamma 2.0})))
    (is (thrown? Exception (habitual/learn h0 [9] 0 1.0 [] true)))
    (is (thrown? Exception (habitual/learn h0 [0] 2 1.0 [] true)))
    (is (thrown? Exception (habitual/learn h0 [0] 0 Double/NaN [] true)))))

(deftest joint-sdr-composes-block-descriptors
  (let [desc (sm/feature-space-descriptor
              [{:id :htm :width 4 :modality :htm}
               {:id :region :width 4 :modality :region}
               {:id :drive :width 2 :kind :scalar :modality :drive}])
        s (habitual/joint-sdr desc {:htm [3 1] :region [0 2] :drive [1]})]
    (is (= [1 3 4 6 9] (vec s)))
    (is (= (vec (sdr/sdr [1 3 4 6 9])) (vec s)))
    (is (thrown? Exception (habitual/joint-sdr desc {:htm [4]})))
    (is (thrown? Exception (habitual/joint-sdr desc {:nope [0]})))
    (is (thrown? Exception (habitual/joint-sdr desc {:drive [2]})))))

(deftest habitual-arbiter-proposal
  (let [a0 (reduce arb/add-candidate
                   (arb/make-arbiter {:feature-width 6 :prior-var 0.04
                                      :sigma2 0.02 :forget 1.0
                                      :explore :greedy :tau 1.0})
                   [0 1])
        [a1 p1] (habitual/arbiter-proposal a0 {0 [0 1] 1 [2 3]})
        a2 (arb/observe a1 1 [2 3] 1.0)
        [_ p2] (habitual/arbiter-proposal a2 {0 [0 1] 1 [2 3]})]
    (is (= 0 (:action p1)))
    (is (= 1 (:action p2)))
    (is (number? (get-in p1 [:means 0])))
    (is (thrown? Exception
                 (habitual/arbiter-proposal
                  (arb/add-candidate (arb/make-arbiter {:feature-width 4}) :a)
                  {:a [0]})))))
