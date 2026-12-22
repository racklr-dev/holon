(ns holon.agent.efe-reactive-test
  (:require [clojure.test :refer [deftest is]]
            [holon.agent.efe-reactive :as reactive]))

(defn- approx= [a b]
  (< (Math/abs (- (double a) (double b))) 1e-9))

(deftest flat-observation-branches-use-exact-bayes-updates
  (let [prep {:actions 1 :states 2 :outcomes 2
              :outcome-likelihoods [[[0.9 0.1] [0.2 0.8]]]}
        result (reactive/observation-branches prep 0 [0.5 0.5] {})
        [first-branch second-branch] (:branches result)]
    (is (= 1.0 (:mass result)))
    (is (= 2 (count (:branches result))))
    (is (= 0 (:observation first-branch)))
    (is (approx= 0.55 (:probability first-branch)))
    (is (approx= (/ 9.0 11.0) (nth (:state-belief first-branch) 0)))
    (is (approx= (/ 2.0 11.0) (nth (:state-belief first-branch) 1)))
    (is (= 1 (:observation second-branch)))
    (is (approx= 0.45 (:probability second-branch)))
    (is (approx= (/ 1.0 9.0) (nth (:state-belief second-branch) 0)))
    (is (approx= (/ 8.0 9.0) (nth (:state-belief second-branch) 1)))))

(deftest factored-observation-branches-enumerate-joint-outcomes
  (let [prep {:actions 1 :states 2 :mode :factored
              :modalities [{:id :x :K 2} {:id :y :K 2}]
              :modality-outcome-likelihoods
              {:x [[[0.9 0.1] [0.2 0.8]]]
               :y [[[0.7 0.3] [0.4 0.6]]]}}
        result (reactive/observation-branches prep 0 [0.5 0.5] {})
        branch (first (filter #(= {:x 0 :y 1} (:observation %))
                              (:branches result)))]
    (is (= 4 (count (:branches result))))
    (is (approx= 1.0 (reduce + 0.0 (map :probability (:branches result)))))
    (is (some? branch))
    (is (approx= 0.195 (:probability branch)))
    (is (approx= (/ 9.0 13.0) (nth (:state-belief branch) 0)))
    (is (approx= (/ 4.0 13.0) (nth (:state-belief branch) 1)))))

(deftest observation-branches-handle-deterministic-and-zero-mass-rows
  (let [prep {:actions 1 :states 2 :outcomes 2
              :outcome-likelihoods [[[1.0 0.0] [1.0 0.0]]]}
        result (reactive/observation-branches prep 0 [0.5 0.5] {})]
    (is (= 1 (count (:branches result))))
    (is (= 0 (get-in result [:branches 0 :observation])))
    (is (approx= 1.0 (get-in result [:branches 0 :probability])))
    (is (= [0.5 0.5] (get-in result [:branches 0 :state-belief]))))
  (let [prep {:actions 1 :states 2 :outcomes 2
              :outcome-likelihoods [[[1.0 0.0] [0.0 1.0]]]}
        result (reactive/observation-branches prep 0 [0.5 0.5] {})]
    (is (= 2 (count (:branches result))))
    (is (every? #(approx= 0.5 (:probability %)) (:branches result)))
    (is (= #{[1.0 0.0] [0.0 1.0]}
           (set (map :state-belief (:branches result)))))))

(deftest observation-branches-prune-deterministically-and-renormalize
  (let [prep {:actions 1 :states 1 :outcomes 3
              :outcome-likelihoods [[[0.5 0.3 0.2]]]}
        result (reactive/observation-branches
                prep 0 [1.0] {:observation-beam-width 2})]
    (is (approx= 0.8 (:mass result)))
    (is (= [0 1] (mapv :observation (:branches result))))
    (is (approx= 0.625 (get-in result [:branches 0 :probability])))
    (is (approx= 0.375 (get-in result [:branches 1 :probability])))
    (is (approx= 1.0 (reduce + 0.0 (map :probability (:branches result))))))
  (is (thrown? Exception
               (reactive/observation-branches
                {:actions 1 :states 1 :outcomes 2
                 :outcome-likelihoods [[[0.5 0.5]]]}
                0 [1.0] {:observation-beam-width 0}))))
