(ns holon.agent.consolidation-test
  (:require [clojure.set :as set]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.consolidation :as consolidation]))

(defn- realized [i]
  {:provenance :realized :tick i :active-columns [(mod i 8)]
   :action 0 :outcome 1 :expected-utility 0.5 :realized-utility 1.0
   :phi [(mod i 8)] :target-probs {0 0.75 1 0.25}
   :macro-apical-bits [0] :surprise 0.1 :log-score-lift 0.2
   :drive-reduction 0.3 :failure? false :shock? false})

(deftest only-realized-trajectories-enter-bounded-queues
  (let [state0 (consolidation/make-state)
        rejected (consolidation/enqueue-realized!
                  state0 (assoc (realized 0) :provenance :recalled))
        state (reduce consolidation/enqueue-realized!
                      rejected (map realized (range 80)))]
    (is (= 1 (get-in rejected [:counters :rejected-recalled])))
    (is (= 64 (count (:pending state))))
    (is (= 16 (count (:baseline state))))
    (is (= 16 (:tick (first (:pending state)))))
    (is (= 79 (:tick (last (:pending state)))))
    (is (= 80 (get-in state [:counters :realized-enqueued])))
    (let [entry (last (:pending state))]
      (is (set/subset? #{:active-columns :action :outcome :expected-utility
                         :realized-utility :phi :target-probs :macro-apical-bits
                         :surprise :log-score-lift :drive-reduction :failure? :shock?
                         :consolidated-count :priors-consolidated?}
                       (set (keys entry)))))))

(deftest quiet-boundaries-honor-cadence-and-consolidation-cap
  (let [state (consolidation/enqueue-realized!
               (consolidation/make-state {:enabled? true}) (realized 0))]
    (is (= :terminal (consolidation/quiet-boundary? state {:terminal? true :tick 1})))
    (is (= :macro-option
           (consolidation/quiet-boundary?
            state {:kind :option-terminated :tick 1})))
    (is (nil? (consolidation/quiet-boundary? state {:tick 499})))
    (is (= :idle (consolidation/quiet-boundary? state {:tick 500})))
    (let [done (consolidation/mark-consolidated! state 500)
          capped (reduce (fn [s _] (consolidation/mark-consolidated! s 501)) done (range 2))]
      (is (empty? (:pending done)))
      (is (= 1 (get-in done [:counters :consolidations])))
      (is (false? (:priors-consolidated? done)))
      (is (nil? (consolidation/quiet-boundary? capped {:terminal? true :tick 502})))
      (is (= 3 (get-in capped [:counters :consolidations])))))
  (testing "opt-in leaves quiet scheduling disabled"
    (let [state (consolidation/enqueue-realized!
                 (consolidation/make-state) (realized 0))]
      (is (nil? (consolidation/quiet-boundary? state {:terminal? true :tick 1}))))))


(deftest replay-interleaves-salient-and-baseline-deterministically
  (let [trajectory (fn [id salience]
                     {:trajectory-id id :provenance :realized
                      :surprise salience :log-score-lift salience
                      :drive-reduction salience
                      :steps [{:active-columns [0] :action [0]
                               :macro-apical-bits [0]}]})
        state (reduce consolidation/enqueue-realized!
                      (consolidation/make-state {:enabled? true})
                      (list (trajectory :salient-a 3.0) (trajectory :baseline-a 0.1)
                            (trajectory :salient-b 2.0) (trajectory :baseline-b 0.2)
                            (trajectory :salient-c 1.0)))
        selected (consolidation/select-replay-trajectories state)
        again (consolidation/select-replay-trajectories state)]
    (is (= [:salient-a :baseline-a :salient-b :baseline-b :salient-c]
           (mapv :trajectory-id selected)))
    (is (= (mapv :trajectory-id selected) (mapv :trajectory-id again)))
    (let [calls (atom [])
          result (consolidation/replay-consolidation
                  :tm state
                  (fn [tm trajectory opts]
                    (swap! calls conj [tm (:trajectory-id trajectory)
                                       (:perm-scale opts)])
                    tm))]
      (is (= 5 (count @calls)))
      (is (every? #(= 0.35 (nth % 2)) @calls))
      (is (= :tm (:tm result)))
      (is (empty? (get-in result [:state :pending])))
      (is (= 1 (get-in result [:state :counters :consolidations])))
      (is (= 5 (count (get-in result [:state :baseline])))))))


(deftest replay-keeps-anonymous-realized-trajectories-distinct
  (let [state (reduce consolidation/enqueue-realized!
                      (consolidation/make-state {:enabled? true})
                      [(realized 0) (realized 1)])
        selected (consolidation/select-replay-trajectories state)]
    (is (= 2 (count selected)))
    (is (= 2 (count (distinct (map :trajectory-id selected)))))))
