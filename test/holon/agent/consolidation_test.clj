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
