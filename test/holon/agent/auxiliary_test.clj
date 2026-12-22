(ns holon.agent.auxiliary-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.auxiliary :as aux]
            [holon.agent.skill :as skill]
            [holon.scope.runtime :as scope]))

(deftest scope-regime-alarms-are-exposed
  (let [runtime {:nodes [{:id "scope/f0"
                          :regime-flag (long-array [1])
                          :regime-strength (double-array [0.75])}
                         {:id "scope/f1"
                          :regime-flag (long-array [0])
                          :regime-strength (double-array [0.0])}]}]
    (is (= [{:id "scope/f0" :strength 0.75}]
           (scope/regime-alarms runtime)))))

(deftest optional-proposals-are-normalized-before-fusion
  (let [state (aux/initial-state
               {:arbiter {:feature-width 4 :prior-var 0.04 :sigma2 0.01
                          :explore :greedy :tau 1.0}
                :skill {:width 4 :actions 2 :mode :lags :horizon 1}})
        state (-> state
                  (update-in [:skill :default] skill/observe! [0] 0 1.0)
                  (update-in [:skill :default] skill/observe! [0] 1 0.0))
        {:keys [options]} (aux/decision-proposals state {:phi [0 1] :actions 2})]
    (is (true? (get-in options [:arbiter-proposal :normalized?])))
    (is (= 0.04 (get-in options [:arbiter-proposal :prior-var])))
    (is (map? (:skill-proposal options)))
    (is (= 1.0 (get-in options [:skill-proposal :scores 0]))
        "skill scores are not multiplied by their spread again")))

(deftest signed-credit-composition-is-bounded-and-updates-curiosity
  (let [state (aux/initial-state
               {:credit {:w-env 0.5 :w-drive 0.0 :w-curiosity 0.0}
                :curiosity {}})
        [state' reward] (aux/compose-credit
                         state {:observation-key :state/a
                                :env-reward -1.0 :drive-reduction 0.0
                                :drive 0.0 :uncertainty 0.0})]
    (is (neg? reward))
    (is (< (Math/abs (double reward)) 1.0))
    (is (= 1 (get-in state' [:curiosity :visits :state/a]))))

  (testing "critical drive suppresses curiosity reward"
    (let [state (aux/initial-state
                 {:credit {:w-env 0.0 :w-drive 0.0 :w-curiosity 1.0}
                  :curiosity {:critical-drive 0.75}})
          [_ reward] (aux/compose-credit
                      state {:observation-key :state/a
                             :env-reward 0.0 :drive-reduction 0.0
                             :drive 1.0 :uncertainty 0.0})]
      (is (zero? reward)))))
