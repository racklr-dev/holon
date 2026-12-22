(ns holon.agent.auxiliary-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.auxiliary :as aux]))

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
