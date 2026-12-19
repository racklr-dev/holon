(ns holon.agent.curiosity-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.agenda :as ag]
            [holon.agent.curiosity :as cur]
            [holon.agent.goals :as goals]))

(deftest curiosity-count-decays-and-survival-gating
  (let [c0 (cur/make-curiosity {:decay 1.0 :beta 0.8})
        u0 (cur/count-novelty c0 :untried)
        c1 (reduce (fn [c _] (cur/observe-count c :seen)) c0 (range 20))
        b-seen (cur/count-novelty c1 :seen)
        c2 (cur/observe-count c0 :seen)]
    (is (= 1.0 u0) "untried gets max bonus")
    (is (< b-seen 1.0) "bonus decays with visits")
    (is (<= (cur/count-novelty (reduce (fn [c _] (cur/observe-count c :seen)) c2 (range 50))
                               :seen)
            b-seen))
    (is (= 0.0 (cur/intrinsic-bonus c0 :untried {:drive 0.9}))
        "critical drive gates exploration bonus")
    (is (> (cur/intrinsic-bonus c0 :untried {:drive 0.1}) 0.0))
    (testing "noisy-TV constant surprise does not create learning progress"
      (let [c (reduce (fn [c _] (cur/observe-prediction-error c :tv 5.0))
                      (cur/make-curiosity {}) (range 30))]
        (is (= 0.0 (cur/learning-progress-bonus c :tv))
            "constant noisy error yields no progress bonus")))
    (testing "homeostatic drive features and survival/agenda cooperation"
      (let [need {:id :health :setpoint 1.0 :range [0.5 1.0] :weight 1.0
                  :exponent 1.0 :floor 0.1}
            ammo {:id :ammo :setpoint 1.0 :range [0.3 1.0] :weight 1.0
                  :exponent 1.0 :floor 0.0}
            healthy (goals/drive-features [need ammo] {:health 0.8 :ammo 0.8}
                                          {:health 0.9 :ammo 0.8})
            critical (goals/drive-features [need ammo] {:health 0.1 :ammo 0.8}
                                           {:health 0.5 :ammo 0.8})
            agenda (ag/update-agenda (ag/make-agenda {:hysteresis 0.0})
                                     {:health {:drive (:total-drive critical)}
                                      :curiosity {:curiosity (:total-drive healthy)}})]
        (is (> (get-in critical [:needs :health :deficit]) 0.0))
        (is (> (get-in critical [:needs :health :floor-proximity]) 0.0))
        (is (= 0.0 (get-in healthy [:needs :health :floor-proximity])))
        (is (= :health (:active agenda))
            "critical health outranks curiosity in the shared agenda"))))
    (let [x (cur/make-curiosity {:decay 1.0 :beta 0.8})]
      (is (= x (edn/read-string (pr-str x)))
          "curiosity state is EDN-safe snapshot material")))
