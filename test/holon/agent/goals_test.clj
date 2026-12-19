(ns holon.agent.goals-test
  (:require [clojure.test :refer [deftest is]]
            [holon.agent.credit :as credit]
            [holon.agent.env :as env]
            [holon.agent.goals :as g]
            [holon.agent.loop :as loop]))

(defn- approx? [a b]
  (< (Math/abs (- (double a) (double b))) 1e-9))

(def health
  {:id :health :kind :physiological :channel :health
   :setpoint 100 :range [70 100] :weight 1.5 :exponent 2
   :floor 10 :decay 0.0 :gain 1.0 :loss 1.0})
(def ammo
  {:id :ammo :kind :supply :channel :ammo
   :setpoint 100 :range [50 100] :weight 1.0 :exponent 1
   :satiation? true :decay 5.0 :gain 1.0 :loss 1.0})

(deftest drive-range-monotone-and-form
  (is (= 0.0 (g/drive health 100.0)))
  (is (= 0.0 (g/drive health 70.0)))
  (is (= 0.0 (g/drive health 85.0)))
  (is (< (g/drive health 69.0) (g/drive health 60.0)))
  (is (< (g/drive health 60.0) (g/drive health 40.0)))
  (is (= 0.0 (g/drive health 70.0)))
  (is (= (* 1.5 (Math/pow 1.0 2.0)) (g/drive health 69.0)))
  (is (= (* 1.5 (Math/pow 10.0 2.0)) (g/drive health 60.0)))
  (is (= (* 1.5 (Math/abs (- 70.0 60.0))) (g/drive (assoc health :exponent 1) 60.0)))
  (let [d (g/drives [health ammo] {:health 60.0 :ammo 75.0})
        m 2.0
        expected (Math/pow (+ (get d :health) (get d :ammo)) (/ 1.0 m))]
    (is (= 0.0 (get d :ammo)))
    (is (= expected (g/total-drive d m)))
    (is (= expected (g/total-drive-at [health ammo] {:health 60.0 :ammo 75.0} m)))))

(deftest satiation-floor-reward-preference
  (is (= 0.0 (g/drive ammo 100.0)))
  (is (= 0.0 (g/drive ammo 120.0)))
  (is (pos? (g/drive ammo 49.0)))
  (is (= 45.0 (g/tick ammo 50.0)))
  (is (= 0.0 (g/tick ammo 3.0)))
  (is (= 100.0 (g/apply-change ammo 60.0 40.0)))
  (is (= 50.0 (g/apply-change ammo 60.0 -10.0)))
  (let [before {:health 60.0 :ammo 20.0}
        after {:health 70.0 :ammo 20.0}
        r (g/goal-reward [health ammo] before after 2.0)]
    (is (pos? r))
    (is (= r (- (g/total-drive-at [health ammo] before 2.0)
                (g/total-drive-at [health ammo] after 2.0))))
    (is (neg? (g/goal-reward [health ammo] after before 2.0))))
  (is (< 1000.0 (g/drive health 10.0)))
  (is (> (g/drive health 10.0) (g/drive health 59.0)))
  (let [prefs (g/log-preference [health ammo] {:health 60.0 :ammo 75.0})]
    (is (= (- (g/drive health 60.0)) (get prefs :health)))
    (is (= 0.0 (get prefs :ammo)))))

(deftest drive-range-boundary-continuity
  (let [n {:id :n :setpoint 80.0 :range [60.0 100.0] :weight 1.0 :exponent 2.0}]
    (is (= 0.0 (g/drive n 60.0)))
    (is (= 0.0 (g/drive n 80.0)))
    (is (= 0.0 (g/drive n 100.0)))
    (is (< (Math/abs (- (g/drive n (- 60.0 1e-6)) (Math/pow 1e-6 2.0))) 1e-18))
    (is (< (Math/abs (- (g/drive n (+ 100.0 1e-6)) (Math/pow 1e-6 2.0))) 1e-18))
    (is (= 1.0 (g/drive n 59.0)))
    (is (= 1.0 (g/drive n 101.0)))
    (is (= 4.0 (g/drive n 58.0)))
    (is (= 4.0 (g/drive n 102.0))))
  (is (= 0.0 (g/drive ammo 120.0)))
  (is (= 1.0 (g/drive ammo 49.0))))

(deftest boundary-goal-reward-keeps-credit-scale-stable
  (let [cr0 (credit/make-credit {:scale-rate 0.05 :scale-floor 1.0
                                 :w-drive 1.0 :w-env 0.0 :w-feedback 0.0})
        steps 200
        res (reduce (fn [{:keys [cr rewards]} i]
                      (let [before {:health (if (even? i) 70.0 69.0)}
                            after {:health (if (even? i) 69.0 70.0)}
                            gr (g/goal-reward [health] before after)
                            [cr' reward] (credit/compose cr {:drive-reduction gr})]
                        {:cr cr' :rewards (conj rewards (double reward))}))
                    {:cr cr0 :rewards []} (range steps))]
    (is (every? #(< (Math/abs (double %)) 4.0) (:rewards res)))
    (is (< (double (:scale (:cr res))) 5.0))
    (is (some #(pos? (Math/abs (double %))) (:rewards res)))))

(deftest floor-penalty-is-bounded-and-smooth
  (let [base-drive (fn [h] (g/drive (assoc health :floor nil) h))
        at-floor (g/drive health 10.0)
        below (g/drive health 9.0)
        far-below (g/drive health 0.0)
        above (g/drive health 13.0)]
    (is (Double/isFinite (double at-floor)))
    (is (< at-floor 10000.0)
        "lethal floor penalty is bounded instead of a 1e6 cliff")
    (is (approx? (- at-floor (base-drive 10.0))
                 (* 1.5 (double g/floor-penalty-cap)))
        "at/below floor adds at most weight * floor-penalty-cap")
    (is (approx? (- below (base-drive 9.0)) (* 1.5 (double g/floor-penalty-cap)))
        "penalty saturates below the floor")
    (is (> far-below below))
    (is (> below at-floor))
    (is (< (Math/abs (- at-floor (base-drive 10.0)))
           (Math/abs (- at-floor (base-drive 0.0))))
        "floor penalty stays bounded relative to the base drive")
    (is (approx? above (base-drive 13.0))
        "penalty ramps smoothly to zero above the floor")
    (let [near (+ 10.0 (* 0.1 (double g/floor-penalty-cap)))]
      (is (< (Math/abs (- (g/drive health near) (g/drive health 10.0)))
             (Math/abs (- (g/drive health 0.0) (g/drive health 10.0))))
          "no cliff at the floor boundary"))))

(deftest floor-crossing-keeps-credit-and-modulators-bounded
  (let [need {:id :energy :setpoint 1.0 :range [0.5 1.0]
              :weight 0.02 :exponent 2.0 :floor 0.1}
        env-inst (reify env/Env
                   (reset-env [_] {:features (long-array [0])
                                   :need-values {:energy 0.6}})
                   (step-env [_ _]
                     {:observation {:features (long-array [0])
                                    :need-values {:energy 0.1}}
                      :reward 0.0 :done? false}))
        opts {:groups [{:id :act :actions 2}]
              :n-inputs 1 :seed 1 :needs [need]
              :attention {:budget 4 :fund 10.0 :sti 0.0 :bottom-up-rate 0.0
                          :rent-rate 0.0 :diffusion-rate 0.0 :hebbian-rate 0.0
                          :lti-floor 0.0 :salience-decay 0.0}
              :modulators {:emo_resolution 1.0 :emo_competence 0.5
                           :emo_selection_threshold 0.0}
              :policy {:eta 0.0 :lambda 0.8 :gamma 0.95 :tau 1.0}
              :critic {:alpha 0.0 :gamma 0.0}
              :credit {:w-drive 1.0 :w-env 0.0 :w-feedback 0.0
                       :scale-rate 0.05 :scale-floor 1.0}}
        a0 (loop/make-agent env-inst opts)
        [a1 i1] (loop/step! a0)
        [a2 i2] (loop/step! a1)
        [_a3 i3] (loop/step! a2)]
    (is (< (Math/abs (double (:goal-reward i1))) 1.0)
        "crossing the floor yields bounded goal-reward")
    (is (< (double (get-in i1 [:credit-state :scale])) 2.0)
        "credit abs-EMA scale does not blow up")
    (is (> (double (get-in i2 [:mods :emo_resolution])) 0.5)
        "modulator resolution stays healthy at the floor")
    (is (> (double (get-in i2 [:mods :emo_activation])) 0.0))
    (is (> (long (:attention-budget i3)) 1)
        "attention budget does not collapse to its 10% floor")))

(deftest motive-ordering-and-spec-switch
  (let [needs [health ammo]
        vals {:health 60.0 :ammo 10.0}
        es {:health 1.0 :ammo 1.0}
        order (g/motive-order needs vals es)
        best (g/select-motive needs vals es)]
    (is (= (:id (first order)) (:id best)))
    (is (= :health (:id best)))
    (is (> (:motive (first order)) (:motive (second order))))
    ;; higher expected satisfaction can lift a weaker urge
    (let [best2 (g/select-motive needs vals {:health 1.0 :ammo 100.0})]
      (is (= :ammo (:id best2))))
    (let [other (assoc health :setpoint 50 :range [40 50] :weight 1.5 :exponent 2)
          prefs-old (g/log-preference [health ammo] {:health 80.0 :ammo 75.0})
          prefs-new (g/log-preference [other ammo] {:health 80.0 :ammo 75.0})]
      (is (= 0.0 (get prefs-old :health)))
      (is (neg? (get prefs-new :health)))
      (is (< (get prefs-new :health) (get prefs-old :health))))))

(deftest normalized-floor-margin-stays-outside-healthy-range
  (let [need {:id :energy :setpoint 1.0 :range [0.5 1.0]
              :weight 0.02 :exponent 2.0 :floor 0.1}
        drive-at (fn [h] (g/drive need h))]
    (is (= 0.0 (drive-at 0.5)))
    (is (= 0.0 (drive-at 0.6)))
    (is (= 0.0 (drive-at 0.75)))
    (is (= 0.0 (drive-at 1.0))
        "default floor margin does not inject drive inside healthy range")
    (is (pos? (drive-at 0.2))
        "floor penalty still activates between floor and healthy range")
    (is (pos? (drive-at 0.1)))
    (is (< (drive-at 0.2) (drive-at 0.1))
        "floor penalty remains smooth above the floor")
    (let [custom (assoc need :floor-margin 0.05)]
      (is (= 0.0 (g/drive custom 0.5)))
      (is (pos? (g/drive custom 0.12))))))
