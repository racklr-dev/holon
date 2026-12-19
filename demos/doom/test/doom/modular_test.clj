(ns doom.modular-test
  (:require [clojure.test :refer [deftest is testing]]
            [doom.actions :as actions]
            [doom.agent :as agent]
            [doom.baselines :as baselines]
            [doom.modular :as mod]
            [doom.scenarios :as sc]
            [holon.agent.arbiter :as arb]
            [holon.agent.goals :as goals]
            [holon.rng :as rng]))

(defn- approx?
  ([a b] (approx? a b 1e-12))
  ([a b tol] (< (Math/abs (- (double a) (double b))) (double tol))))

(defn- arr= [^doubles a ^doubles b]
  (and (= (alength a) (alength b))
       (every? true? (map (fn [i]
                            (< (Math/abs (- (aget a (long i))
                                            (aget b (long i)))) 1e-12))
                          (range (alength a))))))

(defn- obs
  [& {:keys [health ammo threat prox aim-error phase events items]
      :or {health 80.0 ammo 0.6 threat 0.0 prox 0.0 aim-error 0.0
           phase :none events #{} items {}}}]
  {:scalars {:health health :ammo-frac ammo :threat threat
             :enemy-prox prox :aim-error aim-error}
   :targets {:enemy-count (long threat) :enemy-prox prox
             :enemy-bearing 0.0 :enemy-sector :center}
   :items items
   :events events
   :phase phase
   :need-values {:health health :ammo ammo :threat threat :aim aim-error}})

(defn- item [cat]
  {:code (long-array [0 1]) :category cat :salience 1.0 :novelty 1.0})

(defn- grid-obs [ep s]
  (let [health (- 100.0 (* 7.0 (mod (+ s ep) 8)))
        ammo (/ (double (mod (+ s (* 2 ep)) 7)) 6.0)
        threat (mod (+ s ep) 2)
        prox (if (zero? (mod (+ s ep) 2)) 0.5 0.25)
        aim (/ (double (mod (+ s ep) 5)) 20.0)
        phase (case (mod (+ s ep) 3) 0 :explore 1 :combat 2 :retreat)
        items (if (zero? (mod (+ s ep) 4))
                {:enemy-center-near {:code (long-array [0 2 4 6])
                                     :category :enemy :salience 1.0
                                     :novelty 1.0}}
                {:health-left-far {:code (long-array [1 3 5 7])
                                   :category :health :salience 0.5
                                   :novelty 1.0}})
        events (cond-> #{}
                 (zero? (mod (+ s ep) 5)) (conj :shot)
                 (zero? (mod (+ s ep) 7)) (conj :hit))]
    {:items items
     :scalars {:health health :ammo-frac ammo :threat threat
               :enemy-prox prox :aim-error aim
               :ammo (* 50.0 ammo)
               :nearest-enemy-dist (+ 0.2 (double (mod s 3)))}
     :need-values {:health health :ammo ammo :threat (double threat)
                   :aim aim}
     :phase phase
     :targets {:enemy-count (long threat)
               :enemy-bearing (- (* 0.4 (double (mod (+ s ep) 5))) 0.8)
               :enemy-sector (case (mod (+ s ep) 3) 0 :left 1 :center 2 :right)
               :enemy-distance :mid
               :health-bearing -0.3
               :health-sector :left
               :ammo-bearing 0.6
               :ammo-sector :right}
     :events events
     :tics (+ (* 100 ep) s)}))

(deftest module-order-config-and-initial-state
  (let [basic (sc/load-scenario :basic)
        health (sc/load-scenario :health_gathering)
        defend (sc/load-scenario :defend_the_center)]
    (is (= 40 mod/arbiter-feature-width))
    (is (= [:env :threat :aim] (mod/module-ids basic false)))
    (is (= [:env :threat :aim :explore] (mod/module-ids basic true)))
    (is (= [:env :health] (mod/module-ids health false)))
    (is (= [:env :health :ammo :aim] (mod/module-ids defend false)))
    (is (= [:env :health :ammo :aim :explore]
           (mod/module-ids defend true)))
    (let [l (mod/make-learner defend [:env :health :ammo :aim]
                              {:arbiter? true :explore-mode :thompson
                               :seed 3})
          arb (:arbiter l)
          exp (:exploration l)]
      (is (= 627 (:feature-width l)))
      (is (= 627 (:width l)))
      (is (= [:env :health :ammo :aim] (:module-ids l)))
      (is (= 2 (count (:groups l))))
      (doseq [mid [:env :health :ammo :aim]]
        (let [m (mod/module-lq l mid)]
          (is (= 627 (:n-inputs m)))
          (is (approx? 0.01 (:eta m)))
          (is (approx? 0.8 (:lambda m)))
          (is (approx? 0.95 (:gamma m)))
          (doseq [g (:groups m)]
            (is (every? zero? (map double (:w g))))
            (is (every? zero? (map double (:tr g)))))))
      (is (= [:aim :ammo :env :health] (arb/active-candidates arb))
          "arbiter inspection sorts IDs; add order is module order")
      (let [st (arb/candidate-state arb :health)]
        (is (= 40 (count (:mu st))))
        (is (every? zero? (:mu st)))
        (is (every? #(approx? 0.01 %) (:var st))))
      (is (approx? 0.1 (:epsilon exp)))
      (is (approx? 0.02 (:epsilon-min exp)))
      (is (approx? 0.9995 (:epsilon-decay exp)))
      (is (= 0 (:steps exp)))
      (is (= (rng/state (rng/make-rng 17)) (rng/state (:rng exp))))
      (testing "fixed control has no arbiter"
        (let [lf (mod/make-learner defend [:env :health :ammo :aim]
                                   {:arbiter? false :seed 3})]
          (is (nil? (:arbiter lf)))
          (is (= [:env :health :ammo :aim] (:module-ids lf))))))))

(deftest psi-feature-table-boundaries-and-conjunctions
  (is (= [0] (mod/psi (obs))))
  (testing "thresholds, strict/non-strict boundaries, items, phases, events"
    (is (= [0 1 2] (mod/psi (obs :health 29.999))))
    (is (= [0 2] (mod/psi (obs :health 30.0))))
    (is (= [0 2] (mod/psi (obs :health 69.999))))
    (is (= [0] (mod/psi (obs :health 70.0))))
    (is (= [0 23] (mod/psi (obs :health 90.0))))
    (is (= [0] (mod/psi (obs :health 89.999))))
    (is (= [0 3 4 9 35]
           (mod/psi (obs :ammo 0.199 :items {:a (item :ammo)}))))
    (is (= [0 4] (mod/psi (obs :ammo 0.2))))
    (is (= [0 4] (mod/psi (obs :ammo 0.499))))
    (is (= [0] (mod/psi (obs :ammo 0.5))))
    (is (= [0 24] (mod/psi (obs :ammo 0.8))))
    (is (= [0] (mod/psi (obs :ammo 0.799))))
    (is (= [0 5] (mod/psi (obs :threat 1.0))))
    (is (= [0] (mod/psi (obs :threat 0.0))))
    (is (= [0 6] (mod/psi (obs :prox 0.5))))
    (is (= [0] (mod/psi (obs :prox 0.499))))
    (is (= [0 7] (mod/psi (obs :aim-error 0.121))))
    (is (= [0] (mod/psi (obs :aim-error 0.12))))
    (is (= [0 8] (mod/psi (obs :items {:a (item :health)}))))
    (is (= [0 9] (mod/psi (obs :items {:a (item :ammo)}))))
    (is (= [0 10] (mod/psi (obs :items {:a (item :enemy)}))))
    (is (= [0 11] (mod/psi (obs :phase :combat))))
    (is (= [0 12] (mod/psi (obs :phase :explore))))
    (is (= [0 13] (mod/psi (obs :phase :retreat))))
    (doseq [[idx ev] [[14 :damage-taken] [15 :health-pickup]
                      [16 :ammo-pickup] [17 :shot] [18 :enemy-sighted]
                      [19 :enemy-lost] [20 :hit] [21 :kill] [22 :death]]]
      (is (= [0 idx] (mod/psi (obs :events #{ev}))) (str ev))))
  (testing "all conjunctions 25..39 fire with their base conditions"
    (is (= [0 1 2 8 25 26] (mod/psi (obs :health 29.0 :items {:h (item :health)}))))
    (is (= [0 2 5 27] (mod/psi (obs :health 60.0 :threat 1.0))))
    (is (= [0 1 2 5 27 28] (mod/psi (obs :health 20.0 :threat 1.0))))
    (is (= [0 2 3 4 5 27 29 38]
           (mod/psi (obs :health 60.0 :threat 1.0 :ammo 0.1))))
    (is (= [0 5 7 30] (mod/psi (obs :threat 1.0 :aim-error 0.2))))
    (is (= [0 5 6 31] (mod/psi (obs :prox 0.5 :threat 1.0))))
    (is (= [0 6 7 32] (mod/psi (obs :prox 0.5 :aim-error 0.2))))
    (is (= [0 2 14 33] (mod/psi (obs :health 60.0 :events #{:damage-taken}))))
    (is (= [0 2 12 34] (mod/psi (obs :health 60.0 :phase :explore))))
    (is (= [0 2 3 4 9 35 38]
           (mod/psi (obs :health 60.0 :ammo 0.1 :items {:a (item :ammo)}))))
    (is (= [0 7 10 36]
           (mod/psi (obs :aim-error 0.2 :items {:a (item :enemy)}))))
    (is (= [0 5 17 37] (mod/psi (obs :threat 1.0 :events #{:shot}))))
    (is (= [0 5 23 39] (mod/psi (obs :health 95.0 :threat 1.0)))))
  (testing "sorted, distinct, within [0,40), and every index 0..39 reachable"
    (let [samples [(obs)
                   (obs :health 95.0 :ammo 0.9 :threat 1.0)
                   (obs :phase :combat)
                   (obs :phase :retreat)
                   (obs :health 29.0 :ammo 0.1 :threat 1.0 :prox 0.5
                        :aim-error 0.2 :phase :explore
                        :events #{:damage-taken :health-pickup :ammo-pickup
                                  :shot :enemy-sighted :enemy-lost :hit
                                  :kill :death}
                        :items {:h (item :health) :a (item :ammo)
                                :e (item :enemy)})]
          ps (mapv mod/psi samples)]
      (doseq [p ps]
        (is (= p (vec (sort (distinct p)))))
        (is (every? #(and (integer? %) (<= 0 (long %) 39)) p))
        (is (= 0 (first p)))
        (is (< (count p) 40)))
      (is (= (set (range 40)) (set (mapcat identity ps))))
      (is (= 40 mod/arbiter-feature-width)))))

(deftest reward-channels-and-explore-seen
  (let [scenario (sc/load-scenario :defend_the_center)
        needs (into {} (map (fn [n] [(:id n) n]) (:needs scenario)))
        obs1 {:need-values {:health 100.0 :ammo 1.0 :aim 0.0}
              :items {:seen1 {:code (long-array [0])}}}
        obs2 {:need-values {:health 50.0 :ammo 0.0 :aim 0.5}
              :items {:seen1 {:code (long-array [0])}
                      :new1 {:code (long-array [1])}
                      :new2 {:code (long-array [2])}}}
        res {:reward 1.25 :done? false}
        [rewards seen']
        (mod/module-rewards scenario
                            [:env :health :ammo :aim :explore]
                            obs1 obs2 res #{:old :seen1})]
    (is (approx? 1.25 (:env rewards)))
    (is (approx? (- (goals/drive (needs :health) 100.0)
                    (goals/drive (needs :health) 50.0))
                 (:health rewards)))
    (is (approx? (- (goals/drive (needs :ammo) 1.0)
                    (goals/drive (needs :ammo) 0.0))
                 (:ammo rewards)))
    (is (approx? (- (goals/drive (needs :aim) 0.0)
                    (goals/drive (needs :aim) 0.5))
                 (:aim rewards)))
    (is (approx? 0.4 (:explore rewards))
        "two item ids not in seen (obs2 keys minus :old) -> 0.2*2")
    (is (= #{:old :seen1 :new1 :new2} seen'))
    (testing "missing need values default to 0.0 -> zero drive reduction"
      (let [[r2 _] (mod/module-rewards scenario [:health]
                                       {} {} {:reward 0.0} #{})]
        (is (approx? 0.0 (:health r2)))))
    (testing "reset-episode initializes seen from reset-obs item ids"
      (let [l (mod/make-learner scenario [:env :explore]
                                {:arbiter? false :seed 1})
            l1 (assoc l :seen #{:old})
            l2 (mod/reset-episode l1 {:items {:a {:code (long-array [0])}
                                              :b {:code (long-array [1])}}})]
        (is (= #{:a :b} (:seen l2)))))))

(defn- run-parity [scenario scenario-label]
  (let [groups (actions/make-groups (:action-groups scenario))
        space (agent/make-space)
        n (:n space)
        qopts (merge {:eta 0.01 :lambda 0.8 :gamma 0.95 :epsilon 0.1
                      :epsilon-min 0.02 :epsilon-decay 0.9995}
                     (:baseline scenario))
        lq0 (baselines/make-linear-q groups space n qopts)
        mod0 (mod/make-learner scenario [:env] {:arbiter? false :seed 1})
        state {:lq lq0 :mod mod0 :obs (grid-obs 0 0) :out []}]
    (is (= qopts (:q-opts mod0)))
    (loop [i 0
           lq lq0
           m mod0
           obs (grid-obs 0 0)
           actions-out []
           flags-out []]
      (if (< i 52)
        (let [ep (quot i 13)
              s (mod i 13)
              done? (and (= s 12) (even? ep))
              ep-end? (= s 12)
              obs2 (if (< s 12)
                     (grid-obs ep (inc s))
                     (grid-obs (+ ep 100) 0))
              y (+ -0.4 (* 0.13 (double (mod (* 3 i) 17))))
              phi (agent/feature-vector space obs)
              [lq1 lq-acts] (baselines/linear-q-act lq phi)
              [m1 info] (mod/prepare-step m obs)
              mod-acts (:actions info)
              next-phi (if done? (long-array 0)
                           (agent/feature-vector space obs2))
              lq2 (baselines/linear-q-update lq1 phi lq-acts y
                                             next-phi done?)
              m2 (mod/finish-step m1 obs obs2 {:reward y :done? done?}
                                  mod-acts info)
              mmod (:groups (mod/module-lq m2 :env))
              mgroups (:groups lq2)]
          (is (= lq-acts mod-acts) (str scenario-label " actions step " i))
          (is (= (:steps lq1) (get-in m1 [:exploration :steps]))
              (str scenario-label " steps " i))
          (is (approx? (:epsilon lq1)
                       (get-in m1 [:exploration :epsilon]))
              (str scenario-label " epsilon " i))
          (is (= (count groups) (count mmod)))
          (doseq [[gl gm] (map vector mgroups mmod)]
            (is (arr= (:w gl) (:w gm)) (str scenario-label " weights " i))
            (is (arr= (:tr gl) (:tr gm)) (str scenario-label " traces " i)))
          (let [[lq3 m3 m4]
                (if ep-end?
                  (let [reset-obs (grid-obs (inc ep) 0)
                        lq3 (baselines/linear-q-reset-traces! lq2)
                        m3 (mod/reset-episode m2 reset-obs)]
                    (doseq [g (:groups (mod/module-lq m3 :env))]
                      (is (every? zero? (map double (:tr g)))
                          (str scenario-label " trace reset " i)))
                    [lq3 m3 m3])
                  [lq2 m2 m2])
                next-obs (if ep-end? (grid-obs (inc ep) 0) obs2)]
            (is (= (:steps lq3) (get-in m3 [:exploration :steps])))
            (is (approx? (:epsilon lq3)
                         (get-in m3 [:exploration :epsilon])))
            (doseq [[gl gm] (map vector (:groups lq3)
                                 (:groups (mod/module-lq m3 :env)))]
              (is (arr= (:w gl) (:w gm)))
              (is (arr= (:tr gl) (:tr gm))))
            (recur (inc i) lq3 m4 next-obs
                   (conj actions-out mod-acts)
                   (conj flags-out (:random-flags info)))))
        {:actions actions-out :flags flags-out}))))

(deftest env-only-module-parity-with-linear-q
  (testing "default epsilon schedule random+greedy branches exact"
    (let [scenario (sc/load-scenario :defend_the_center)
          {:keys [flags]} (run-parity scenario "default")]
      (is (some true? (mapcat identity flags)) "random branch occurs")
      (is (some false? (mapcat identity flags)) "greedy branch occurs")))
  (testing "forced greedy and forced random branches exact"
    (let [scenario (sc/load-scenario :defend_the_center)
          greedy (assoc scenario :baseline
                        (assoc (:baseline scenario)
                               :epsilon 0.0 :epsilon-min 0.0))
          random (assoc scenario :baseline
                        (assoc (:baseline scenario)
                               :epsilon 1.0 :epsilon-min 1.0))
          fg (:flags (run-parity greedy "greedy"))
          fr (:flags (run-parity random "random"))]
      (is (every? false? (mapcat identity fg)))
      (is (every? true? (mapcat identity fr))))))

(deftest step-wiring-all-modules-update-arbiter-observe-and-reset
  (let [scenario (sc/load-scenario :defend_the_center)
        groups (actions/make-groups (:action-groups scenario))
        space (agent/make-space)
        modules [:env :health :ammo :aim :explore]
        l0 (mod/make-learner scenario modules
                             {:arbiter? true :explore-mode :thompson
                              :seed 7})
        l0 (assoc l0 :seen #{:old})
        obs1 {:scalars {:health 80.0 :ammo-frac 0.5 :threat 1.0
                        :enemy-prox 0.5 :aim-error 0.2}
              :items {:old {:code (long-array [0])}
                      :newh {:code (long-array [1]) :category :health}}
              :events #{:shot} :phase :combat
              :need-values {:health 80.0 :ammo 0.5 :aim 0.2}
              :targets {:enemy-count 1 :enemy-bearing 0.0}}
        obs2 {:scalars {:health 65.0 :ammo-frac 0.4 :threat 0.0
                        :enemy-prox 0.0 :aim-error 0.0}
              :items {:old {:code (long-array [0])}
                      :newh {:code (long-array [1]) :category :health}
                      :newa {:code (long-array [2]) :category :ammo}}
              :events #{} :phase :explore
              :need-values {:health 65.0 :ammo 0.4 :aim 0.0}
              :targets {:enemy-count 0}}
        [l1 info] (mod/prepare-step l0 obs1)
        arb1 (:arbiter l1)
        chosen (:chosen-module info)
        res {:reward 0.75 :done? false}
        [rewards seen'] (mod/module-rewards scenario modules obs1 obs2
                                            res (:seen l1))
        done? (boolean (:done? res))
        next-phi (agent/feature-vector space obs2)
        l2 (mod/finish-step l1 obs1 obs2 res (:actions info) info)]
    (is (contains? (set modules) chosen))
    (is (= chosen (:chosen (:arbiter-info info))))
    (testing "all modules update own Q heads on executed actions/rewards"
      (doseq [mid modules]
        (let [lq0 (baselines/make-linear-q groups space (:n space)
                                           (:q-opts l0))
              exp (baselines/linear-q-update lq0 (:phi info) (:actions info)
                                             (get rewards mid)
                                             next-phi done?)
              got (:groups (mod/module-lq l2 mid))]
          (doseq [[ge gg] (map vector (:groups exp) got)]
            (is (arr= (:w ge) (:w gg)) (str mid " weights"))
            (is (arr= (:tr ge) (:tr gg)) (str mid " traces"))))))
    (testing "arbiter observes chosen module with psi and env reward"
      (let [exp-arb (arb/observe arb1 chosen (:psi info) (:env rewards))]
        (doseq [id modules]
          (is (= (arb/candidate-state exp-arb id)
                 (arb/candidate-state (:arbiter l2) id))
              (str id " candidate state"))))
      (is (= seen' (:seen l2)))
      (is (every? (fn [idx]
                    (> (double (nth (:mu (arb/candidate-state
                                          (:arbiter l2) chosen)) idx))
                       0.0))
                  (:psi info)))
      (is (some #(and (not= % chosen)
                      (every? zero? (:mu (arb/candidate-state (:arbiter l2) %))))
                modules)))
    (testing "eps schedule uses pre-update epsilon and increments steps"
      (is (= 0 (:steps (:exploration l0))))
      (is (approx? 0.1 (:epsilon info)))
      (is (approx? 0.1 (:epsilon (:exploration l0))))
      (is (= 1 (:steps (:exploration l1))))
      (is (approx? (* 0.1 0.9995) (:epsilon (:exploration l1)))))
    (testing "fixed sum control proposes argmax of summed module Qs"
      (let [lf0 (mod/make-learner scenario [:env :health]
                                  {:arbiter? false :seed 1})
            [lf1 infof] (mod/prepare-step lf0 obs1)
            lf2 (mod/finish-step lf1 obs1 obs2 {:reward 0.8 :done? false}
                                 (:actions infof) infof)
            [_ infof2] (mod/prepare-step lf2 obs1)
            phi2 ^longs (:phi infof2)
            n (long (:width lf2))
            msgroups (mapv (fn [mid] (:groups (mod/module-lq lf2 mid)))
                           [:env :health])
            qsum (fn [gi a]
                   (reduce + 0.0
                           (for [gset msgroups
                                 :let [g (nth gset gi)
                                       w ^doubles (:w g)]]
                             (loop [i 0 acc 0.0]
                               (if (< i (alength phi2))
                                 (let [f (long (aget phi2 i))]
                                   (recur (inc i)
                                          (+ acc (aget w (+ (* (long a) n) f)))))
                                 acc)))))
            expected (mapv (fn [gi]
                             (let [g (nth (:groups lf2) gi)
                                   na (long (:actions g))
                                   vals (mapv #(qsum gi %) (range na))]
                               (loop [a 1 bi 0 bv (double (nth vals 0))]
                                 (if (< a na)
                                   (let [v (double (nth vals a))]
                                     (recur (inc a) (if (> v bv) a bi)
                                            (if (> v bv) v bv)))
                                   bi))))
                           (range (count (:groups lf2))))]
        (is (= expected (:proposal-actions infof2)))))
    (testing "reset-episode clears traces and seen only"
      (let [before-trace-nonzero?
            (some (fn [mid]
                    (some (fn [g] (some #(not (zero? (double %))) (:tr g)))
                          (:groups (mod/module-lq l2 mid))))
                  modules)
            weights-before (into {}
                                 (for [mid modules]
                                   [mid (mapv (fn [g] (vec (:w g)))
                                              (:groups (mod/module-lq l2 mid)))]))
            arb-before (into {}
                             (for [mid modules]
                               [mid (arb/candidate-state (:arbiter l2) mid)]))
            exp-before (:exploration l2)
            lr (mod/reset-episode l2 {:items {:r1 {:code (long-array [0])}
                                              :r2 {:code (long-array [1])}}})]
        (is before-trace-nonzero?)
        (doseq [mid modules]
          (doseq [g (:groups (mod/module-lq lr mid))]
            (is (every? zero? (map double (:tr g)))))
          (is (= (get weights-before mid)
                 (mapv (fn [g] (vec (:w g)))
                       (:groups (mod/module-lq lr mid)))))
          (is (= (get arb-before mid)
                 (arb/candidate-state (:arbiter lr) mid))))
        (is (= #{:r1 :r2} (:seen lr)))
        (is (= (:steps exp-before) (get-in lr [:exploration :steps])))
        (is (approx? (:epsilon exp-before)
                     (get-in lr [:exploration :epsilon])))))
    (testing "competing proposal modules and deterministic learner states"
      (let [la (mod/make-learner scenario modules
                                 {:arbiter? true :explore-mode :thompson
                                  :seed 11})
            lb (mod/make-learner scenario modules
                                 {:arbiter? true :explore-mode :thompson
                                  :seed 11})
            run-seq (fn [l]
                      (let [[l1 i1] (mod/prepare-step l obs1)
                            l1 (assoc l1 :seen (:seen l))
                            l2 (mod/finish-step l1 obs1 obs2
                                                {:reward 0.5 :done? false}
                                                (:actions i1) i1)
                            [l3 i3] (mod/prepare-step l2 obs2)
                            l3 (mod/finish-step l3 obs2 obs1
                                                {:reward -0.2 :done? true}
                                                (:actions i3) i3)]
                        [l2 l3 i1 i3]))
            [a2 a3 ai1 ai3] (run-seq (assoc la :seen #{:old}))
            [b2 b3 bi1 bi3] (run-seq (assoc lb :seen #{:old}))]
        (is (= (:actions ai1) (:actions bi1)))
        (is (= (:actions ai3) (:actions bi3)))
        (doseq [mid modules]
          (is (= (mapv (fn [g] (vec (:w g)))
                       (:groups (mod/module-lq a3 mid)))
                 (mapv (fn [g] (vec (:w g)))
                       (:groups (mod/module-lq b3 mid))))))
        (is (= (:seen a3) (:seen b3)))
        (is (= (get-in a3 [:exploration :epsilon])
               (get-in b3 [:exploration :epsilon])))
        (is (= (arb/candidate-state (:arbiter a3) :env)
               (arb/candidate-state (:arbiter b3) :env)))))))
