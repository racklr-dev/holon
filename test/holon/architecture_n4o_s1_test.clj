(ns holon.architecture-n4o-s1-test
  (:require [clojure.set :as set]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.efe :as efe]
            [holon.agent.efe-extensions :as ext]
            [holon.agent.goals :as goals]
            [holon.agent.grounding :as grounding]
            [holon.agent.hierarchy :as h]
            [holon.agent.hierarchy-planner :as planner]
            [holon.agent.hierarchy-runtime :as hr]
            [holon.agent.semimarkov :as sm]
            [holon.canonical :as canon]
            [holon.region.belief :as belief]
            [holon.sensorimotor :as sensorimotor]
            [holon.sensorimotor.runtime :as rt]))

(defn- approx= [a b]
  (< (Math/abs (- (double a) (double b))) 1.0e-7))

(defn- h-need []
  {:id :health :setpoint 1.0 :range [0.5 1.0] :weight 1.0
   :exponent 1.0 :floor 0.1})

(defn- entry-index [schema pred]
  (first (keep-indexed (fn [i e] (when (pred e) i)) (:entries schema))))

(deftest sojourn-cost-weight-utilities-and-preference-threading
  (let [need (h-need)
        schema (grounding/make-outcome-schema [need] [] {:threshold 0.05})
        values {:health 0.3}
        base (grounding/outcome-utilities schema [need] values)
        explicit-zero (grounding/outcome-utilities
                       schema [need] values {:sojourn-cost-weight 0.0})
        costed (grounding/outcome-utilities
                schema [need] values {:sojourn-cost-weight 1.0})
        idx (fn [bin] (entry-index schema #(and (= :health (:need %))
                                                (= (long bin) (long (:bin %))))))
        span 0.5
        h0 0.3
        th 0.05
        expected-util (fn [bin]
                        (let [i (idx bin)
                              h2 (+ h0 (* (double bin) th span))
                              total (goals/total-drive-at
                                     [need] (assoc values :health h2))]
                          (- (double (nth base i)) (double total))))]
    (is (= base explicit-zero)
        "absent or zero sojourn weight preserves exact utility values")
    (is (neg? (double (nth costed (idx 0))))
        "linger stable outcome is negative utility while drive is elevated")
    (doseq [bin [-1 0 1]]
      (is (approx= (expected-util bin)
                   (double (nth costed (idx bin))))
          (str "sojourn cost subtracts post-move total drive for bin " bin)))
    (is (thrown? Exception
                 (grounding/outcome-utilities
                  schema [need] values {:sojourn-cost-weight -0.1})))
    (is (thrown? Exception
                 (grounding/outcome-utilities
                  schema [need] values {:sojourn-cost-weight Double/NaN})))
    (testing "preferences-from-needs forwards sojourn cost"
      (let [p0 (grounding/preferences-from-needs schema [need] values
                                                 {:beta 1.0
                                                  :sojourn-cost-weight 0.0})
            p1 (grounding/preferences-from-needs schema [need] values
                                                 {:beta 1.0
                                                  :sojourn-cost-weight 1.0})
            loss-i (idx -1) gain-i (idx 1)]
        (is (not= p0 p1))
        (is (> (double (nth p1 gain-i)) (double (nth p1 loss-i)))
            "less distant unhealthy outcome retains higher preference")))
    (testing "runtime grounded-preferences threads sojourn cost"
      (let [gp (var-get (resolve 'holon.sensorimotor.runtime/grounded-preferences))
            config {:needs [need]
                    :grounding {:sojourn-cost-weight 1.0}}
            ctx {:need-values values :outcome-schema schema}
            actual (gp config ctx)
            expected (mapv #(Math/log (max 1.0e-12 (double %)))
                           (grounding/preferences-from-needs
                            schema [need] values
                            {:beta 1.0 :sojourn-cost-weight 1.0}))]
        (is (= (count expected) (count actual)))
        (doseq [[a b] (map vector actual expected)]
          (is (approx= a b)))))
    (testing "hierarchy prefs-for threads sojourn cost"
      (let [pf (var-get (resolve 'holon.agent.hierarchy-runtime/prefs-for))
            state {:levels [{:outcome-schema schema}]}
            ctx {:config {:needs [need]
                          :grounding {:sojourn-cost-weight 1.0}}
                 :next-need-values values}
            actual (pf state ctx)
            expected (mapv #(Math/log (max 1.0e-12 (double %)))
                           (grounding/preferences-from-needs
                            schema [need] values
                            {:beta 1.0 :sojourn-cost-weight 1.0}))]
        (is (= (count expected) (count actual)))
        (doseq [[a b] (map vector actual expected)]
          (is (approx= a b)))))))

(deftest signed-velocity-and-opt-in-feature-lane
  (let [need (h-need)
        rec (goals/drive-features [need] {:health 0.8} {:health 0.6})
        crash (goals/drive-features [need] {:health 0.8} {:health 1.0})
        none (goals/drive-features [need] {:health 0.8})
        r-need (:needs rec)
        c-need (:needs crash)
        desc-default (goals/drive-block-descriptors [need] {:width 8})
        desc-signed (goals/drive-block-descriptors [need]
                                                    {:width 8
                                                     :signed-velocity? true})
        ids-default (mapv :id desc-default)
        signed-id :drive-health-signed-velocity
        space-default (sensorimotor/feature-space-descriptor desc-default)
        space-signed (sensorimotor/feature-space-descriptor desc-signed)
        bits (fn [space df]
               (set (rt/standard-joint-sdr space {} {:drive-features df
                                                     :htm {} :regions {}})))
        bits-default-rec (bits space-default rec)
        bits-default-crash (bits space-default crash)
        bits-signed-rec (bits space-signed rec)
        bits-signed-crash (bits space-signed crash)
        signed-block (get-in space-signed [:blocks signed-id])
        in-signed? (fn [bs block]
                     (let [off (long (:offset block))
                           w (long (:width block))]
                       (set (filter #(and (>= (long %) off)
                                          (< (long %) (+ off w))) bs))))]
    (is (approx= 0.4 (get-in r-need [:health :velocity])))
    (is (approx= -0.4 (get-in c-need [:health :velocity])))
    (is (approx= 0.0 (get-in none [:needs :health :velocity])))
    (is (approx= 0.2 (get-in r-need [:health :urgency])))
    (is (approx= 0.2 (get-in c-need [:health :urgency])))
    (is (not (contains? (set ids-default) signed-id))
        "signed velocity lane is opt-in and absent by default")
    (is (some #{signed-id} (mapv :id desc-signed)))
    (doseq [b (vals (:blocks space-default))]
      (is (= b (get-in space-signed [:blocks (:id b)]))
          "enabling signed velocity appends a lane without moving existing blocks"))
    (is (= (+ 8 (long (:n space-default))) (long (:n space-signed))))
    (is (= bits-default-rec bits-default-crash)
        "unsigned default blocks cannot distinguish recovering from crashing")
    (is (not= bits-signed-rec bits-signed-crash)
        "signed velocity block distinguishes recovering from crashing needs")
    (is (= (set/difference bits-signed-rec
                           (in-signed? bits-signed-rec signed-block))
           (set/difference bits-signed-crash
                           (in-signed? bits-signed-crash signed-block)))
        "only signed-velocity block bits differ")
    (is (> (count (in-signed? bits-signed-rec signed-block))
           (count (in-signed? bits-signed-crash signed-block)))
        "recovering need activates more signed lane bits than crashing need")
    (testing "recovery velocity is oriented by drive direction even when high is bad"
      (let [threat {:id :threat :setpoint 0.0 :range [0.0 0.1]
                    :weight 1.0 :exponent 1.0 :floor 0.0}
            worse (goals/drive-features [threat] {:threat 0.5} {:threat 0.4})
            better (goals/drive-features [threat] {:threat 0.3} {:threat 0.4})
            heal-up (goals/drive-features [need] {:health 0.3} {:health 0.2})]
        (is (> (double (get-in worse [:needs :threat :velocity])) 0.0))
        (is (< (double (get-in worse [:needs :threat :recovery-velocity])) 0.0)
            "rising threat need means drive is worsening")
        (is (> (double (get-in better [:needs :threat :recovery-velocity])) 0.0))
        (is (> (double (get-in heal-up [:needs :health :recovery-velocity])) 0.0)
            "normal need moving toward healthy range is recovering")))))

(deftest anti-dwell-plan-and-step-terms-are-conditional
  (let [opt-plan (ext/anti-dwell-plan
                  {:anti-dwell-weight 1.0 :anti-dwell-drive 0.8
                   :anti-dwell-scale 0.2 :settle-weight 0.0}
                  [1.0 0.0] [1.0 0.0])
        move-plan (ext/anti-dwell-plan
                   {:anti-dwell-weight 1.0 :anti-dwell-drive 0.8
                    :anti-dwell-scale 0.2 :settle-weight 0.0}
                   [1.0 0.0] [0.0 1.0])
        settle-plan (ext/anti-dwell-plan
                     {:anti-dwell-weight 0.0 :settle-weight 1.0
                      :anti-dwell-drive 0.0 :anti-dwell-scale 0.2}
                     [1.0 0.0] [1.0 0.0])
        zero-plan (ext/anti-dwell-plan
                   {:anti-dwell-weight 0.0 :settle-weight 0.0}
                   [1.0 0.0] [1.0 0.0])]
    (is (approx= 1.0 (:p-stay opt-plan)))
    (is (approx= 0.8 (:drive-fraction opt-plan)))
    (is (approx= 0.8 (:term opt-plan)))
    (is (approx= 0.0 (:p-stay move-plan)))
    (is (approx= 0.0 (:term move-plan)))
    (is (approx= -1.0 (:term settle-plan)))
    (is (nil? zero-plan)
        "zero anti-dwell and settle weights disable the term")
    (is (nil? (ext/anti-dwell-term zero-plan)))
    (is (= {:anti-dwell 0.8} (ext/anti-dwell-term opt-plan)))
    (is (thrown? Exception
                 (ext/anti-dwell-plan
                  {:anti-dwell-weight -1.0 :anti-dwell-drive 0.5}
                  [1.0 0.0] [1.0 0.0])))
    (is (thrown? Exception
                 (ext/anti-dwell-plan
                  {:anti-dwell-weight 1.0 :anti-dwell-drive -0.5}
                  [1.0 0.0] [1.0 0.0])))))

(defn- n4o-model [S A trans outcome]
  (let [m (belief/make-action-model
           {:actions A :states S :outcomes 2 :prior 0.0001 :forget 1.0})]
    (assoc m
           :transition-counts
           (vec (for [a (range A) s (range S) sp (range S)]
                  (* 1000.0 (double (trans a s sp)))))
           :outcome-counts
           (vec (for [a (range A) s (range S) o (range 2)]
                  (* 1000.0 (double (outcome a s o)))))
           :observations (* 1000 A S))))

(defn- tied-two-state-model []
  (n4o-model
   2 2
   (fn [a s sp]
     (if (zero? (long a))
       (if (= s sp) 1.0 0.0)
       (if (= sp (- 1 (long s))) 1.0 0.0)))
   (fn [_ _ o] (if (zero? (long o)) 1.0 0.0))))

(deftest efe-anti-dwell-terms-and-stable-default
  (let [m (tied-two-state-model)
        base {:state 0 :preferences [0.0 2.0] :horizon 2 :gamma 0.5
              :costs [0.0 0.0]}
        base-sel (efe/select-action m base)
        zero-sel (efe/select-action
                  m (assoc base :anti-dwell-weight 0.0 :settle-weight 0.0))
        ad-opts (assoc base :anti-dwell-weight 1.0 :anti-dwell-drive 0.8
                       :anti-dwell-scale 0.2 :settle-weight 0.0)
        ad-sel (efe/select-action m ad-opts)
        ad-step0 (efe/step-efe m 0 [1.0 0.0] [0.0 2.0] ad-opts)
        ad-step1 (efe/step-efe m 1 [1.0 0.0] [0.0 2.0] ad-opts)
        base-step0 (efe/step-efe m 0 [1.0 0.0] [0.0 2.0] base)
        settle-opts (assoc base :anti-dwell-weight 0.0 :settle-weight 1.0
                           :anti-dwell-drive 0.0 :anti-dwell-scale 0.2)
        settle-sel (efe/select-action m settle-opts)]
    (is (= base-sel zero-sel)
        "zero anti-dwell weights preserve exact rollout output")
    (is (not (contains? (get-in base-step0 [:terms]) :anti-dwell)))
    (is (not-any? #(contains? (:terms %) :anti-dwell)
                  (:candidate-scores base-sel)))
    (is (not-any? #(contains? % :anti-dwell)
                  (mapcat :trace (:candidate-scores base-sel))))
    (is (= 0 (:chosen base-sel)) "default tied rollout picks lowest action")
    (is (= 1 (:chosen ad-sel))
        "anti-dwell penalizes self-transition under unresolved drive")
    (is (approx= 0.8 (get-in ad-step0 [:terms :anti-dwell])))
    (is (approx= 0.0 (get-in ad-step1 [:terms :anti-dwell])))
    (is (approx= (+ (double (get-in base-step0 [:terms :total-efe])) 0.8)
                 (double (get-in ad-step0 [:terms :total-efe]))))
    (is (contains? (get-in ad-sel [:candidate-scores 0 :terms]) :anti-dwell))
    (is (contains? (get-in ad-sel [:candidate-scores 0 :step-terms 0])
                   :anti-dwell))
    (let [m-rev (n4o-model
                 2 2
                 (fn [a s sp]
                   (if (zero? (long a))
                     (if (= sp (- 1 (long s))) 1.0 0.0)
                     (if (= s sp) 1.0 0.0)))
                 (fn [_ _ o] (if (zero? (long o)) 1.0 0.0)))
          default-rev (efe/select-action m-rev base)
          settle-rev (efe/select-action m-rev settle-opts)]
      (is (= 0 (:chosen default-rev)))
      (is (= 1 (:chosen settle-rev))
          "low drive with settle weight favors stay stability over escape")
      (is (approx= -1.0
                   (double (get-in (efe/step-efe m-rev 1 [1.0 0.0] [0.0 2.0]
                                                 settle-opts)
                                   [:terms :anti-dwell])))))))

(deftest anti-dwell-six-step-escape-beyond-horizon-trap
  (let [S 7
        chain (n4o-model
               S 2
               (fn [a s sp]
                 (if (zero? (long a))
                   (if (= s sp) 1.0 0.0)
                   (if (= sp (min (dec S) (inc (long s)))) 1.0 0.0)))
               (fn [_ s o]
                 (if (= (long o) (if (= (long s) (dec S)) 1 0)) 1.0 0.0)))
        base {:preferences [0.0 2.0] :horizon 5 :gamma 0.5
              :costs [0.0 0.0]}
        default0 (efe/select-action chain (assoc base :state 0))
        active (assoc base :anti-dwell-weight 1.0 :anti-dwell-drive 0.8
                      :anti-dwell-scale 0.2 :settle-weight 0.0)
        states (reductions (fn [s _]
                             (if (= 1 (:chosen (efe/select-action
                                                chain (assoc active :state s))))
                               (min (dec S) (inc (long s)))
                               (long s)))
                           (long 0)
                           (range 6))
        chosen (vec (for [s (range 6)]
                      (:chosen (efe/select-action
                                chain (assoc active :state s)))))]
    (is (= 0 (:chosen default0))
        "horizon-5 planning cannot see the 6-step sparse goal and ties on stay")
    (is (= (vec (repeat 6 1)) chosen)
        "anti-dwell picks forward escape at each pre-goal state")
    (is (= (dec S) (last states))
        "six anti-dwell steps reach the goal state beyond horizon")))

(defn- h-schema []
  (grounding/make-outcome-schema
   [(h-need)] []))

(defn- legacy-partition []
  (let [A [:basin :a] B [:basin :b]
        m2b {:a A :b B}
        b2m {A [:a] B [:b]}]
    {:schema-version 1 :type :partition
     :micro->basin m2b :basin->micros b2m
     :basins {A {:id A :members [:a] :size 1 :confidence 1.0}
              B {:id B :members [:b] :size 1 :confidence 1.0}}
     :adjacency {A #{B} B #{A}}
     :portals {}
     :metrics {:n-micro 2 :n-basins 2 :micro-diameter 1 :basin-diameter 1
               :internal-dwell-ratio 0.9 :boundary-flux 0.1
               :spectral-gap 0.2 :timescale-separation 2.0}
     :status :partition :canonical-order (canon/sort-canonical [:a :b])}))

(def A [:basin :a])
(def B [:basin :b])

(defn- obs-n [model state oid next outcome n]
  (reduce (fn [m _] (sm/observe-option m state oid next outcome 1))
          model (range (long n))))

(defn- pair-level [cfg]
  (let [cfg' (h/merge-config
              (merge {:max-degree 8 :forget 1.0 :prior 1.0
                      :level-horizon 2 :level-gamma 0.9 :level-beam-width 4
                      :duration-discount-mode :expected
                      :duration-cost-mode :mean
                      :option-exploration-weight 0.0}
                     cfg))
        lvl (h/make-relational-level
             1 (legacy-partition)
             {:config cfg' :outcome-schema (h-schema)})]
    (assoc lvl :config cfg' :current (assoc (:current lvl) :basin A))))

(defn- seed-pair [level]
  (let [stay-a (sm/stay-option-id A)
        stay-b (sm/stay-option-id B)
        reach-ab (sm/reach-option-id A B)]
    (update level :semimarkov
            (fn [m]
              (-> m
                  (obs-n A stay-a A 1 20)
                  (obs-n A reach-ab B 1 20)
                  (obs-n B stay-b B 1 20))))))

(deftest hierarchy-option-planning-forwards-anti-dwell
  (let [level (seed-pair (pair-level {}))
        prefs [0.0 0.0 0.0]
        ctx0 {:preferences prefs
              :drive-features {:needs {} :total-drive 0.0}
              :uncertainty 0.0}
        default-res (planner/select-option level ctx0 (:config level))
        default-cands (get-in default-res [:efe :candidate-scores])
        zero-level (seed-pair (pair-level {:anti-dwell-weight 0.0
                                           :settle-weight 0.0
                                           :anti-dwell-scale 0.25}))
        zero-res (planner/select-option zero-level ctx0 (:config zero-level))
        high-ctx (assoc-in ctx0 [:drive-features :total-drive] 0.75)
        ad-level (seed-pair (pair-level {:anti-dwell-weight 1.0
                                         :anti-dwell-scale 0.25
                                         :settle-weight 0.0}))
        ad-res (planner/select-option ad-level high-ctx (:config ad-level))
        ad-cands (get-in ad-res [:efe :candidate-scores])
        stay-cand (get-in ad-cands [0])
        reach-cand (get-in ad-cands [1])
        stay-anti (double (get-in stay-cand [:terms :anti-dwell]))
        reach-anti (double (get-in reach-cand [:terms :anti-dwell]))
        low-ctx (assoc-in ctx0 [:drive-features :total-drive] 0.0)
        settle-level (seed-pair (pair-level {:anti-dwell-weight 0.0
                                             :settle-weight 1.0
                                             :anti-dwell-scale 0.25}))
        settle-res (planner/select-option settle-level low-ctx
                                          (:config settle-level))
        settle-stay (get-in settle-res [:efe :candidate-scores 0])
        settle-anti (double (get-in settle-stay [:terms :anti-dwell]))]
    (is (not-any? #(contains? (:terms %) :anti-dwell) (vals default-cands))
        "default hierarchy option planning omits anti-dwell terms")
    (is (= default-cands (get-in zero-res [:efe :candidate-scores]))
        "zero weights preserve default hierarchy rollout output")
    (is (> stay-anti 0.5))
    (is (< reach-anti 0.1))
    (is (> stay-anti (* 5.0 reach-anti))
        "self-transition stay carries the anti-dwell penalty")
    (is (contains? (get-in stay-cand [:step-terms 0]) :anti-dwell))
    (is (= (sm/reach-option-id A B) (:option ad-res))
        "high drive anti-dwell escapes sticky stay option")
    (is (< settle-anti -0.9))
    (is (= (sm/stay-option-id A) (:option settle-res))
        "low drive settle weight selects stay stability")
    (is (thrown? Exception
                 (h/check-config
                  (h/merge-config {:anti-dwell-weight -1.0})))
        "negative anti-dwell weight rejected")
    (is (thrown? Exception
                 (h/check-config
                  (h/merge-config {:settle-weight Double/NaN})))
        "non-finite settle weight rejected")
    (is (thrown? Exception
                 (h/check-config
                  (h/merge-config {:anti-dwell-scale 0.0})))
        "non-positive anti-dwell scale rejected")))

(deftest runtime-decision-efe-opts-threads-anti-dwell-drive
  (let [base {:preferences [0.0 0.0] :state 0}
        ctx {:total-drive 0.9
             :drive-features {:needs {} :total-drive 0.9}
             :inference-decision {:state-prior {} :state-prior-precision 0.0}}
        plain (hr/decision-efe-opts {} ctx base)
        cfg {:anti-dwell-weight 0.5 :anti-dwell-scale 0.25 :settle-weight 0.25}
        opts (hr/decision-efe-opts cfg ctx base)]
    (is (= base plain))
    (is (approx= 0.5 (double (:anti-dwell-weight opts))))
    (is (approx= 0.25 (double (:anti-dwell-scale opts))))
    (is (approx= 0.25 (double (:settle-weight opts))))
    (is (approx= 0.9 (double (:anti-dwell-drive opts))))))

(defn- drive-df [velocity]
  {:total-drive 1.0
   :needs {:health {:drive 1.0 :floor-proximity 0.0 :urgency 0.0
                    :velocity velocity}}})

(deftest escape-drive-floor-attenuation-and-topdown-persistence
  (let [base-opts {:precision-raw 2.0 :total-drive 1.0
                   :drive-features (drive-df 0.0)}
        base-att (goals/attenuate-top-down-precision base-opts)
        stay-att (goals/attenuate-top-down-precision
                  (assoc base-opts :option-kind :stay
                         :escape-drive-floor 0.5))
        reach-att (goals/attenuate-top-down-precision
                   (assoc base-opts :option-kind :reach
                          :escape-drive-floor 0.5))
        recover-att (goals/attenuate-top-down-precision
                     (assoc base-opts :option-kind :reach
                            :escape-drive-floor 0.5
                            :drive-features (drive-df 0.5)))
        crash-att (goals/attenuate-top-down-precision
                   (assoc base-opts :option-kind :reach
                          :escape-drive-floor 0.5
                          :drive-features (drive-df -0.5)))
        surprise-att (goals/attenuate-top-down-precision
                      (assoc base-opts :option-kind :reach
                             :escape-drive-floor 0.5 :surprise 5.0))
        floor-att (goals/attenuate-top-down-precision
                   (assoc base-opts :option-kind :reach
                          :escape-drive-floor 0.5 :floor-proximity 1.0))
        urgency-att (goals/attenuate-top-down-precision
                     (assoc base-opts :option-kind :reach
                            :escape-drive-floor 0.5 :urgency 5.0))
        oriented-df {:total-drive 1.0
                     :needs {:health {:drive 1.0 :floor-proximity 0.0
                                      :urgency 0.0 :velocity 0.5
                                      :recovery-velocity -0.5}}}
        worsen-att (goals/attenuate-top-down-precision
                    (assoc base-opts :option-kind :reach
                           :escape-drive-floor 0.5
                           :drive-features oriented-df))]
    (is (approx= 0.0 (double (:precision base-att))))
    (is (= base-att stay-att)
        "escape floor does not change default stay attenuation")
    (is (approx= 0.5 (double (:gate reach-att))))
    (is (approx= 1.0 (double (:precision reach-att))))
    (is (approx= 0.5 (double (:escape-floor (:components reach-att)))))
    (is (< (double (:gate recover-att)) (double (:gate crash-att)))
        "positive signed velocity (drive falling) fades escape floor")
    (is (> (double (:gate recover-att)) 0.0))
    (is (approx= 0.5 (double (:gate crash-att))))
    (is (approx= 0.5 (double (:gate crash-att)))
        "negative velocity is unresolved, not treated as recovery")
    (is (< (double (:gate surprise-att)) 0.05)
        "escape floor cannot bypass surprise veto")
    (is (approx= 0.0 (double (:gate floor-att)))
        "escape floor cannot bypass floor-proximity veto")
    (is (approx= 0.0 (double (:precision floor-att))))
    (is (approx= 0.0 (double (:gate urgency-att)))
        "escape floor cannot bypass urgency veto")
    (is (approx= 0.5 (double (:gate worsen-att)))
        "oriented worsening recovery-velocity keeps full escape floor")
    (is (thrown? Exception
                 (goals/attenuate-top-down-precision
                  (assoc base-opts :escape-drive-floor -0.1))))
    (is (thrown? Exception
                 (goals/attenuate-top-down-precision
                  (assoc base-opts :escape-drive-floor 1.5))))
    (is (thrown? Exception
                 (h/check-config
                  (h/merge-config {:top-down {:escape-drive-floor 1.2}})))
        "top-down escape floor validated")
    (is (h/check-config
         (h/merge-config {:top-down {:escape-drive-floor 0.5}})))))

(defn- h-registry []
  (reduce (fn [r id] (first (grounding/ensure-state r id)))
          (grounding/make-state-registry {:max-active 8})
          [:a :b]))

(defn- h-partition []
  (let [A [:basin :a] B [:basin :b]]
    {:schema-version 1 :type :partition
     :micro->basin {:a A :b B}
     :basin->micros {A [:a] B [:b]}
     :basins {A {:id A :members [:a] :size 1 :confidence 1.0}
              B {:id B :members [:b] :size 1 :confidence 1.0}}
     :adjacency {A #{B} B #{A}}
     :portals {[A B] {:a 1.0}}
     :metrics {:n-micro 2 :n-basins 2 :micro-diameter 1 :basin-diameter 1
               :internal-dwell-ratio 0.9 :boundary-flux 0.1
               :spectral-gap 0.2 :timescale-separation 2.0}
     :status :partition :canonical-order (canon/sort-canonical [:a :b])}))

(defn- h-attached [td-cfg]
  (let [cfg (merge {:max-basins 8 :min-basin-size 1 :min-clusters 2
                    :max-clusters 2 :min-timescale-separation 1.2
                    :min-dwell-ratio 0.75 :max-boundary-flux 0.25
                    :min-edge-count 1.0 :consolidation-interval 100
                    :min-evidence-observations 100}
                   (when td-cfg {:top-down td-cfg}))
        coord (h/make-coordinator
               {:config cfg
                :outcome-schema (h-schema)
                :registry (h-registry)
                :actions 2})]
    (h/attach-partition coord (h-partition))))

(defn- h-step-data [prev next df]
  {:prev-state-id prev :next-state-id next :reward 0.0
   :need-deltas {} :events [] :action 0
   :drive-features df :uncertainty 0.0
   :preferences [0.0 0.0 0.0]})

(deftest hierarchy-topdown-escape-floor-persists-option-kind
  (let [df (drive-df 0.0)
        default-c (h-attached nil)
        c0 (h-attached {:escape-drive-floor 0.5})
        default1 (h/step default-c (h-step-data :a :a df))
        c1 (h/step c0 (h-step-data :a :a df))
        c2 (h/step c1 (h-step-data :a :a df))
        raw1 (double (get-in c1 [:top-down :precision-raw]))
        raw2 (double (get-in c2 [:top-down :precision-raw]))
        proj (planner/project-for-level
              (:top-down c1)
              {:cfg (:config c1) :drive-features df :uncertainty 0.0
               :state-index-fn
               (fn [m] (grounding/state-index
                        (get-in c1 [:levels 0 :registry]) m))})
        healthy-c (h/step c2 (h-step-data :a :a
                                          {:total-drive 0.0 :needs {}}))]
    (is (= :reach (get-in c1 [:top-down :kind]))
        "projected top-down map stores option kind")
    (is (= :reach (get-in c2 [:top-down :kind]))
        "refresh keeps option kind")
    (is (approx= 0.0 (double (get-in default1 [:top-down :precision-effective])))
        "default high-drive reach top-down is crushed")
    (is (pos? raw1))
    (is (approx= (* 0.5 raw1)
                 (double (get-in c1 [:top-down :precision-effective])))
        "escape floor keeps reach projection precision under high drive")
    (is (approx= (* 0.5 raw2)
                 (double (get-in c2 [:top-down :precision-effective])))
        "refresh does not re-crush reach option")
    (is (some? proj))
    (is (approx= 0.5
                 (/ (double (:state-prior-precision proj))
                    raw1))
        "project-for-level applies persisted kind floor")
    (is (approx= raw1
                 (double (get-in healthy-c [:top-down :precision-effective])))
        "healthy local drive restores full precision")))
