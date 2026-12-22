(ns holon.agent.unified-factored-core-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.grounding :as grounding]
            [holon.agent.hierarchy :as h]
            [holon.agent.hierarchy-levels :as levels]
            [holon.agent.hierarchy-planner :as planner]
            [holon.agent.hierarchy-runtime :as hruntime]
            [holon.agent.semimarkov :as sm]
            [holon.region.belief :as belief]
            [holon.sensorimotor :as sens]
            [holon.sensorimotor.runtime :as rt]
            [holon.sensorimotor.runtime-test]))

(defn- approx? [a b tol]
  (< (Math/abs (- (double a) (double b))) (double tol)))

(defn- need [id]
  {:id id :setpoint 1.0 :range [0.5 1.0] :weight 1.0
   :exponent 1.0 :floor 0.1})

(defn- factored-schema []
  (grounding/make-outcome-schema
   [(need :health) (need :ammo)] [:hit :kill]
   {:factored? true :threshold 0.05}))

(defn- singleton-partition [micros basin-ids adjacency]
  (let [m2b (zipmap micros basin-ids)
        b2m (into {} (for [[m b] m2b] [b [m]]))
        basins (into {} (for [b basin-ids]
                          [b {:id b :members (get b2m b) :size 1
                              :confidence 1.0}]))
        adj (into {} (for [b basin-ids] [b (set (get adjacency b #{}))]))]
    {:schema-version 1 :type :partition
     :micro->basin m2b :basin->micros b2m :basins basins
     :adjacency adj :portals {}
     :metrics {:n-micro (count micros) :n-basins (count basin-ids)
               :micro-diameter (dec (count micros))
               :basin-diameter (dec (count basin-ids))
               :internal-dwell-ratio 0.9 :boundary-flux 0.1
               :spectral-gap 0.2 :timescale-separation 2.0}
     :status :partition
     :canonical-order (vec micros)}))

(def A [:basin :a])
(def B [:basin :b])
(def C [:basin :c])

(defn- three-basin-partition []
  (singleton-partition [:a :b :c] [A B C]
                       {A #{B} B #{C} C #{B}}))

(defn- base-cfg [overrides]
  (h/merge-config
   (merge {:max-degree 8 :forget 1.0 :prior 1.0
           :level-horizon 3 :level-gamma 0.9 :level-beam-width 4
           :duration-discount-mode :expected
           :duration-cost-mode :mean
           :option-exploration-weight 0.0
           :top-down {:base-precision 1.0 :target-weight 1.0
                      :portal-weight 0.5 :critical-drive 0.75
                      :floor-cap 1.0 :urgency-scale 1.0
                      :surprise-scale 1.0 :margin-scale 1.0
                      :confidence-mode :margin-visits}}
          overrides)))

(defn- factored-outcome [health ammo hit kill]
  {:need/health health :need/ammo ammo :event/hit hit :event/kill kill})

(defn- observe-n [model state oid next outcome n]
  (reduce (fn [m _] (sm/observe-option m state oid next outcome 1))
          model (range (long n))))

(deftest factored-semimarkov-model-updates-and-roundtrip
  (let [schema (factored-schema)
        m0 (-> (sm/make-model {:outcome-schema schema :states [:a :b]
                               :prior 1.0 :forget 0.5 :max-degree 4})
               (sm/set-local-options :a [:a :b]))
        o1 (factored-outcome 2 0 1 0)
        o2 (factored-outcome 0 2 0 1)
        m1 (sm/observe-option m0 :a (sm/stay-option-id :a) :a o1 1)
        m2 (sm/observe-option m1 :a (sm/stay-option-id :a) :b o2 1)
        probs (sm/outcome-probs m2 :a (sm/stay-option-id :a))]
    (is (sm/factored? m0))
    (is (= :factored (:mode m0)))
    (is (not (contains? m0 :outcomes)))
    (is (= [:need/health :need/ammo :event/hit :event/kill]
           (mapv :id (:modalities m0))))
    (is (map? probs))
    (is (= #{:need/health :need/ammo :event/hit :event/kill}
           (set (keys probs))))
    (is (every? #(approx? 1.0 (reduce + 0.0 %) 1e-9) (vals probs)))
    (is (= 3 (count (get probs :need/health))))
    (is (approx? (/ 1.5 4.5) (nth (get probs :need/health) 2) 1e-9))
    (is (= m2 (edn/read-string (pr-str m2))))
    (is (= m2 (sm/validate-model (edn/read-string (pr-str m2)))))
    (testing "update-outcome and forgetting update every modality"
      (let [m3 (sm/update-outcome m2 :a (sm/stay-option-id :a)
                                  (factored-outcome 1 1 1 1))
            m4 (sm/forget-row m3 :a (sm/stay-option-id :a) 0.5)
            p4 (sm/outcome-probs m4 :a (sm/stay-option-id :a))]
        (is (approx? 1.0 (reduce + 0.0 (get p4 :event/hit)) 1e-9))
        (is (every? number? (mapcat identity (vals p4))))
        (is (= m4 (sm/validate-model (edn/read-string (pr-str m4)))))))
    (testing "invalid modality outcomes reject cleanly"
      (is (thrown? Exception
                   (sm/observe-option m0 :a (sm/stay-option-id :a) :a
                                      (dissoc o1 :event/hit) 1)))
      (is (thrown? Exception
                   (sm/observe-option m0 :a (sm/stay-option-id :a) :a
                                      (assoc o1 :event/hit 9) 1))))
    (testing "factored models merge additively"
      (let [m5 (sm/merge-models m1 m2)]
        (is (= :factored (:mode m5)))
        (is (= (:modalities m0) (:modalities m5)))
        (is (= m5 (sm/validate-model m5)))))))

(defn- seeded-factored-level [schema cfg]
  (let [lvl0 (levels/make-relational-level
              1 (three-basin-partition)
              {:config cfg :outcome-schema schema})
        lvl (assoc lvl0 :config cfg
                   :current (assoc (:current lvl0) :basin A))
        o-good (factored-outcome 2 2 1 1)
        o-bad (factored-outcome 0 0 0 0)
        model (:semimarkov lvl)]
    (assoc lvl :semimarkov
           (-> model
               (observe-n A (sm/stay-option-id A) A o-bad 10)
               (observe-n A (sm/reach-option-id A B) B o-bad 10)
               (observe-n B (sm/stay-option-id B) B o-bad 10)
               (observe-n B (sm/reach-option-id B C) C o-good 10)
               (observe-n C (sm/stay-option-id C) C o-good 10)
               (observe-n C (sm/reach-option-id C B) B o-bad 10)))))

(def ^:private good-prefs
  {:need/health [-6.0 0.0 6.0]
   :need/ammo [-6.0 0.0 6.0]
   :event/hit [-4.0 0.0]
   :event/kill [-4.0 0.0]})

(def ^:private flipped-prefs
  {:need/health [6.0 0.0 -6.0]
   :need/ammo [6.0 0.0 -6.0]
   :event/hit [0.0 -4.0]
   :event/kill [0.0 -4.0]})

(deftest factored-hierarchy-planner-uses-modality-preferences-and-depths
  (let [schema (factored-schema)
        cfg (base-cfg {})
        lvl (seeded-factored-level schema cfg)
        ctx {:preferences good-prefs
             :drive-features {:needs {} :total-drive 0.0}
             :uncertainty 0.0}
        res (planner/select-option lvl ctx cfg)
        rAB (sm/reach-option-id A B)
        chosen (get-in res [:efe :candidate-scores
                            (get-in res [:efe :chosen])])]
    (is (= rAB (:option res))
        "factored preferences plan toward the preferred-outcome basin")
    (is (= 3 (long (:rollout-depth chosen))))
    (is (map? (get-in chosen [:terms :modality-terms])))
    (is (contains? (get-in chosen [:terms :modality-terms]) :need/health))
    (testing "dynamic per-depth preference providers reach hierarchy rollouts"
      (let [depths (atom #{})
            prefs-fn (fn [ectx]
                       (swap! depths conj (:depth ectx))
                       (if (< (long (:depth ectx)) 2)
                         good-prefs flipped-prefs))
            res2 (planner/select-option
                  lvl (assoc ctx :preferences-fn prefs-fn) cfg)]
        (is (seq @depths))
        (is (some #(>= (long %) 2) @depths)
            "continuation depths reach the dynamic provider")
        (is (map? (:efe res2)))
        (is (not= (:opts res2) rAB)
            "flipping deep preferences changes the planned option")))))

(deftest factored-hierarchy-runtime-end-to-end
  (let [schema (factored-schema)
        base ((var-get
               (resolve 'holon.sensorimotor.runtime-test/synthetic-opts)))
        need-specs [(need :health) (need :ammo)]
        env-step (:step (:env base))
        env (-> (:env base)
                (update :observe
                        (fn [f]
                          (fn [e]
                            (assoc (f e)
                                   :state-id (long (:state e 0))
                                   :need-values {:health 0.6 :ammo 0.6}))))
                (assoc :step
                       (fn [e action-ctx]
                         (let [r (env-step e action-ctx)]
                           (assoc r :events #{:hit}
                                  :state-id (long (get-in r [:env :state] 0))
                                  :need-deltas {:health 0.1 :ammo 0.1}
                                  :need-values {:health 0.9 :ammo 0.9}
                                  :next-need-values {:health 0.9 :ammo 0.9})))))
        am (belief/make-action-model
            {:actions 2 :states 2 :outcome-schema schema
             :prior 1.0 :forget 1.0})
        am (assoc am :observations 40)
        opts (-> base
                 (assoc :env env)
                 (assoc-in [:config :needs] need-specs)
                 (assoc-in [:config :hierarchy]
                           {:enabled? true :max-levels 2 :min-basin-size 1
                            :max-basins 4 :min-clusters 2 :max-clusters 2
                            :min-timescale-separation 1.0
                            :min-dwell-ratio 0.3 :max-boundary-flux 0.8
                            :consolidation-interval 2
                            :min-evidence-observations 1
                            :partition-hysteresis {:cadences 1 :min-overlap 0.5}
                            :level-horizon 2})
                 (assoc-in [:config :grounding]
                           {:max-active 4 :threshold 0.05
                            :outcome-schema schema
                            :factored? true
                            :state-fn (fn [ctx]
                                        (get-in ctx [:env-observation :state-id]))
                            :next-state-fn (fn [ctx]
                                             (get-in ctx [:env-result :env
                                                          :state-id]))})
                 (assoc-in [:initial :regions :action-model] am))
        r1 (rt/step (rt/make-runtime opts))
        l0 (get-in r1 [:hierarchy :levels 0 :semimarkov])
        outcome (get-in r1 [:grounding :last-grounded :outcome])]
    (is (map? outcome))
    (is (contains? outcome :need/health))
    (is (= :factored (:mode l0)))
    (is (= outcome (levels/encode-outcome
                    (get-in r1 [:hierarchy :levels 0])
                    {:need-deltas {:health 0.1 :ammo 0.1}
                     :events [:hit]})))
    (is (= 2 (count (get-in r1 [:hierarchy :levels 0 :options]))))
    (is (sens/validate-state
         (dissoc r1 :holon.sensorimotor.runtime/config
                 :holon.sensorimotor.runtime/collaborators)))
    (testing "hierarchy runtime wiring exposes the unified factored chain"
      (let [coord (get-in r1 [:hierarchy])
            prefs (hruntime/prefs-for
                   coord
                   {:config {:needs need-specs
                             :grounding {:beta 1.0}}
                    :grounding {:outcome-schema schema}
                    :next-need-values {:health 0.6 :ammo 0.6}})]
        (is (map? prefs))
        (is (= #{:need/health :need/ammo :event/hit :event/kill}
               (set (keys prefs))))))))

(deftest runtime-wires-per-depth-preferences-into-rollouts
  (let [base ((var-get
               (resolve 'holon.sensorimotor.runtime-test/synthetic-opts)))
        seen (atom #{})
        prefs-fn (fn [ctx]
                   (let [d (long (or (:depth ctx) 0))]
                     (swap! seen conj d)
                     (if (< d 1) [0.0 2.0] [2.0 0.0])))
        opts (assoc-in base [:config :preferences-fn] prefs-fn)
        r1 (rt/step (rt/make-runtime opts))]
    (is (some? r1))
    (is (contains? @seen 0))
    (is (some #(>= (long %) 1) @seen)
        "EFE continuation depth reaches runtime preference provider")
    (is (= :log-linear (get-in r1 [:decision :selection :combination-mode])))))

(deftest factored-schema-now-accepted-by-hierarchy-and-semimarkov
  (let [schema (factored-schema)
        reg (grounding/make-state-registry {:max-active 4})
        am (belief/make-action-model
            {:actions 2 :states 2 :outcome-schema schema
             :prior 1.0 :forget 1.0})]
    (is (sm/factored? (sm/make-model {:outcome-schema schema})))
    (is (levels/level0 {:outcome-schema schema :registry reg :actions 2} {}))
    (is (h/make-coordinator
         {:config {:enabled? true :max-levels 2}
          :outcome-schema schema :registry reg :actions 2
          :action-model am}))))
