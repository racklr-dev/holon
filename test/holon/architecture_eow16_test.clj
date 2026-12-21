(ns holon.architecture-eow16-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.efe :as efe]
            [holon.agent.grounding :as grounding]
            [holon.agent.hierarchy :as h]
            [holon.agent.hierarchy-levels :as levels]
            [holon.agent.hierarchy-planner :as planner]
            [holon.agent.semimarkov :as sm]
            [holon.canonical :as canon]
            [holon.columns.temporal-memory :as tm]
            [holon.region.belief :as belief]
            [holon.region.ids :as ids]
            [holon.region.state :as st]
            [holon.telemetry :as tel]))

(defn- approx= [a b]
  (< (Math/abs (- (double a) (double b))) 1.0e-7))

(defn- e16-efe-model [outcomes]
  (let [A (count outcomes)]
    (-> (belief/make-action-model
         {:actions A :states 1 :outcomes 2 :prior 0.0001 :forget 1.0})
        (assoc :transition-counts (vec (repeat A 1000.0)))
        (assoc :outcome-counts
               (vec (for [row outcomes o (range 2)]
                      (* 1000.0 (double (nth row o))))))
        (assoc :observations (* 1000 A)))))

(deftest efe-margin-uses-best-vs-second-not-max-minus-min
  (let [m (e16-efe-model [[0 1] [0 1] [1 0]])
        sel (efe/rollout m {:state 0 :preferences [0.0 2.0] :horizon 2
                            :gamma 0.5 :costs [0.0 0.0 0.0]})
        top-efes (mapv #(get-in sel [:candidate-scores % :efe]) [0 1])
        third (get-in sel [:candidate-scores 2 :efe])]
    (is (approx= (nth top-efes 0) (nth top-efes 1)))
    (is (> (double third) (double (nth top-efes 0))))
    (is (approx= 0.0 (double (:margin sel)))
        "two tied best candidates produce a zero score margin"))
  (testing "single candidate margin is deterministically zero"
    (let [m (e16-efe-model [[0 1]])]
      (is (approx= 0.0 (double (:margin
                                (efe/rollout m {:state 0
                                                :preferences [0.0 2.0]
                                                :horizon 2 :gamma 0.5}))))))))

(defn- e16-outcome-schema []
  (grounding/make-outcome-schema
   [{:id :energy :setpoint 1.0 :range [0.5 1.0] :weight 1.0
     :exponent 1.0 :floor 0.1}] []))

(defn- e16-partition [micros basin-ids adjacency]
  (let [m2b (zipmap micros basin-ids)
        b2m (into {} (for [[m b] m2b] [b [m]]))
        basins (into {} (for [b basin-ids]
                          [b {:id b :members (get b2m b)
                              :size 1 :confidence 1.0}]))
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
     :canonical-order (canon/sort-canonical micros)}))

(defn- e16-obs-n [model state oid next outcome n]
  (reduce (fn [m _] (sm/observe-option m state oid next outcome 1))
          model (range (long n))))

(deftest hierarchy-option-margin-uses-best-vs-second
  (let [A [:basin :a] B [:basin :b] C [:basin :c]
        part (e16-partition [:a :b :c] [A B C]
                            {A #{B C} B #{A} C #{A}})
        cfg (h/merge-config {:max-degree 8 :forget 1.0 :prior 1.0
                             :level-horizon 2 :level-gamma 0.5
                             :level-beam-width 4 :option-exploration-weight 0.0})
        lvl0 (levels/make-relational-level
              1 part {:config cfg :outcome-schema (e16-outcome-schema)})
        lvl1 (assoc lvl0 :config cfg :current
                    (assoc (:current lvl0) :basin A))
        stay-a (sm/stay-option-id A)
        stay-b (sm/stay-option-id B)
        stay-c (sm/stay-option-id C)
        r-ab (sm/reach-option-id A B)
        r-ac (sm/reach-option-id A C)
        model (-> (:semimarkov lvl1)
                  (e16-obs-n A stay-a A 0 20)
                  (e16-obs-n A r-ab B 2 20)
                  (e16-obs-n A r-ac C 2 20)
                  (e16-obs-n B stay-b B 2 20)
                  (e16-obs-n C stay-c C 2 20))
        lvl (assoc lvl1 :semimarkov model
                        :options (planner/option-records model))
        res (planner/select-option
             lvl {:preferences [0.0 0.0 4.0]
                  :drive-features {:needs {} :total-drive 0.0}
                  :uncertainty 0.0}
             cfg)
        cands (:candidate-scores (:efe res))
        efes (mapv #(double (get-in cands [% :efe])) (sort (keys cands)))]
    (is (>= (count efes) 3))
    (is (approx= (nth efes 1) (nth efes 2)))
    (is (< (double (:margin res)) 1.0e-7)
        "tied best options do not inflate margin with a distant third option")))

(deftest temporal-memory-snapshot-reports-segment-cap
  (let [tm (tm/sequence-memory
            {:column-count 2 :cells-per-column 2 :max-segments-per-cell 1
             :max-synapses-per-segment 8 :seed 21})
        snap (tel/temporal-memory-snapshot tm)]
    (doseq [side [:basal :apical]]
      (let [conn (get-in snap [:connections side])]
        (is (true? (:segment-cap-bounded? conn)))
        (is (= 1 (get-in conn [:segments :per-cell :max-segments-per-cell])))
        (is (number? (get-in conn [:segments :per-cell :saturated]))))
      (testing "synapse cap remains reported"
        (is (true? (get-in snap [:connections side :synapse-cap-bounded?])))
        (is (= 8 (get-in snap [:connections side
                               :segments :max-synapses-per-segment])))))))

(deftest phase-channels-fast-slow-decision-evidence-parity
  (let [bin {:channel-id :p :type :binary :K 2
             :prior {:alpha 1.0 :beta 1.0}
             :support-bins [{:outcome 0} {:outcome 1}]}
        c0 (ids/col-id 0)
        c1 (ids/col-id 1)
        r0 (ids/region-id 0)
        r1 (ids/region-id 1)
        s0 (st/make-state
            {:seed 31 :belief-forget 1.0 :belief-shock-discount 1.0
             :initial-columns [{:id c0 :atom :a0} {:id c1 :atom :a1}]
             :initial-regions
             [{:id r0 :members [c0] :channels {:p bin}}
              {:id r1 :members [c1] :channels {:p bin}}]})
        ev {:observations [{:entity-id c0 :features [0]}]
            :channels {:p 1}}
        [s1 ctx1] (st/phase-prepare s0 ev)
        [fast fast-ctx] (st/phase-channels s1 ctx1)
        slow-fn (var-get (resolve 'holon.region.state/phase-channels-slow))
        [slow slow-ctx] (slow-fn s1 ctx1)
        fast-ev (:decision-evidence fast-ctx)
        slow-ev (:decision-evidence slow-ctx)]
    (is (= fast-ev slow-ev)
        "fast scalar path records the same per-region decision evidence as slow")
    (is (contains? fast-ev r0))
    (is (not (contains? fast-ev r1))
        "both paths restrict scalar evidence to active regions")
    (doseq [r [r0 r1]]
      (is (= (get-in fast [:regions r :channels :p])
             (get-in slow [:regions r :channels :p]))))))
