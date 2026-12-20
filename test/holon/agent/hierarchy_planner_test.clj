(ns holon.agent.hierarchy-planner-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.efe :as efe]
            [holon.agent.grounding :as grounding]
            [holon.agent.hierarchy :as h]
            [holon.agent.hierarchy-levels :as levels]
            [holon.agent.hierarchy-planner :as planner]
            [holon.agent.semimarkov :as sm]
            [holon.canonical :as canon]))

(defn- approx= [a b]
  (< (Math/abs (- (double a) (double b))) 1.0e-7))

(defn- outcome-schema []
  (grounding/make-outcome-schema
   [{:id :health :setpoint 1.0 :range [0.5 1.0] :weight 1.0
     :exponent 1.0 :floor 0.1}] []))

(defn- singleton-partition [micros basin-ids adjacency]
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

(def A [:basin :a])
(def B [:basin :b])
(def C [:basin :c])

(defn- three-basin-partition []
  (singleton-partition
   [:a :b :c] [A B C]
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

(defn- make-level [cfg]
  (let [cfg' (base-cfg cfg)
        lvl (levels/make-relational-level
             1 (three-basin-partition)
             {:config cfg'
              :outcome-schema (outcome-schema)})]
    (assoc lvl :config cfg' :current (assoc (:current lvl) :basin A))))

(defn- obs-n [model state oid next outcome n tau]
  (reduce (fn [m _] (sm/observe-option m state oid next outcome tau))
          model (range (long n))))

(defn- seed [level f]
  (update level :semimarkov f))

(defn- seed-multihop [level]
  (seed level
        (fn [m]
          (let [stayA (sm/stay-option-id A)
                stayB (sm/stay-option-id B)
                stayC (sm/stay-option-id C)
                rAB (sm/reach-option-id A B)
                rBC (sm/reach-option-id B C)]
            (-> m
                (obs-n A stayA A 0 20 1)
                (obs-n A rAB B 0 20 1)
                (obs-n B stayB B 0 20 1)
                (obs-n B rBC C 1 20 1)
                (obs-n C stayC C 2 20 1)
                (obs-n C (sm/reach-option-id C B) B 1 20 1))))))

(defn- ctx [prefs extra]
  (merge {:preferences prefs
          :drive-features {:needs {} :total-drive 0.0}
          :uncertainty 0.0}
         extra))

(deftest planner-multihop-planning-uses-actual-continuation-options
  (let [level (seed-multihop (make-level {:level-horizon 3}))
        res (planner/select-option level (ctx [0.0 0.0 4.0] {}) (:config level))
        rAB (sm/reach-option-id A B)
        oids (planner/available-option-ids level A)
        chosen-idx (long (get-in res [:efe :chosen]))
        cand (get-in res [:efe :candidate-scores chosen-idx])
        trace (:trace cand)
        model (:semimarkov level)]
    (is (= rAB (:option res)))
    (is (= rAB (nth oids chosen-idx)))
    (is (= :reach (:kind res)))
    (is (= B (:target res)))
    (is (= rAB (:option cand)))
    (is (= 3 (long (:rollout-depth cand))))
    (is (= [A B C] (mapv :state-id trace))
        "depth-3 trace visits the preferred-outcome basin through local options")
    (is (= [(sm/reach-option-id A B)
            (sm/reach-option-id B C)
            (sm/stay-option-id C)]
           (mapv :option trace)))
    (is (= [A B C] (:state-sequence cand)))
    (is (= [(sm/reach-option-id A B)
            (sm/reach-option-id B C)
            (sm/stay-option-id C)]
           (:option-sequence cand)))
    (doseq [[step state-id] (map vector trace [A B C])]
      (is (contains? (set (planner/available-option-ids level state-id))
                     (:option step))
          "every continuation step uses an option available in its basin"))
    (is (> (double (get-in trace [0 :terms :pragmatic-cost])) 3.8)
        "root immediate outcome remains unpreferred")
    (is (< (double (get-in trace [2 :terms :pragmatic-cost]))
           (double (get-in trace [0 :terms :pragmatic-cost])))
        "continuation reaches the preferred outcome basin")
    (is (contains? cand :terms))
    (is (contains? cand :step-terms))
    (is (= 3 (count (:step-terms cand))))))

(deftest planner-multihop-prefers-shorter-horizon-blindness-fixed
  (testing "horizon 2 cannot see three-step reward, horizon 3 can"
    (let [level2 (seed-multihop (make-level {:level-horizon 2}))
          res2 (planner/select-option level2 (ctx [0.0 0.0 4.0] {})
                                      (:config level2))
          level3 (seed-multihop (make-level {:level-horizon 3}))
          res3 (planner/select-option level3 (ctx [0.0 0.0 4.0] {})
                                      (:config level3))]
      (is (= 2 (count (get-in res2 [:efe :candidate-scores
                                     (get-in res2 [:efe :chosen])
                                     :trace]))))
      (is (= (sm/reach-option-id A B) (:option res3)))
      (is (not= (:option res2) (:option res3))
          "multi-hop value changes selection only when horizon reaches it"))))

(deftest planner-continuation-novelty-reflects-actual-destination-counts
  (let [rAB (sm/reach-option-id A B)
        stayB (sm/stay-option-id B)
        rBC (sm/reach-option-id B C)
        ;; B stayB heavily observed with preferred outcome -> low novelty
        level-vis (-> (make-level {:level-horizon 2})
                      (seed (fn [m]
                              (-> m
                                  (obs-n A (sm/stay-option-id A) A 0 10 1)
                                  (obs-n A rAB B 0 10 1)
                                  (obs-n B stayB B 2 100 1)
                                  (obs-n B rBC C 1 1 1)
                                  (obs-n C (sm/stay-option-id C) C 0 1 1)))))
        res-vis (planner/select-option level-vis (ctx [0.0 0.0 4.0] {})
                                       (:config level-vis))
        cand-vis (get-in res-vis [:efe :candidate-scores
                                  (get-in res-vis [:efe :chosen])])
        step-b (get-in cand-vis [:trace 1])
        nov-vis (double (get-in step-b [:terms :parameter-novelty]))
        ;; B stayB observed bad outcome; unvisited B reachC chosen for high
        ;; novelty/prior; its novelty must be clearly higher
        level-unv (-> (make-level {:level-horizon 2})
                      (seed (fn [m]
                              (-> m
                                  (obs-n A (sm/stay-option-id A) A 0 10 1)
                                  (obs-n A rAB B 0 10 1)
                                  (obs-n B stayB B 0 100 1)
                                  (obs-n C (sm/stay-option-id C) C 2 10 1)
                                  (obs-n C (sm/reach-option-id C B) B 1 10 1)))))
        ;; Option rBC exists from adjacency but has zero observed rows.
        res-unv (planner/select-option level-unv (ctx [0.0 0.0 4.0] {})
                                       (:config level-unv))
        cand-unv (get-in res-unv [:efe :candidate-scores
                                  (get-in res-unv [:efe :chosen])])
        step-b2 (get-in cand-unv [:trace 1])
        nov-unv (double (get-in step-b2 [:terms :parameter-novelty]))]
    (is (= B (:state-id step-b)))
    (is (= stayB (:option step-b)))
    (is (< nov-vis 0.15) "visited destination basin novelty is small")
    (is (= B (:state-id step-b2)))
    (is (= rBC (:option step-b2))
        "continuation may choose an unvisited option available in B")
    (is (> nov-unv (+ nov-vis 0.2))
        "unvisited continuation option keeps high parameter novelty")))

(deftest planner-continuation-uses-actual-duration-node
  (let [rAB (sm/reach-option-id A B)
        rBC (sm/reach-option-id B C)
        stayB (sm/stay-option-id B)
        level (-> (make-level {:level-horizon 2})
                  (seed (fn [m]
                          (-> m
                              (obs-n A (sm/stay-option-id A) A 0 10 1)
                              (obs-n A rAB B 0 10 1)
                              (obs-n B stayB B 0 10 1)
                              ;; long B->C duration tau 5 observed many times
                              (obs-n B rBC C 2 10 5)
                              (obs-n C (sm/stay-option-id C) C 2 10 1)))))
        res (planner/select-option level (ctx [0.0 0.0 4.0] {})
                                   (:config level))
        cand (get-in res [:efe :candidate-scores
                          (get-in res [:efe :chosen])])
        step-b (get-in cand [:trace 1])
        node (sm/duration-node (:semimarkov level) B rBC)
        expected (sm/duration-predictive-mean node)]
    (is (= B (:state-id step-b)))
    (is (= rBC (:option step-b)))
    (is (approx= expected (get-in step-b [:terms :expected-duration])))
    (is (> (double (get-in step-b [:terms :expected-duration])) 4.0)
        "continuation duration is not the default prior mean")
    (is (approx= (sm/duration-discount node 0.9 :expected)
                 (get-in step-b [:terms :duration-discount])))))

(deftest planner-option-action-model-is-state-dependent-and-sparse
  (let [level (seed-multihop (make-level {:level-horizon 3}))
        model (planner/option-action-model level A
                                          (planner/available-option-ids level A))
        row-bc (get-in model [:option-rows [B (sm/reach-option-id B C)]])
        row-ab (get-in model [:option-rows [A (sm/reach-option-id A B)]])]
    (is (= :hierarchy-option-planning-model (:type model)))
    (is (= 3 (:states model)))
    (is (= [A B C] (:basins model)))
    (is (= (planner/available-option-ids level A) (:root-options model)))
    (is (= A (:root-basin model)))
    (is (= 20.0 (get-in row-ab [:transition-counts 1]))
        "A reach B stores real transition count to basin B")
    (is (= 20.0 (get-in row-bc [:transition-counts 2]))
        "continuation B reach C stores real count to basin C")
    (is (= 20.0 (get-in row-bc [:outcome-counts 1]))
        "continuation basin outcome counts are not zeroed")
    (is (pos? (long (get-in row-bc [:duration :observations]))))
    (is (= (set (keys (:state-options model))) #{A B C})
        "all basins expose their own local options")))

(deftest planner-single-basin-horizon-parity-with-efe
  (let [part (singleton-partition [:a] [A] {})
        cfg (base-cfg {:level-horizon 2})
        lvl (levels/make-relational-level
             1 part {:config cfg :outcome-schema (outcome-schema)})
        lvl (assoc lvl :config cfg :current (assoc (:current lvl) :basin A))
        lvl (seed lvl (fn [m]
                        (obs-n m A (sm/stay-option-id A) A 2 10 2)))
        res (planner/select-option lvl (ctx [0.0 0.0 4.0] {}) cfg)
        m (:semimarkov lvl)
        node (sm/duration-node m A (sm/stay-option-id A))
        am {:schema-version 1 :type :action-model :actions 1 :states 1
            :outcomes 3 :prior 1.0 :forget 1.0
            :transition-counts [10.0]
            :outcome-counts [0.0 0.0 10.0]
            :observations 10}
        eref (efe/rollout
              am {:state 0 :preferences [0.0 0.0 4.0]
                  :horizon 2 :gamma 0.9 :beam-width 4
                  :action-durations {0 node}
                  :duration-discount-mode :expected
                  :duration-cost-mode :mean
                  :intrinsic-bonus {0 0.0}})
        r (get-in res [:efe :candidate-scores 0])
        er (get-in eref [:candidate-scores 0])]
    (is (= (:chosen eref) (get-in res [:efe :chosen])))
    (is (= (:option res) (sm/stay-option-id A)))
    (is (approx= (:efe er) (:efe r)))
    (is (approx= (:margin eref) (get-in res [:efe :margin])))
    (is (approx= (:uncertainty eref) (get-in res [:efe :uncertainty])))
    (is (approx= (get-in er [:terms :total-efe])
                 (get-in r [:terms :total-efe])))
    (is (approx= (get-in er [:terms :parameter-novelty])
                 (get-in r [:terms :parameter-novelty])))
    (is (approx= (get-in er [:terms :duration-discount])
                 (get-in r [:terms :duration-discount])))))
