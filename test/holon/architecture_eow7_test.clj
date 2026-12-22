(ns holon.architecture-eow7-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.goals :as goals]
            [holon.agent.grounding :as grounding]
            [holon.agent.hierarchy :as h]
            [holon.agent.hierarchy-planner :as planner]
            [holon.agent.metastable :as metastable]
            [holon.agent.semimarkov :as sm]
            [holon.sensorimotor.runtime :as rt]
            [holon.sensorimotor.runtime-test]))

;; --- metastable spectral normalization -------------------------------------

(defn- e7-group-edges [groups inner self-weights weak]
  (let [within (for [g groups
                     a g b g
                     :when (or (not= a b)
                               (pos? (double (get self-weights a 0.0))))]
                 [a b (if (= a b)
                        (double (get self-weights a 0.0))
                        inner)])
        between (for [g1 groups g2 groups
                      :when (neg? (compare (pr-str (first g1))
                                           (pr-str (first g2))))
                      a g1 b g2
                      [from to] [[a b] [b a]]]
                  [from to weak])]
    (vec (concat within between))))

(deftest metastable-spectral-normalization-recovers-rooms-under-skew
  (let [rooms [[:a1 :a2 :a3] [:b1 :b2 :b3]]
        states (vec (apply concat rooms))
        opts {:min-edge-count 1.0 :min-clusters 2 :max-clusters 4
              :min-basin-size 2 :min-timescale-separation 1.2
              :min-dwell-ratio 0.5 :max-boundary-flux 0.5
              :likelihood-tau 1.0}
        check-rooms (fn [label self-weights]
                      (let [ev {:states states
                                :edges (e7-group-edges rooms 10.0
                                                       self-weights 1.0)}
                            p (metastable/discover-partition ev opts)
                            members (into {} (for [[bid ms] (:basin->micros p)]
                                               [bid (set ms)]))]
                        (testing label
                          (is (= :partition (:status p)))
                          (is (= 2 (:n-basins (:metrics p))))
                          (is (= #{#{:a1 :a2 :a3} #{:b1 :b2 :b3}}
                                 (set (vals members)))
                              "clusters follow connectivity, not visit frequency"))))]
    (check-rooms "dominant first room does not split off high-mass state"
                 {:a1 400.0 :a2 2.0 :a3 2.0})
    (check-rooms "dominant second room does not split off high-mass state"
                 {:b1 400.0 :b2 2.0 :b3 2.0})))

;; --- spawned level evidence and selection ---------------------------------

(defn- e7-outcome-schema []
  (grounding/make-outcome-schema
   [{:id :health :setpoint 1.0 :range [0.5 1.0] :weight 1.0
     :exponent 1.0 :floor 0.1}] []))

(defn- e7-singleton-partition [micros basin-ids adjacency]
  (let [m2b (zipmap micros basin-ids)
        b2m (into {} (for [[m b] m2b] [b [m]]))
        basins (into {} (for [b basin-ids]
                          [b {:id b :members (get b2m b)
                              :size 1 :confidence 1.0}]))]
    {:schema-version 1 :type :partition :micro->basin m2b
     :basin->micros b2m :basins basins
     :adjacency (into {} (for [b basin-ids]
                           [b (set (get adjacency b #{}))]))
     :portals {}
     :metrics {:n-micro (count micros) :n-basins (count basin-ids)
               :micro-diameter (dec (count micros))
               :basin-diameter (dec (count basin-ids))
               :internal-dwell-ratio 0.9 :boundary-flux 0.1
               :modularity 0.5 :block-null-gain 4.0
               :complexity-penalty 1.0 :log-evidence-gain 3.0
               :bayes-factor 20.0855 :model-posterior 0.9526}
     :status :partition
     :canonical-order (vec (sort-by pr-str micros))}))

(defn- e7-corridor-partition []
  (let [A [:basin :a] B [:basin :b] C [:basin :c] D [:basin :d]]
    (e7-singleton-partition
     [:a :b :c :d] [A B C D]
     {A #{B} B #{A C} C #{B D} D #{C}})))

(defn- e7-step-data [prev next]
  {:prev-state-id prev :next-state-id next :reward 0.0
   :need-deltas {} :events [] :action 0
   :drive-features {:needs {} :total-drive 0.0} :uncertainty 0.0
   :damage 0.0 :preferences [0.0 0.0 0.0]})

(defn- e7-observe-n [model state oid next outcome n]
  (reduce (fn [m _] (sm/observe-option m state oid next outcome 1))
          model (range (long n))))

(defn- e7-seed-corridor [model]
  (let [A [:basin :a] B [:basin :b] C [:basin :c] D [:basin :d]
        oid sm/stay-option-id]
    (-> model
        (e7-observe-n A (oid A) A 0 2)
        (e7-observe-n A (oid A) B 0 10)
        (e7-observe-n B (oid B) A 0 10)
        (e7-observe-n B (oid B) B 0 2)
        (e7-observe-n B (oid B) C 0 1)
        (e7-observe-n C (oid C) B 0 1)
        (e7-observe-n C (oid C) C 0 2)
        (e7-observe-n C (oid C) D 0 10)
        (e7-observe-n D (oid D) C 0 10)
        (e7-observe-n D (oid D) D 0 2))))

(defn- e7-spawn-ready []
  (let [cfg {:max-levels 3 :spawn-max-levels 3 :spawn-min-evidence 4
             :min-evidence-observations 4 :consolidation-interval 100
             :min-basin-size 2 :min-clusters 2 :max-clusters 2
             :min-timescale-separation 1.2 :min-dwell-ratio 0.5
             :max-boundary-flux 0.5 :min-edge-count 1.0
             :partition-hysteresis {:cadences 1 :min-overlap 0.5}
             :level-horizon 2 :forget 1.0
             :duration-prior {:shape 10.0 :rate 1.0}}
        c0 (h/make-coordinator
            {:config cfg :outcome-schema (e7-outcome-schema)
             :registry (grounding/make-state-registry {:max-active 16})
             :actions 2})
        c1 (h/attach-partition c0 (e7-corridor-partition)
                               {:current-micro :a})
        c2 (update-in c1 [:levels 1 :semimarkov] e7-seed-corridor)]
    (reduce (fn [c _]
              (h/step c (assoc (e7-step-data :a :a)
                               :drive-residual 1.0)))
            c2 (range 4))))

(deftest spawned-level-seeds-evidence-and-selects-reach
  (let [c1 (h/consolidate (e7-spawn-ready))
        l2 (get-in c1 [:levels 2])
        m2 (:semimarkov l2)
        bm (get-in l2 [:basin-map :micro->basin])
        A [:basin :a] C [:basin :c]
        SA (get bm A) SC (get bm C)
        stay-a (sm/stay-option-id SA)
        stay-c (sm/stay-option-id SC)
        reach-ac (sm/reach-option-id SA SC)
        reach-ca (sm/reach-option-id SC SA)
        res (planner/select-option
             l2 {:preferences [0.0 0.0 0.0]
                 :drive-features {:needs {} :total-drive 0.0}
                 :uncertainty 0.0}
             (:config c1))]
    (is (= 3 (count (:levels c1))))
    (is (sm/validate-model m2))
    (testing "spawned level seeds stay/reach counts and consistent observations"
      (is (= 50 (long (:observations m2))))
      (is (= 24.0 (get-in m2 [:transition-counts [SA stay-a] SA])))
      (is (= 24.0 (get-in m2 [:transition-counts [SC stay-c] SC])))
      (is (= 1.0 (get-in m2 [:transition-counts [SA reach-ac] SC])))
      (is (= 1.0 (get-in m2 [:transition-counts [SC reach-ca] SA])))
      (is (= 24.0 (reduce + 0.0
                          (vals (get-in m2 [:outcome-counts [SA stay-a]])))))
      (is (= 1.0 (reduce + 0.0
                         (vals (get-in m2 [:outcome-counts [SA reach-ac]])))))
      (is (= #{0} (set (keys (get-in m2 [:outcome-counts [SA stay-a]])))))
      (is (= #{0} (set (keys (get-in m2 [:outcome-counts [SA reach-ac]])))))
      (is (empty? (:durations m2))
          "spawned duration nodes remain at the configured prior")
      (is (= 0 (long (:observations (sm/duration-node m2 SA stay-a)))))
      (is (= 0 (long (:observations (sm/duration-node m2 SA reach-ac)))))
      (is (>= (long (sm/duration-upper-bound
                     (sm/duration-node m2 SA reach-ac) 2.0))
              18)
          "unseeded spawned reach keeps a realistic timeout upper bound"))
    (testing "spawned level does not tie at zero and lock onto stay"
      (is (false? (get-in res [:efe :fallback?])))
      (is (pos? (double (:margin res))))
      (is (= :reach (:kind res)))
      (is (= reach-ac (:option res)))
      (is (= SC (:target res))))))

;; --- no immediate interrupt on newly selected option ----------------------

(defn- e7-fork-partition []
  (let [A [:basin :a] B [:basin :b] C [:basin :c]]
    (e7-singleton-partition
     [:a :b :c] [A B C]
     {A #{B C} B #{A} C #{A}})))

(defn- e7-fork-coord []
  (let [cfg {:max-levels 3 :spawn-min-evidence 20
             :consolidation-interval 1000
             :min-basin-size 1 :min-clusters 2 :max-clusters 2
             :min-timescale-separation 1.2 :min-dwell-ratio 0.3
             :max-boundary-flux 0.7 :min-edge-count 1.0
             :partition-hysteresis {:cadences 1 :min-overlap 0.5}
             :level-horizon 2 :forget 1.0 :interrupt-quantile 1.0
             :duration-prior {:shape 1.0 :rate 1.0}}
        c0 (h/make-coordinator
            {:config cfg :outcome-schema (e7-outcome-schema)
             :registry (grounding/make-state-registry {:max-active 16})
             :actions 2})]
    (h/attach-partition c0 (e7-fork-partition))))

(deftest boundary-selection-skips-same-tick-shock-interrupt
  (let [c0 (e7-fork-coord)
        c1 (h/step c0 (e7-step-data :a :a))
        c2 (h/step c1 (assoc (e7-step-data :a :b) :shock? true))
        l1 (get-in c2 [:levels 1])
        model (:semimarkov l1)
        opt (:option (:current l1))
        interrupted (filter #(= :option-interrupted (:kind %)) (:events c2))]
    (is (= [:basin :b] (get-in l1 [:current :basin])))
    (is (= 0 (long (:sojourn (:current l1)))))
    (is (some? opt))
    (is (empty? interrupted)
        "newly selected option is not interrupted before executing a step")
    (is (zero? (long (get-in c2 [:stats :interrupts]))))
    (is (empty? (:failure-counts model)))
    (is (h/validate-coordinator c2))
    (is (= c2 (h/restore (h/snapshot c2))))))

;; --- fresh episode first-step ordering ------------------------------------

(deftest fresh-episode-first-step-has-topdown-prior-and-records-transition
  (let [opts ((var-get
               (resolve 'holon.sensorimotor.runtime-test/hierarchy-episode-opts)))
        r4 (rt/advance (rt/make-runtime opts) 4)
        r5 (rt/step r4)
        h5 (:hierarchy r5)
        part-before (get-in h5 [:consolidation :partitioner])
        r6 (rt/step r5)
        h6 (:hierarchy r6)
        part6 (get-in h6 [:consolidation :partitioner])
        cands (vals (get-in r6 [:decision :efe :candidate-scores]))]
    (is (= 2 (count (:levels (:hierarchy r4)))))
    (is (true? (get-in h5 [:episode :just-reset?])))
    (testing "step 0 decision receives fresh hierarchy top-down prior"
      (is (some #(contains? (:terms %) :top-down) cands))
      (is (some #(not (zero? (double (get (:terms %) :top-down 0.0))))
                cands))
      (is (some? (get-in h6 [:levels 1 :current :option]))))
    (testing "step 0 partitioner sees fresh-state transition, not stale edge"
      (is (= (inc (long (:tick part-before))) (long (:tick part6))))
      (is (= (inc (long (get-in part-before [:counts 1 1] 0)))
             (long (get-in part6 [:counts 1 1]))))
      (is (= (long (get-in part-before [:counts 0 1] 0))
             (long (get-in part6 [:counts 0 1])))
          "no cross-episode stale-state transition is recorded"))))

;; --- grounding outcome utilities and outcome encoding --------------------

(defn- e7-entry-index [schema pred]
  (first (keep-indexed (fn [i e] (when (pred e) i)) (:entries schema))))

(deftest grounding-outcome-utilities-health-loss-and-event-preferences
  (let [need {:id :health :setpoint 1.0 :range [0.5 1.0] :weight 1.0
              :exponent 1.0 :floor 0.1}
        schema (grounding/make-outcome-schema [need] [:hit :death]
                                             {:threshold 0.05})
        utils (grounding/outcome-utilities
               schema [need] {:health 0.8}
               {:event-utilities {:hit 1.0 :death -2.0}})
        idx (fn [bin] (e7-entry-index schema
                                      #(and (= :health (:need %))
                                            (= bin (:bin %)))))
        loss-i (idx -1) gain-i (idx 1) stable-i (idx 0)
        hit-i (e7-entry-index schema #(= :hit (:event %)))
        death-i (e7-entry-index schema #(= :death (:event %)))
        prefs (grounding/preferences-from-needs
               schema [need] {:health 0.8}
               {:beta 4.0 :event-utilities {:hit 1.0 :death -2.0}})]
    (is (zero? (double (goals/drive need 0.8)))
        "fixture value is inside healthy zero-drive range")
    (is (zero? (double (goals/drive need 0.75)))
        "loss bin endpoint remains inside healthy zero-drive range")
    (is (< (double (nth utils loss-i)) 0.0)
        "downward slope inside healthy range has negative utility")
    (is (> (double (nth utils gain-i)) 0.0)
        "upward slope inside healthy range has positive utility")
    (is (zero? (double (nth utils stable-i))))
    (is (== 1.0 (double (nth utils hit-i))))
    (is (== -2.0 (double (nth utils death-i))))
    (is (> (double (nth prefs gain-i)) (double (nth prefs loss-i)))
        "healthy-range preferences prefer gain over loss")
    (is (> (double (nth prefs hit-i)) (double (nth prefs death-i))))
    (testing "events default to zero utility without configured preferences"
      (let [plain (grounding/outcome-utilities schema [need] {:health 0.8})]
        (is (zero? (double (nth plain hit-i))))
        (is (zero? (double (nth plain death-i))))))))

(deftest grounding-encode-outcome-normalizes-deltas-by-need-span
  (let [needs [{:id :health :setpoint 10.0 :range [0.0 10.0]
                :weight 1.0 :exponent 1.0 :floor 0.0}
               {:id :ammo :setpoint 1.0 :range [0.0 1.0]
                :weight 1.0 :exponent 1.0 :floor 0.0}]
        schema (grounding/make-outcome-schema needs [] {:threshold 0.05})
        ammo-gain (e7-entry-index schema
                                  #(and (= :ammo (:need %))
                                        (= 1 (:bin %))))]
    (is (= ammo-gain
           (grounding/encode-outcome
            schema {:health 0.5 :ammo 0.2} #{}))
        "0.2/1.0 beats 0.5/10.0 despite smaller raw delta")))
