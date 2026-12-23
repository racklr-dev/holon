(ns holon.sensorimotor-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.features :as features]
            [holon.columns.checkpoint :as ck]
            [holon.columns.spatial-pooler :as sp]
            [holon.columns.temporal-memory :as tm]
            [holon.lattice.model :as lat]
            [holon.region.checkpoint :as rcp]
            [holon.region.state :as rst]
            [holon.region.decision :as region-decision]
            [holon.agent.decision :as decision]
            [holon.agent.attention :as attention]
            [holon.agent.arbiter :as arbiter]
            [holon.agent.credit :as credit]
            [holon.agent.habitual :as habitual]
            [holon.agent.state :as agent-state]
            [holon.sdr :as sdr]
            [holon.sensorimotor :as sm]
            [holon.sensory :as sensory]
            [holon.sensory.visual :as visual]
            [holon.scope.runtime :as srt]
            [holon.store :as store]))

(defn- sample-obs []
  (let [spec (visual/adapter {:width 4 :height 4 :grid [2 2] :buckets 4})
        [inst obs] (sensory/observe (sensory/open spec) (vec (repeat 16 0.25)))]
    [inst obs]))

(deftest shared-feature-descriptor-matches-agent-features
  (let [[_ obs] (sample-obs)
        blocks (sensory/observation->feature-blocks obs)
        desc (sm/observation-feature-descriptor obs)
        space (features/make-space blocks)]
    (is (= (:n space) (:n desc)))
    (is (= (sort (keys (:blocks space))) (sort (:block-order desc))))
    (is (every? (fn [id]
                  (let [b (get-in space [:blocks id]) d (get-in desc [:blocks id])]
                    (and (= (:offset b) (:offset d))
                         (= (:width b) (:width d)))))
                (:block-order desc)))
    (is (= #{:visual} (set (:modalities desc))))
    (is (= [:tile-change :tile-contrast :tile-mean] (:block-order desc)))
    (let [fdesc (sm/features-space->descriptor space)]
      (is (= (:n desc) (:n fdesc)))
      (is (every? (fn [id] (= (get-in desc [:blocks id :offset])
                              (get-in fdesc [:blocks id :offset])))
                  (:block-order desc))))
    (is (thrown? Exception (sm/feature-space-descriptor
                            [{:id :a :width 4} {:id :a :width 2}])))
    (is (thrown? Exception (sm/feature-space-descriptor [{:id :a :width 0}])))
    (is (thrown? Exception (sm/feature-space-descriptor [{:id :a :width 2 :kind :bad}])))))

(deftest shared-action-space-descriptor-and-efference-sdr
  (let [as (sm/action-space [{:id :turn :actions 3} {:id :fire :actions 2}])
        bits (:bits-per-action as)
        expected-bits (vec (concat (range (* 2 bits) (* 3 bits))
                                   (range (* 4 bits) (* 5 bits))))]
    (is (= 60 (:n as)))
    (is (= 12 bits))
    (is (= 5 (:action-count as)))
    (is (= :action (:modality as)))
    (is (= 0 (get-in as [:blocks :turn :offset])))
    (is (= 3 (get-in as [:blocks :fire :offset])))
    (is (= 36 (get-in as [:blocks :fire :bit-offset])))
    (let [s (sm/encode-action-sdr as [2 1])]
      (is (sdr/sdr? s))
      (is (= expected-bits (vec s)))
      (is (= 24 (count s)) "two groups each activate one 12-bit action block")
      (is (= [2 1] (sm/decode-action-sdr as s)))
      (is (= (vec s) (vec (sm/encode-action-sdr as {:turn 2 :fire 1}))))
      (is (= (vec s) (vec (sm/encode-action-sdr as [2 1])))))
    (is (= expected-bits (vec (sm/encode-action-sdr as {:turn 2 :fire 1}))))
    (is (thrown? Exception (sm/encode-action-sdr as [3 0])))
    (is (thrown? Exception (sm/decode-action-sdr as (long-array [24]))))
    (is (thrown? Exception (sm/decode-action-sdr as (long-array [0 1]))))
    (is (thrown? Exception (sm/action-space [{:id :a :actions 2}
                                             {:id :a :actions 2}])))
    (is (thrown? Exception (sm/action-space [{:id :a :actions 0}])))
    (is (thrown? Exception (sm/action-space [{:id :a :actions 2}]
                                             {:bits-per-action 0})))))


(deftest sensorimotor-observation-schema-and-previous-action
  (let [[_ obs] (sample-obs)
        as (sm/action-space [{:id :act :actions 3}])
        sm-obs (sm/encode-observation obs {:action-space as
                                           :previous-action [2]
                                           :needs {:energy 0.5}
                                           :drives {:energy 0.25}
                                           :attention {:focus [:x]}})]
    (is (= sm/observation-schema-version (:schema-version sm-obs)))
    (is (= 1 (:step sm-obs)))
    (is (= [2] (get-in sm-obs [:previous-action :actions])))
    (is (= (vec (range 24 36)) (vec (get-in sm-obs [:previous-action :sdr]))))
    (is (= 36 (get-in sm-obs [:previous-action :width])))
    (is (= {:energy 0.5} (:needs sm-obs)))
    (is (= {:energy 0.25} (:drives sm-obs)))
    (is (= [2] (sm/decode-action-sdr as (get-in sm-obs [:previous-action :sdr]))))
    (is (= sm-obs (sm/validate-observation sm-obs)))
    (is (nil? (:previous-action
               (sm/encode-observation obs {:action-space as}))))
    (testing "malformed numeric maps and schemas rejected"
      (is (thrown? Exception (sm/encode-observation
                              obs {:needs {:x Double/NaN}})))
      (is (thrown? Exception (sm/encode-observation
                              obs {:drives {"x" 1.0}})))
      (is (thrown? Exception (sm/encode-observation
                              obs {:attention {:focus :x}})))
      (is (thrown? Exception (sm/validate-observation {:schema-version 99}))))))

(deftest closed-loop-state-schema-and-stage-order
  (let [[_ obs] (sample-obs)
        sm-obs (sm/encode-observation obs {})
        state {:schema-version sm/state-schema-version :step 0
               :observation sm-obs :htm {} :regions {} :beliefs {}
               :decision {} :habitual {} :attention {} :credit {}
               :telemetry {}}]
    (is (= sm/closed-loop-stages
           [:perceive :fuse :spatial-pooler :temporal-memory :regions-belief
            :decision :act :learn :efference-copy]))
    (is (= (count sm/closed-loop-stages)
           (count (distinct sm/closed-loop-stages))))
    (is (= state (sm/validate-state state)))
    (is (thrown? Exception (sm/validate-state (dissoc state :htm))))
    (is (thrown? Exception (sm/validate-state (assoc state :step -1))))
    (is (thrown? Exception (sm/validate-state (assoc state :schema-version 2))))
    (is (thrown? Exception (sm/validate-state
                            (assoc state :observation {:schema-version 99}))))
    (testing "grounding v1 and factored v2 outcome schemas validate"
      (let [g1 {:registry {:schema-version 1} :outcome-schema {:schema-version 1}}
            g2 {:registry {:schema-version 1}
                :outcome-schema {:schema-version 2 :mode :factored
                                 :modalities [{:id :need/x :K 3}]}}]
        (is (= (assoc state :grounding g1)
               (sm/validate-state (assoc state :grounding g1))))
        (is (= (assoc state :grounding g2)
               (sm/validate-state (assoc state :grounding g2))))
        (is (thrown? Exception
                     (sm/validate-state
                      (assoc state :grounding
                             {:registry {:schema-version 1}
                              :outcome-schema {:schema-version 2
                                               :mode :factored
                                               :modalities []}}))))))))


(defn- slice-frame [kind]
  (vec (for [y (range 4) x (range 4)]
         (case kind
           :a 0.2
           :b (if (even? (+ x y)) 1.0 0.0)
           :c (if (< x 2) 0.9 0.1)))))

(defn- slice-pipeline []
  (sensory/make-pipeline
   [{:id :cam :adapter (visual/adapter {:width 4 :height 4 :grid [2 2]
                                        :buckets 4 :event-threshold 1.0})}]))

(defn- slice-step-psi
  "Perceive frame through the sensory pipeline, fuse, project shared feature
  descriptor bits to columns, and return [pipeline' obs space columns]."
  [pipe space frame]
  (let [[pipe' obs] (sensory/pipeline-observe pipe {:cam frame})
        obs (sm/encode-observation obs {})]
    [pipe' obs space (sensory/observation->features (:sensory obs) space)]))

(defn- slice-episode-features [kind-seq]
  (let [space (features/make-space
               (sensory/observation->feature-blocks
                (second (sensory/pipeline-observe
                         (slice-pipeline) {:cam (slice-frame (first kind-seq))}))))]
    (loop [pipe (slice-pipeline) ks kind-seq out []]
      (if (seq ks)
        (let [[pipe' _ _ cols] (slice-step-psi pipe space (slice-frame (first ks)))]
          (recur pipe' (rest ks) (conj out (vec cols))))
        out))))

(deftest xlq-action-conditioned-tm-slice-perceive-fuse-tm-checkpoint
  (let [as (sm/action-space [{:id :act :actions 2}])
        [p0 p1] (slice-episode-features [:a :b])
        [_p0b p2] (slice-episode-features [:a :c])
        space (features/make-space
               (sensory/observation->feature-blocks
                (second (sensory/pipeline-observe (slice-pipeline)
                                                  {:cam (slice-frame :a)}))))
        tm-params {:column-count (:n space) :cells-per-column 1
                   :min-threshold 4 :activation-threshold 4
                   :reduced-basal-threshold 4 :sample-size 4
                   :initial-permanence 0.5 :connected-permanence 0.6
                   :permanence-increment 0.1 :permanence-decrement 0.02
                   :basal-predicted-segment-decrement 0.05
                   :apical-input-size 0 :action-input-size (:n as) :seed 42}
        act-sdr (fn [a]
                  (let [bits (sm/encode-action-sdr as [a])]
                    {:bits bits :acts (sm/decode-action-sdr as bits)}))
        step (fn [m cols a learn?]
               (let [{:keys [bits]} (act-sdr a)]
                 (tm/compute-action
                  m {:active-columns (long-array cols)
                     :apical-input (long-array 0) :learn? learn?
                     :action-sdr bits})))
        train-epoch (fn [m]
                      (let [m (tm/reset m)
                            m (step m p0 0 true)
                            m (step m p1 0 true)
                            m (tm/reset m)
                            m (step m p0 1 true)]
                        (step m p2 1 true)))
        model (reduce (fn [m _] (train-epoch m)) (tm/sequence-memory tm-params) (range 10))
        m0 (step (tm/reset model) p0 0 false)
        m1 (step (tm/reset model) p0 1 false)
        pred0 (set (tm/get-next-predicted-cells m0))
        pred1 (set (tm/get-next-predicted-cells m1))
        s (store/memory-store)
        _ (ck/save-tm! s "xlq-tm" model)
        restored (ck/load-tm s "xlq-tm")
        pred0-r (set (tm/get-next-predicted-cells (step (tm/reset restored) p0 0 false)))]
    (testing "perceive/fuse/descriptor/TM stages connect and record state"
      (is (= 1 (:step (second (sensory/pipeline-observe
                               (slice-pipeline) {:cam (slice-frame :a)})))))
      (is (= (:n space) (long (:column-count tm-params))))
      (is (= [0] (:acts (act-sdr 0))))
      (is (= [1] (:acts (act-sdr 1))))
      (is (pos? (long (:lru-step model))))
      (is (= (vec (sm/encode-action-sdr as [0])) (vec (:prev-action-input m0))))
      (is (= (vec (sm/encode-action-sdr as [1])) (vec (:prev-action-input m1)))))
    (testing "action-conditioned TM separates action-shifted next patterns"
      (is (= (set p1) pred0))
      (is (= (set p2) pred1))
      (is (not= pred0 pred1)))
    (testing "TM checkpoint restore replays action-conditioned prediction"
      (is (= pred0 pred0-r)))))


(defn- slice-space []
  (features/make-space
   (sensory/observation->feature-blocks
    (second (sensory/pipeline-observe (slice-pipeline) {:cam (slice-frame :a)})))))

(deftest xlq-sp-region-belief-decision-slice
  (let [as (sm/action-space [{:id :act :actions 2}])
        space (slice-space)
        nfeat (:n space)
        sp-params {:column-dimensions [16] :input-size nfeat
                   :activation-level 0.25 :random-seed 3
                   :ff-potential-radius 1.0 :ff-init-frac 0.25
                   :proximal {:stimulus-threshold 3 :learn-threshold 2}}
        [pipe1 obs-a _ cols-a] (slice-step-psi (slice-pipeline) space (slice-frame :a))
        [pipe2 obs-b _ cols-b] (slice-step-psi pipe1 space (slice-frame :b))
        [sp1 _] (sp/step! (sp/make-sp sp-params) cols-a true)
        [sp2 info-a] (sp/step! sp1 cols-a false)
        [sp3 info-b] (sp/step! sp2 cols-b false)
        sdr-a (:active-columns info-a)
        sdr-b (:active-columns info-b)
        space2 (slice-space)
        lat-cfg {:channels 1 :decays [0.5 0.93] :forget 0.98
                 :level-discount 0.95 :prior-weight 1.0
                 :share {:mu 0.8 :self-same 0.6 :self-cross 0.01
                         :parent-same 0.05 :parent-cross 0.002
                         :neighbor-same 0.08 :neighbor-cross 0.001}
                 :scale-split [0.6 0.4] :max-branching 0.95
                 :action-count 2 :action-forget 0.9 :action-prior-weight 1.0}
        scope-opts {:n 16 :fine-threshold 0.9 :coarse-threshold 0.0 :alpha 0.05}
        rt0 (srt/make-runtime scope-opts lat-cfg)
        y-high (double-array [3.0])
        y-low (double-array [1.0])
        [rt1 i1] (srt/observe! rt0 sdr-a y-high {:action 0})
        [rt2 i2] (srt/observe! rt1 sdr-b y-low {:action 1})
        rt3 (reduce (fn [rt t]
                      (let [a (mod t 2)
                            y (if (zero? a) y-high y-low)
                            rt (first (srt/observe! rt sdr-a y {:action a}))]
                        (first (srt/observe! rt sdr-b y-low {:action a}))))
                    rt2 (range 30))
        model (:model rt3)
        fa-node (:node i1)
        fb-node (:node i2)
        sibling-before (when (not= fa-node fb-node)
                         (let [n (lat/node model fb-node)]
                           (into {} (for [k [:h :obs :ybar]]
                                      [k (vec (get n k))]))))
        rt4 (reduce (fn [rt _] (first (srt/observe! rt sdr-a y-high {:action 0})))
                    rt3 (range 3))
        model4 (:model rt4)
        m0 (lat/action-multiplier model4 fa-node 0 0)
        m1 (lat/action-multiplier model4 fa-node 0 1)
        tr0 (vec (get (lat/action-transition model4 0) fa-node))
        tr1 (vec (get (lat/action-transition model4 1) fa-node))
        pol (vec (get (lat/policy-transition model4 {0 0.25 1 0.75}) fa-node))
        f0 (get (lat/forecast model4 {:action 0 :sims 64 :seed 5}) fa-node)
        f1 (get (lat/forecast model4 {:action 1 :sims 64 :seed 5}) fa-node)
        snap (srt/snapshot-runtime rt4)
        rt-restored (srt/restore-runtime snap)
        model-r (:model rt-restored)]
    (is (= (:n space) (:n space2)))
    (is (= sm/observation-schema-version (:schema-version obs-a)))
    (is (= [1] (sm/decode-action-sdr as (sm/encode-action-sdr as [1]))))
    (is (seq sdr-a))
    (is (every? #(<= 0 (long %) 15) sdr-a))
    (is (= 1 (count (filter #(= 1 (:level %)) (:nodes model)))))
    (is (= 2 (count (filter #(zero? (:level %)) (:nodes model))))
        "two recurring inputs are two scopes, however often they recur")
    (is (seq (filter #(= 0 (:level %)) (:nodes model))))
    (is (not= (vec sdr-a) (vec sdr-b))
        "different fused frames activate distinct SP column SDRs")
    (is (not= fa-node fb-node)
        "distinct SP inputs discover distinct fine scopes under one coarse parent")
    (is (< m1 m0) (str "action 0 multiplier " m0 " vs action 1 " m1))
    (is (> (aget ^doubles (:mean f0) 0) (aget ^doubles (:mean f1) 0)))
    (is (< (Math/abs (- (nth pol 0)
                        (+ (* 0.25 (nth tr0 0)) (* 0.75 (nth tr1 0))))) 1e-9))
    (when sibling-before
      (is (= sibling-before
             (into {} (for [k [:h :obs :ybar]]
                        [k (vec (get (lat/node model4 fb-node) k))])))
          "inactive sibling fine scope is not zero-filled by later observations"))
    (is (= (vec (get (lat/action-transition model-r 0) fa-node)) tr0)
        "scope/lattice snapshot restores action-conditioned transition rates")
    (is (= (lat/action-multiplier model-r fa-node 0 1) m1))
    (testing "region observation, belief forgetting/shock and decision head stages"
      (let [c-a :col:0 c-b :col:1
            cnt {:channel-id :reward :type :count :K 1
                 :prior {:alpha 1.0 :beta 1.0}
                 :support-bins [{:lo 0 :hi :inf}]}
            bin {:channel-id :seen :type :binary :K 2
                 :prior {:alpha 1.0 :beta 1.0}
                 :support-bins [{:outcome 0} {:outcome 1}]}
            rs0 (rst/make-state
                 {:seed 101
                  :initial-columns [{:id c-a :atom :frame-a :slice (vec cols-a)}
                                    {:id c-b :atom :frame-b :slice (vec cols-b)}]
                  :initial-regions
                  [{:id :region:0 :members [c-a c-b]
                    :channels {:reward cnt :seen bin}}]})
            ev1 {:observations [{:entity-id c-a :features (vec cols-a) :value 1.0}]
                 :channels {:reward 2.0 :seen 1}}
            rs1 (rst/commit rs0 ev1)
            rs2 (rst/commit rs1 {:observations [{:entity-id c-b :features (vec cols-b) :value 1.0}]
                                 :channels {:reward 1.0 :seen 0}})
            h2 (get-in rs2 [:regions :region:0 :decision-head])
            n2 (get-in rs2 [:regions :region:0 :channels :reward])
            rs3 (rst/commit rs2 {:channels {:reward 1000.0}})
            n3 (get-in rs3 [:regions :region:0 :channels :reward])
            ck3 (get (:channel-calibration rs3) [:region:0 :reward])
            h3 (get-in rs3 [:regions :region:0 :decision-head])
            rs4 (rst/commit rs3 {:actions {:option 1 :reward 0.9}})
            h4 (get-in rs4 [:regions :region:0 :decision-head])]
        (is (= 2 (:visits h2)))
        (is (= 2 (:last-event h2)))
        (is (not= [0.0 0.0] (:channel-values h2)))
        (is (= [0.0 0.0] (:option-values h2)))
        (is (< (Math/abs (- (:sum-counts n2) 2.98)) 1e-9))
        (is (< (Math/abs (- (:exposure n2) 1.99)) 1e-9))
        (is (= :shock (:regime ck3)))
        (is (< (Math/abs (- (:sum-counts n3)
                             (* 0.25 (+ (* 0.99 2.98) 1000.0)))) 1e-9))
        (is (< (Math/abs (- (:exposure n3)
                             (* 0.25 (+ (* 0.99 1.99) 1.0)))) 1e-9))
        (is (= (inc (long (:visits h3))) (:visits h4)))
        (is (> (second (:option-values h4)) (second (:option-values h3))))
        (is (rcp/exact-restore? rs4 (rcp/roundtrip rs4)))
        (is (= (get-in rs4 [:regions :region:0 :decision-head])
               (get-in (rcp/roundtrip rs4) [:regions :region:0 :decision-head])))))))


;; --- closed-loop full sensorimotor slice -----------------------------------

(defn- slice-cols-for [space frame]
  (let [[_ _ _ cols] (slice-step-psi (slice-pipeline) space (slice-frame frame))]
    cols))

(defn- slice-env-step [{:keys [state] :as env} action]
  (let [a (long action)
        s (long state)
        next-state (if (zero? a) (if (zero? s) 1 0) (if (zero? s) 0 1))
        reward (if (zero? a) 1.0 -0.2)
        outcome (if (zero? a) 1 0)]
    [(assoc env :state next-state :terminal? false)
     reward outcome]))

(defn- slice-loop-initial
  "Assemble the closed-loop synthetic slice initial state over shared
  descriptors and stage-owned components."
  []
  (let [[pipe0 raw0] (sensory/pipeline-observe (slice-pipeline)
                                                {:cam (slice-frame :a)})
        obs0 (sm/encode-observation raw0 {:needs {:energy 0.5}
                                          :drives {:drive 0.8}
                                          :attention {:focus []}})
        sensory-obs (:sensory obs0)
        space (features/make-space (sensory/observation->feature-blocks sensory-obs))
        nf (long (:n space))
        cols-a (slice-cols-for space :a)
        cols-b (slice-cols-for space :b)
        as (sm/action-space [{:id :act :actions 2}])
        desc (sm/feature-space-descriptor
              [{:id :htm :width nf :modality :htm}
               {:id :region :width 4 :modality :region}
               {:id :drive :width 1 :kind :scalar :modality :drive}])
        sp0 (sp/make-sp {:column-dimensions [16] :input-size nf
                         :activation-level 0.25
                         :ff-potential-radius 1.0 :ff-init-frac 0.5
                         :proximal {:stimulus-threshold 2 :learn-threshold 2}})
        tm-params {:column-count nf :cells-per-column 1
                   :min-threshold 4 :activation-threshold 4
                   :reduced-basal-threshold 4 :sample-size 4
                   :initial-permanence 0.5 :connected-permanence 0.6
                   :permanence-increment 0.1 :permanence-decrement 0.02
                   :basal-predicted-segment-decrement 0.05
                   :apical-input-size 0 :action-input-size (:n as) :seed 42}
        tm0 (tm/sequence-memory tm-params)
        c-a :col:0 c-b :col:1
        cnt {:channel-id :reward :type :count :K 1
             :prior {:alpha 1.0 :beta 1.0}
             :support-bins [{:lo 0 :hi :inf}]}
        bin {:channel-id :seen :type :binary :K 2
             :prior {:alpha 1.0 :beta 1.0}
             :support-bins [{:outcome 0} {:outcome 1}]}
        rs0 (rst/make-state
             {:seed 101
              :initial-columns [{:id c-a :atom :frame-a :slice (vec cols-a)}
                                {:id c-b :atom :frame-b :slice (vec cols-b)}]
              :initial-regions
              [{:id :region:0 :members [c-a c-b]
                :channels {:reward cnt :seen bin}}]
              :action-model {:actions 2 :states 2 :outcomes 2
                             :prior 1.0 :forget 0.99}})
        pretrain [{:action-transition {:action 0 :state 0 :next-state 1 :outcome 1}}
                  {:action-transition {:action 0 :state 1 :next-state 0 :outcome 1}}
                  {:action-transition {:action 1 :state 0 :next-state 0 :outcome 0}}
                  {:action-transition {:action 1 :state 1 :next-state 1 :outcome 0}}]
        rs-pre (reduce rst/commit rs0 pretrain)
        scope-opts {:n 16 :fine-threshold 0.9 :coarse-threshold 0.0 :alpha 0.05}
        lat-cfg {:channels 1 :decays [0.5 0.93] :forget 0.98
                 :level-discount 0.95 :prior-weight 1.0
                 :share {:mu 0.8 :self-same 0.6 :self-cross 0.01
                         :parent-same 0.05 :parent-cross 0.002
                         :neighbor-same 0.08 :neighbor-cross 0.001}
                 :scale-split [0.6 0.4] :max-branching 0.95
                 :action-count 2 :action-forget 0.9 :action-prior-weight 1.0}
        rt0 (srt/make-runtime scope-opts lat-cfg)
        rt1 (reduce (fn [rt i]
                      (let [a (mod i 2)
                            sdr (if (zero? a) (sdr/sdr cols-a) (sdr/sdr cols-b))
                            y (double-array [(if (zero? a) 3.0 1.0)])]
                        (first (srt/observe! rt sdr y {:action a}))))
                    rt0 (range 12))
        arb0 (reduce arbiter/add-candidate
                     (arbiter/make-arbiter {:feature-width (:n desc)
                                            :prior-var 0.04 :sigma2 0.02
                                            :forget 0.99 :explore :greedy
                                            :tau 1.0 :seed 7})
                     [0 1])
        hab0 (habitual/make-habitual {:actions 2 :n-inputs (:n desc)
                                      :alpha 0.2 :eta 0.2 :gamma 0.9})
        pick-obs (fn [raw]
                   (sm/encode-observation raw {:action-space as
                                               :needs {:energy 0.5}
                                               :drives {:drive 0.8}
                                               :attention {:focus []}}))
        loop0 {:schema-version sm/state-schema-version
               :step 0
               :observation (pick-obs raw0)
               :htm tm0
               :regions rs-pre
               :beliefs {:action-model (:action-model rs-pre)}
               :decision {:head (region-decision/make-head {:option-values [0.0 0.0]})
                          :selection nil :efe nil :action nil}
               :habitual hab0
               :attention (attention/make-attention [:htm :region :action
                                                      :drive :reward] {})
               :credit (credit/make-credit {})
               :telemetry {:stage-counts {} :last-action nil}
               :pipeline pipe0
               :sp sp0
               :scope rt1
               :arbiter arb0
               :action-space as
               :descriptor desc
               :feature-space space
               :prev-action nil
               :env {:state 0 :terminal? false}
               :drive 0.8
               :last-reward 0.0
               :pending-transition nil}]
    (assoc-in loop0 [:observation :sensory :step] 1)))

(defn- slice-loop-step [loop]
  (let [as (:action-space loop)
        space (:feature-space loop)
        desc (:descriptor loop)
        step (long (:step loop))
        env (:env loop)
        env-state (long (:state env))
        frame-kind (if (zero? env-state) :a :b)
        drive0 (double (:drive loop 0.8))
        prev-action (:prev-action loop)
        [pipe' raw] (sensory/pipeline-observe (:pipeline loop)
                                              {:cam (slice-frame frame-kind)})
        sm-obs (sm/encode-observation raw
                                      {:action-space as
                                       :previous-action (when (some? prev-action) [prev-action])
                                       :needs {:energy (max 0.0 (min 1.0 drive0))}
                                       :drives {:drive drive0}
                                       :attention {:focus (vec (:prev-focus (:attention loop) []))}})
        _ (sm/validate-observation sm-obs)
        features (sensory/observation->features (:sensory sm-obs) space)
        [sp' _] (sp/step! (:sp loop) features true)
        tm-in (tm/compute-action (:htm loop)
                                 {:active-columns features
                                  :apical-input (long-array 0)
                                  :action-sdr (when prev-action
                                                (sm/encode-action-sdr as [prev-action]))
                                  :learn? true})
        y (double-array [(if (zero? env-state) 1.0 3.0)])
        [scope' _] (srt/observe! (:scope loop) (long-array features) y
                                 (when prev-action {:action prev-action}))
        pending (:pending-transition loop)
        rs' (rst/commit (:regions loop)
                        (cond-> {:observations [{:entity-id (if (zero? env-state) :col:0 :col:1)
                                                 :features (vec features) :value 1.0}]
                                 :channels {:reward (max 0.0 (double (:last-reward loop 0.0)))
                                            :seen (if (>= (double (:last-reward loop 0.0)) 0.0) 1 0)}}
                          pending (assoc :action-transition
                                         (select-keys pending [:action :state :next-state :outcome])
                                         :actions {:option (:action pending)
                                                   :reward (:reward pending)})))
        model (:action-model rs')
        htm-bits (vec (remove #(neg? (long %))
                              (take 8 (tm/get-active-cells tm-in))))
        region-bits (vec (for [[i rid] (map-indexed vector (sort-by pr-str (keys (:regions rs'))))
                               :let [h (get-in rs' [:regions rid :decision-head])]
                               :when (pos? (long (:visits h 0)))
                               :when (< i 4)]
                           i))
        drive-bits (if (> drive0 0.5) [0] [])
        phi (habitual/joint-sdr desc {:htm htm-bits
                                      :region region-bits
                                      :drive drive-bits})
        res (decision/decide
             {:head (get-in loop [:decision :head])
              :action-model model
              :t step
              :efe-opts {:state env-state
                         :preferences [0.0 2.0]
                         :horizon 2 :gamma 0.9
                         :costs [0.0 0.5]
                         :action-space as}
              :habitual (:habitual loop)
              :phi phi
              :arbiter (:arbiter loop)
              :arbiter-features {0 phi 1 phi}
              :combine {:selection-mode :argmax}})
        action (long (:action res))
        [env' reward outcome] (slice-env-step env action)
        next-drive (max 0.0 (min 1.0 (+ drive0 (if (zero? action) -0.3 0.1))))
        [credit' credited] (credit/compose
                            (:credit loop)
                            {:drive-reduction (- drive0 next-drive)
                             :env-reward reward})
        [attn' _] (attention/cycle
                   (:attention loop)
                   {:salience {:reward (Math/abs reward) :action 1.0}
                    :novelty {:action 1.0}
                    :drives {:drive next-drive}
                    :outcome-goals {:drive (- drive0 next-drive)}
                    :reward credited})
        hab' (habitual/learn (:habitual loop) phi action reward [] false)
        pending' {:action action :state env-state
                  :next-state (:state env') :outcome outcome :reward reward}
        loop' {:schema-version sm/state-schema-version
               :step (inc step)
               :observation sm-obs
               :htm tm-in
               :regions rs'
               :beliefs {:action-model (:action-model rs')}
               :decision {:head (:head res)
                          :selection (:selection res)
                          :efe (:efe res)
                          :action action}
               :habitual hab'
               :attention attn'
               :credit credit'
               :telemetry {:stage-counts (update (:stage-counts (:telemetry loop) {})
                                                 :steps (fnil inc 0))
                           :last-action action
                           :last-reward reward
                           :planning-mode (get-in res [:selection :planning-mode])
                           :planning-uncertainty (get-in res [:selection :planning-uncertainty])
                           :candidates (vec (sort (keys (get-in res [:selection :scores]))))}
               :pipeline pipe'
               :sp sp'
               :scope scope'
               :arbiter (:arbiter res)
               :action-space as
               :descriptor desc
               :feature-space space
               :prev-action action
               :env env'
               :drive next-drive
               :last-reward reward
               :pending-transition pending'}]
    (sm/validate-state loop')
    loop'))

(defn- loop-encode-key [loop]
  (let [tm-enc (ck/encode-tm (:htm loop))
        sp-enc (sp/encode-sp (:sp loop))]
    {:observation (agent-state/encode (:observation loop))
     :decision (agent-state/encode (:decision loop))
     :habitual (:habitual loop)
     :attention (:attention loop)
     :credit (:credit loop)
     :telemetry (:telemetry loop)
     :regions (rcp/encode (rcp/checkpoint (:regions loop)))
     :tm [(:meta tm-enc) (vec (:data tm-enc))]
     :sp [(:meta sp-enc) (vec (:data sp-enc))]
     :scope (let [rt (:scope loop)
                 m (:model rt)
                 zero (lat/action-transition m 0)
                 one (lat/action-transition m 1)]
             {:scope (select-keys (:scope rt) [:n :observations :fine-parents])
              :fine-count (get-in rt [:scope :fine :count])
              :coarse-count (get-in rt [:scope :coarse :count])
              :model {:index (:index m) :bin (:bin m) :order (vec (:order m))
                      :node-ids (mapv :id (:nodes m))
                      :rates-0 (into {} (for [[k v] zero] [k (vec v)]))
                      :rates-1 (into {} (for [[k v] one] [k (vec v)]))}})
     :arbiter (dissoc (:arbiter loop) :rng)
     :prev-action (:prev-action loop)
     :env (:env loop)
     :drive (:drive loop)
     :last-reward (:last-reward loop)
     :pending-transition (:pending-transition loop)
     :pipeline-step (:step (:pipeline loop))
     :pipeline-state (mapv #(get-in % [:instance :state]) (:sensors (:pipeline loop)))
     :pipeline-inst-steps (mapv #(get-in % [:instance :step]) (:sensors (:pipeline loop)))}))

(deftest xlq-full-closed-loop-efe-habitual-slice-snapshot-restore-reset
  (let [loop0 (slice-loop-initial)
        loop1 (slice-loop-step loop0)
        loop2 (slice-loop-step loop1)
        snap (sm/snapshot-state loop2)
        loop3a (slice-loop-step loop2)
        loop3b (slice-loop-step (sm/restore-state snap))
        ka (loop-encode-key loop3a)
        kb (loop-encode-key loop3b)
        loop4 (slice-loop-step loop3a)
        model (:action-model (:regions loop4))
        head4 (get-in loop4 [:decision :head])
        sel4 (get-in loop4 [:decision :selection])
        efe4 (get-in loop4 [:decision :efe])
        rev (decision/decide
             {:action-model model
              :efe-opts {:state 0 :preferences [2.0 0.0]
                         :horizon 2 :gamma 0.9
                         :costs [0.0 0.5]}
              :habitual (:habitual loop4)
              :phi (habitual/joint-sdr (:descriptor loop4)
                                       {:htm [] :region [0] :drive [0]})
              :arbiter (:arbiter loop4)
              :arbiter-features {0 [] 1 []}
              :combine {:log-habitual-weight 0.0
                        :log-arbiter-precision 0.0
                        :log-skill-weight 0.0
                        :selection-mode :argmax}})
        ;; deterministic episode reset from the initial state
        reset0 (-> (slice-loop-initial)
                   (assoc :observation (:observation loop0)))
        reset1 (slice-loop-step reset0)]
    (is (= sm/state-schema-version (:schema-version loop1)))
    (is (= 1 (:step loop1)))
    (is (= 2 (long (:step (:pipeline loop1)))))
    (is (= 1 (long (:timestep (:sp loop1))))
        "SP stage invoked and advanced")
    (is (pos? (long (:lru-step (:htm loop1))))
        "TM stage invoked and advanced")
    (is (= 5 (long (:observations (:action-model (:regions loop2)))))
        "pending action-conditioned belief transition commits on the next step")
    (is (= 7 (long (:observations (:action-model (:regions loop4)))))
        "four loop transitions accumulate after pre-training")
    (is (> (long (get-in loop1 [:scope :model :stats :bins] 0))
           (long (get-in loop0 [:scope :model :stats :bins] 0)))
        "scope/lattice stage ran and advanced")
    (is (= 4 (:visits head4)))
    (is (= #{0 1} (set (keys (:scores efe4))))
        "both EFE candidates are real scored actions")
    (is (= 2 (count (get-in efe4 [:candidate-scores])))
        "recursive rollout returns scored candidate traces")
    (is (= #{0 1} (set (:candidates sel4))))
    (is (= 0 (get-in loop1 [:decision :action]))
        "EFE selects the preferred outcome action")
    (is (not= (:state (:env loop0)) (:state (:env loop1)))
        "environment stepped with one shared action-space action")
    (is (= 1.0 (:last-reward loop1)))
    (is (= 1 (long (:step (:habitual loop1))))
        "habitual actor-critic learned from the loop transition")
    (is (not= {} (:weights (:habitual loop1))))
    (is (seq (:prev-focus (:attention loop1)))
        "attention credited the loop outcome")
    (is (not= 0.0 (:ema (:credit loop1)))
        "credit composition updated from env reward and drive delta")
    (is (= [0] (sm/decode-action-sdr (:action-space loop1)
                                     (sm/encode-action-sdr (:action-space loop1)
                                                           [(:prev-action loop1)]))))
    (is (contains? (:beliefs loop1) :action-model))
    (testing "snapshot/restore continue bit-exactly"
      (is (= ka kb))
      (is (= (vec (:rng (:arbiter loop3a)))
             (vec (:rng (:arbiter loop3b))))))
    (testing "preference/drive changes flip EFE selection"
      (let [pref-flip (decision/counterfactual-scores
                       model {:state 0 :preferences [2.0 0.0]
                              :horizon 2 :gamma 0.9 :costs [0.0 0.5]})]
        (is (> (get-in pref-flip [1 :score])
               (get-in pref-flip [0 :score])))
        (is (= 1 (:action rev))
            "reversed preferences select the outcome-0 action")))
    (testing "episode reset reproduces the deterministic first step"
      (is (= (agent-state/encode (:decision loop1))
             (agent-state/encode (:decision reset1))))
      (is (= 1 (:step reset1)))
      (is (= (:env loop1) (:env reset1)))
      (is (= 2 (long (:step (:pipeline loop1))))
          "pipeline step tracking remains monotonic before reset")
      (is (= 1 (long (:step (:pipeline loop0))))
          "fresh reset state starts from the initial pipeline observation")
      (is (= (agent-state/encode (:observation loop1))
             (agent-state/encode (:observation reset1)))))))
