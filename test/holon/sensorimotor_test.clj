(ns holon.sensorimotor-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.features :as features]
            [holon.columns.checkpoint :as ck]
            [holon.columns.spatial-pooler :as sp]
            [holon.columns.temporal-memory :as tm]
            [holon.lattice.model :as lat]
            [holon.region.checkpoint :as rcp]
            [holon.region.state :as rst]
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
  (let [as (sm/action-space [{:id :turn :actions 3} {:id :fire :actions 2}])]
    (is (= 5 (:n as)))
    (is (= :action (:modality as)))
    (is (= 0 (get-in as [:blocks :turn :offset])))
    (is (= 3 (get-in as [:blocks :fire :offset])))
    (let [s (sm/encode-action-sdr as [2 1])]
      (is (sdr/sdr? s))
      (is (= [2 4] (vec s)))
      (is (= [2 1] (sm/decode-action-sdr as s)))
      (is (= (vec s) (vec (sm/encode-action-sdr as {:turn 2 :fire 1}))))
      (is (= (vec s) (vec (sm/encode-action-sdr as [2 1])))))
    (is (= [2 4] (vec (sm/encode-action-sdr as {:turn 2 :fire 1}))))
    (is (thrown? Exception (sm/encode-action-sdr as [3 0])))
    (is (thrown? Exception (sm/decode-action-sdr as (long-array [2]))))
    (is (thrown? Exception (sm/action-space [{:id :a :actions 2}
                                             {:id :a :actions 2}])))
    (is (thrown? Exception (sm/action-space [{:id :a :actions 0}])))))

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
    (is (= [2] (vec (get-in sm-obs [:previous-action :sdr]))))
    (is (= 3 (get-in sm-obs [:previous-action :width])))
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
                            (assoc state :observation {:schema-version 99}))))))


(defn- slice-frame [kind]
  (vec (for [y (range 4) x (range 4)]
         (case kind
           :a 0.2
           :b (if (< y 2) 0.9 0.1)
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
      (is (= [0] (vec (:prev-action-input m0))))
      (is (= [1] (vec (:prev-action-input m1)))))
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
                   :activation-level 0.25
                   :ff-potential-radius 1.0 :ff-init-frac 0.5
                   :proximal {:stimulus-threshold 2 :learn-threshold 2}}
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
                            y (if (zero? a) y-high y-low)]
                        (first (srt/observe! rt sdr-a y {:action a}))))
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
        (is (not= [0.0 0.0] (:option-values h2)))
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
