(ns holon.sensorimotor-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.features :as features]
            [holon.columns.checkpoint :as ck]
            [holon.columns.temporal-memory :as tm]
            [holon.sdr :as sdr]
            [holon.sensorimotor :as sm]
            [holon.sensory :as sensory]
            [holon.sensory.visual :as visual]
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
