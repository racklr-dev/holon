(ns holon.sensorimotor-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.features :as features]
            [holon.sdr :as sdr]
            [holon.sensorimotor :as sm]
            [holon.sensory :as sensory]
            [holon.sensory.visual :as visual]))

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
