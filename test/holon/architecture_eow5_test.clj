(ns holon.architecture-eow5-test
  (:require [clojure.set :as set]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.hierarchy-runtime :as hr]
            [holon.columns.checkpoint :as ck]
            [holon.columns.temporal-memory :as tm]
            [holon.sensorimotor :as sm]))

(defn- action-space-two []
  (sm/action-space [{:id :act :actions 2}]))

(defn- seq-step [m cols action-sdr learn?]
  (tm/compute-action m {:active-columns cols
                        :apical-input (long-array 0)
                        :apical-growth nil
                        :action-sdr action-sdr
                        :learn? learn?}))

(defn- train-epoch [m cols-a cols-b a0 action-sdr]
  (let [m (tm/reset m)
        m (seq-step m cols-a action-sdr true)]
    (seq-step m cols-b action-sdr true)))

(defn- next-predicted [m cols-a action-sdr]
  (let [m (tm/reset m)
        m (seq-step m cols-a action-sdr false)]
    (set (tm/get-next-predicted-cells m))))

(defn- segment-rows [tm]
  (let [conn (:basal tm)
        ^longs sc (:seg-cell conn)
        ^longs sh (:seg-head conn)
        ^longs sn (:syn-next conn)
        ^longs sp (:syn-pre conn)
        n (long (:seg-count conn))]
    (vec
     (for [seg (range n)
           :when (and (>= (aget sc seg) 0) (< seg (alength sc)))]
       {:seg seg
        :cell (aget sc seg)
        :pres (set
               (loop [e (aget sh seg) out []]
                 (if (and (>= e 0) (< e (alength sp)))
                   (recur (aget sn e) (conj out (aget sp e)))
                   out)))}))))

(defn- action-counts [rows sensory-size bits-per-action]
  (let [a0-lo sensory-size
        a0-hi (+ sensory-size bits-per-action)
        a1-lo a0-hi
        a1-hi (+ a1-lo bits-per-action)]
    (mapv (fn [{:keys [pres]}]
            {:a0 (count (filter #(<= a0-lo (long %) (dec a0-hi)) pres))
             :a1 (count (filter #(<= a1-lo (long %) (dec a1-hi)) pres))
             :sensory (count (filter #(< (long %) sensory-size) pres))
             :total (count pres)})
          rows)))

(deftest action-b-branch-uses-separate-cell-without-mutating-action-a
  (let [as (action-space-two)
        bits-a0 (sm/encode-action-sdr as [0])
        bits-a1 (sm/encode-action-sdr as [1])
        params {:column-count 16 :cells-per-column 2
                :min-threshold 10 :activation-threshold 13
                :reduced-basal-threshold 13 :sample-size 20
                :initial-permanence 0.5 :connected-permanence 0.6
                :permanence-increment 0.1 :permanence-decrement 0.02
                :basal-predicted-segment-decrement 0.01
                :apical-input-size 0 :action-input-size (:n as) :seed 42}
        cols-a (vec (range 0 12))
        cols-b (vec (range 4 16))
        sensory-size (* 16 2)
        trained-a (reduce (fn [m _]
                            (train-epoch m cols-a cols-b bits-a0 bits-a0))
                          (tm/sequence-memory params) (range 10))
        rows-a (vec (filter #(pos? (:a0 %))
                            (action-counts (segment-rows trained-a)
                                           sensory-size 12)))
        a0-cells (set (map :cell
                           (filter #(some #(and (>= (long %) sensory-size)
                                                (< (long %) (+ sensory-size 12)))
                                          (:pres %))
                                   (segment-rows trained-a))))
        a0-segs-before (into {}
                             (for [{:keys [seg cell pres]} (segment-rows trained-a)
                                   :when (contains? a0-cells cell)]
                               [seg pres]))
        pred-a0-before (next-predicted trained-a cols-a bits-a0)
        wrong-match (let [m (tm/reset trained-a)
                          m (seq-step m cols-a bits-a1 false)]
                      (set (tm/get-matching-basal-segments m)))
        trained-b (reduce (fn [m _]
                            (train-epoch m cols-a cols-b bits-a1 bits-a1))
                          trained-a (range 10))
        rows-before (segment-rows trained-b)
        a0-segs-after (into {}
                            (for [{:keys [seg cell pres]} rows-before
                                  :when (contains? a0-segs-before seg)]
                              [seg pres]))
        a1-cells (set (map :cell
                           (filter #(some #(and (>= (long %) (+ sensory-size 12))
                                                (< (long %) (+ sensory-size 24)))
                                          (:pres %))
                                   rows-before)))
        pred-after-a0 (next-predicted trained-b cols-a bits-a0)
        pred-after-a1 (next-predicted trained-b cols-a bits-a1)
        a1-rows (filter #(some #(and (>= (long %) (+ sensory-size 12))
                                     (< (long %) (+ sensory-size 24)))
                               (:pres %))
                        rows-before)]
    (is (seq a0-cells) "action A branch learned action synapses")
    (is (seq a0-segs-before))
    (is (every? #(and (pos? (:a0 %)) (pos? (:sensory %))
                      (<= (:a0 %) 12) (<= (:sensory %) 12))
                rows-a)
        "action-conditioned segments reserve action and sensory synapses")
    (is (empty? wrong-match)
        "sensory-only overlap does not match an action-conditioned segment")
    (is (empty? (set/intersection (set (keys a0-segs-before))
                                  (set (map :seg (filter #(some (fn [b]
                                                                 (and (>= (long b)
                                                                          (+ sensory-size 12))
                                                                      (< (long b)
                                                                         (+ sensory-size 24))))
                                                                    (:pres %))
                                                           rows-before)))))
        "action A segment id is not reused/mutated for action B")
    (is (= a0-segs-before a0-segs-after)
        "action A segment synapses stay untouched by action B learning")
    (is (seq a1-cells) "action B allocates its own segment/cell")
    (is (empty? (set/intersection a0-cells a1-cells))
        "action A and B segments live on separate cells")
    (is (= pred-a0-before pred-after-a0))
    (is (seq pred-after-a0))
    (is (seq pred-after-a1) "action B predicts its branch from its own cell")
    (is (not= pred-after-a0 pred-after-a1)
        "different action branches predict different cells")
    (is (every? #(and (pos? (:a1 %)) (pos? (:sensory %))
                      (<= (:a1 %) 12) (<= (:sensory %) 12))
                (action-counts (vec a1-rows) sensory-size 12)))
    (testing "negative action-min threshold rejected"
      (is (thrown? Exception
                   (tm/sequence-memory
                    (assoc params :action-min-threshold -1)))))))

(defn- pair-step [m cols basal apical learn?]
  (tm/compute-pair m cols basal apical nil nil learn?))

(defn- apical-goal-model [extra]
  (tm/pair-memory
   (merge {:column-count 4 :cells-per-column 2
           :basal-input-size 16 :apical-input-size 8
           :min-threshold 10 :activation-threshold 13
           :reduced-basal-threshold 13 :sample-size 8
           :initial-permanence 0.5 :connected-permanence 0.6
           :permanence-increment 0.1 :permanence-decrement 0.02
           :basal-predicted-segment-decrement 0.0
           :apical-predicted-segment-decrement 0.0
           :seed 7}
          extra)))

(deftest dedicated-apical-thresholds-allow-sparse-four-bit-goals
  (let [cols (long-array [0 1 2])
        basal (long-array (range 8))
        goal-a (long-array [0 1 2 3])
        goal-b (long-array [4 5 6 7])
        train (fn [m]
                (reduce (fn [m _] (pair-step m cols basal goal-a true))
                        m (range 6)))
        m (train (apical-goal-model {}))
        infer (pair-step m cols basal goal-a false)
        other (pair-step m cols basal goal-b false)
        high-ap (train (apical-goal-model {:apical-min-threshold 9
                                           :apical-activation-threshold 9}))]
    (is (contains? tm/default-params :apical-activation-threshold))
    (is (contains? tm/default-params :apical-min-threshold))
    (is (<= (long (:apical-activation-threshold tm/default-params)) 4)
        "default apical activation threshold supports 4-bit option SDRs")
    (is (<= (long (:apical-min-threshold tm/default-params)) 4))
    (is (seq (tm/get-matching-apical-segments infer))
        "4-bit apical goal can match by default")
    (is (seq (tm/get-active-apical-segments infer))
        "4-bit apical goal can activate by default")
    (is (empty? (tm/get-matching-apical-segments other))
        "different 4-bit goal does not match")
    (is (empty? (tm/get-matching-apical-segments
                 (pair-step high-ap cols basal goal-a false)))
        "dedicated apical-min-threshold overrides basal min-threshold")
    (is (empty? (tm/get-active-apical-segments
                 (pair-step high-ap cols basal goal-a false)))
        "dedicated apical-activation-threshold blocks activation")
    (testing "invalid apical thresholds rejected"
      (is (thrown? Exception
                   (apical-goal-model {:apical-min-threshold -1})))
      (is (thrown? Exception
                   (apical-goal-model {:apical-activation-threshold -1}))))))

(deftest hierarchy-apical-input-keeps-per-level-offsets
  (let [tm-state {:params {:apical-input-size 256}}
        ctx {:hierarchy
             {:goal-ids {:width 64 :active-bits 4}
              :goal-sdrs {0 [0 1 2 3]
                          1 [0 1 2 3]
                          2 [0 1 2 3]}}}]
    (is (= [0 1 2 3 64 65 66 67 128 129 130 131]
           (vec (hr/efference-apical-input tm-state ctx))))
    (is (empty? (vec (hr/efference-apical-input
                      {:params {:apical-input-size 0}} ctx))))
    (is (= [0 1 2 3]
           (vec (hr/efference-apical-input tm-state
                                           (assoc-in ctx [:hierarchy :goal-sdrs]
                                                     {0 [0 1 2 3]})))))))

(deftest tm-new-params-legacy-fallback-and-checkpoint
  (let [params {:column-count 4 :cells-per-column 2
                :basal-input-size 16 :apical-input-size 8
                :min-threshold 2 :activation-threshold 2
                :reduced-basal-threshold 2 :sample-size 8
                :initial-permanence 0.5 :connected-permanence 0.6
                :permanence-increment 0.1 :permanence-decrement 0.02
                :basal-predicted-segment-decrement 0.0
                :apical-predicted-segment-decrement 0.0
                :action-input-size 4 :action-min-threshold 2
                :apical-min-threshold 2 :apical-activation-threshold 3
                :seed 7}
        m (tm/sequence-memory params)
        block (ck/encode-tm m)
        back (ck/decode-tm (:meta block) (:data block))
        legacy (update m :params dissoc :action-min-threshold
                       :apical-min-threshold :apical-activation-threshold)
        legacy-block (ck/encode-tm legacy)
        legacy-back (ck/decode-tm (:meta legacy-block)
                                  (:data legacy-block))]
    (is (= 2 (long (get-in back [:params :action-min-threshold]))))
    (is (= 2 (long (get-in back [:params :apical-min-threshold]))))
    (is (= 3 (long (get-in back [:params :apical-activation-threshold]))))
    (is (nil? (get-in legacy-back [:params :action-min-threshold])))
    (is (nil? (get-in legacy-back [:params :apical-min-threshold])))
    (is (nil? (get-in legacy-back [:params :apical-activation-threshold])))
    (is (= (vec (:basal-potential-overlaps legacy))
           (vec (:basal-potential-overlaps legacy-back)))
        "legacy params without new keys still round-trip through checkpoint")))
