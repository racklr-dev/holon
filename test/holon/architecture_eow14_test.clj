(ns holon.architecture-eow14-test
  (:require [clojure.set :as set]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.hierarchy :as h]
            [holon.agent.hierarchy-goals :as goals]
            [holon.agent.hierarchy-runtime :as hr]
            [holon.columns.temporal-memory :as tm]))

(defn- allocate-options [n]
  (reduce (fn [[reg acc] i]
            (let [[reg' bits] (goals/ensure-goal-sdr reg [:option :rel :opt i])]
              [reg' (assoc acc i bits)]))
          [(goals/empty-registry 64 4) {}]
          (range n)))

(deftest encoded-option-slots-are-disjoint-four-bit-codes
  (let [[reg codes] (allocate-options 16)]
    (is (= 16 (count codes)))
    (is (every? #(= 4 (count %)) (vals codes)))
    (is (= [0 1 2 3] (codes 0)))
    (is (= [4 5 6 7] (codes 1)))
    (is (= [8 9 10 11] (codes 2)))
    (is (= [60 61 62 63] (codes 15)))
    (is (= (set (range 64)) (set (apply concat (vals codes))))
        "sixteen 4-bit option codes tile the 64-bit goal block")
    (doseq [i (range 16) j (range (inc i) 16)]
      (is (empty? (set/intersection (set (codes i)) (set (codes j))))
          (str "slots " i " and " j " are disjoint")))
    (is (= reg (clojure.edn/read-string (pr-str reg))))))

(deftest apical-level-bands-are-disjoint-and-follow-block-width
  (let [[reg codes] (allocate-options 3)
        [reg4 _] (goals/ensure-goal-sdr reg :slot4)
        size 256
        b0 (codes 0)
        b1 (codes 1)
        b2 (codes 2)
        b4 (goals/encode-slot-bits reg4 4)
        a0 (goals/level-apical-bits reg 0 b0 size)
        a1 (goals/level-apical-bits reg 1 b1 size)
        a2 (goals/level-apical-bits reg 2 b2 size)
        a1-slot4 (goals/level-apical-bits reg 1 b4 size)
        a2-slot0 (goals/level-apical-bits reg 2 b0 size)
        tm-state {:params {:apical-input-size size}}
        ctx {:hierarchy {:goal-ids reg
                         :goal-sdrs {0 b0 1 b1 2 b2}}}
        out (vec (hr/efference-apical-input tm-state ctx))
        c0 (h/make-coordinator {:config {} :actions 2})
        c1 (-> c0
               (assoc :goal-ids reg)
               (assoc-in [:goal-sdrs 0] b0)
               (assoc-in [:goal-sdrs 1] b1)
               (assoc-in [:goal-sdrs 2] b2))
        c2 (h/restore (h/snapshot c1))]
    (is (= [0 1 2 3] a0))
    (is (= [68 69 70 71] a1))
    (is (= [136 137 138 139] a2))
    (is (= [80 81 82 83] a1-slot4)
        "Level1 slot 4 stays in Level1's full-width band")
    (is (= [128 129 130 131] a2-slot0)
        "Level2 slot 0 stays in Level2's full-width band")
    (is (empty? (set/intersection (set a1-slot4) (set a2-slot0))))
    (is (empty? (set/intersection (set a0) (set a1))))
    (is (empty? (set/intersection (set a0) (set a2))))
    (is (empty? (set/intersection (set a1) (set a2))))
    (is (= (vec (sort (concat a0 a1 a2))) out))
    (is (every? #(and (<= 0 (long %)) (< (long %) size)) out))
    (is (= {0 b0 1 b1 2 b2} (:goal-sdrs c2)))
    (is (= (:goal-ids c1) (:goal-ids c2)))
    (is (= out (vec (hr/efference-apical-input tm-state {:hierarchy c2}))))))

(defn- apical-goal-model []
  (tm/pair-memory
   {:column-count 4 :cells-per-column 2
    :basal-input-size 16 :apical-input-size 64
    :min-threshold 10 :activation-threshold 13
    :reduced-basal-threshold 13 :sample-size 8
    :initial-permanence 0.5 :connected-permanence 0.6
    :permanence-increment 0.1 :permanence-decrement 0.02
    :basal-predicted-segment-decrement 0.0
    :apical-predicted-segment-decrement 0.0
    :apical-min-threshold 2 :apical-activation-threshold 3
    :seed 7}))

(deftest disjoint-option-codes-do-not-cross-activate-or-match
  (let [[_ codes] (allocate-options 3)
        cols (long-array [0 1 2])
        basal (long-array (range 8))
        step (fn [m goal]
               (tm/compute-pair m cols basal (long-array goal) nil nil false))
        m (reduce (fn [m _]
                    (tm/compute-pair m cols basal
                                     (long-array (codes 0)) nil nil true))
                  (apical-goal-model) (range 6))
        res0 (step m (codes 0))
        res1 (step m (codes 1))
        res2 (step m (codes 2))]
    (is (seq (tm/get-matching-apical-segments res0)))
    (is (seq (tm/get-active-apical-segments res0)))
    (is (empty? (tm/get-matching-apical-segments res1))
        "Option 1 cannot match Option 0 apical segments")
    (is (empty? (tm/get-active-apical-segments res1))
        "Option 1 cannot activate Option 0 apical segments")
    (is (empty? (tm/get-matching-apical-segments res2))
        "Option 2 cannot match Option 0 apical segments")
    (is (empty? (tm/get-active-apical-segments res2))
        "Option 2 cannot activate Option 0 apical segments")))
