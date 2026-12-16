(ns holon.columns.temporal-memory-test
  "Ports of htmresearch's shared tests for ApicalTiebreakTemporalMemory:
  apical_tiebreak_test_base.py and sequence_memory_test_base.py (Numenta,
  AGPL-3.0), adapted to holon.columns.temporal-memory."
  (:require [clojure.set :as set]
            [clojure.test :refer [deftest is testing]]
            [holon.rng :as rng]
            [holon.columns.temporal-memory :as tm]))

(def ^:private n 2048)
(def ^:private w 40)

(defn- random-pattern
  ([rng] (random-pattern rng n w))
  ([rng size width] (vec (sort (rng/sample-indices rng size width)))))

(defn- noise
  "Deactivate w-flip bits of pattern and activate the same number of new bits
  in 0..size-1 (shared_tests noisy)."
  [rng pattern w-flip size]
  (let [p (set pattern)
        pv (vec p)
        removed (set (map #(nth pv %) (rng/sample-indices rng (count pv) w-flip)))
        base (set (remove removed p))]
    (loop [s base]
      (if (= (count s) (count p))
        (vec (sort s))
        (let [v (rng/next-int! rng size)]
          (if (or (contains? p v) (contains? s v))
            (recur s)
            (recur (conj s v))))))))

(defn- cols [cpc cells] (set (map #(quot (long %) cpc) cells)))
(defn- cell-set [cells] (set (vec cells)))

(defn- predicted-active-cells [model] (cell-set (tm/get-predicted-cells model)))
(defn- cell-set-of [a] (cell-set a))

(defn- predicted-active [model]
  (set/intersection (cell-set (tm/get-predicted-cells model))
                            (cell-set (tm/get-active-cells model))))
(defn- predicted-inactive [model]
  (set/difference (cell-set (tm/get-predicted-cells model))
                          (cell-set (tm/get-active-cells model))))
(defn- predicted-active-columns [model cpc]
  (let [p (cols cpc (tm/get-predicted-cells model))
        a (cols cpc (tm/get-active-cells model))]
    (set/intersection p a)))
(defn- bursting-columns [model cpc]
  (let [p (cols cpc (tm/get-predicted-cells model))
        a (cols cpc (tm/get-active-cells model))]
    (set/difference a p)))
(defn- predicted-inactive-columns [model cpc]
  (let [p (cols cpc (tm/get-predicted-cells model))
        a (cols cpc (tm/get-active-cells model))]
    (set/difference p a)))

;; --- apical tiebreak tests (pair memory) ----------------------------------------------------

(defn- pair-tm [overrides]
  (tm/pair-memory (merge {:column-count 2048
                          :basal-input-size 1000
                          :apical-input-size 1000
                          :cells-per-column 32
                          :initial-permanence 0.5
                          :connected-permanence 0.6
                          :min-threshold 25
                          :sample-size 30
                          :permanence-increment 0.1
                          :permanence-decrement 0.02
                          :basal-predicted-segment-decrement 0.0
                          :apical-predicted-segment-decrement 0.0
                          :activation-threshold 25
                          :seed 42}
                         overrides)))

(defn- pair-compute [model active-columns basal apical learn?]
  (tm/compute-pair model active-columns basal apical nil nil learn?))

(deftest apical-basal-input-required-for-predictions
  (let [r (rng/make-rng 101)
        model (pair-tm {})
        active-columns (random-pattern r)
        basal (random-pattern r 1000 w)
        apical (random-pattern r 1000 w)
        model (reduce (fn [m _] (pair-compute m active-columns basal apical true)) model (range 3))
        model (pair-compute model active-columns [] apical false)]
    (is (= (set active-columns) (bursting-columns model 32)))))

(deftest apical-basal-predictions-without-apical
  (let [r (rng/make-rng 102)
        model (pair-tm {})
        active-columns (random-pattern r)
        basal1 (random-pattern r 1000 w)
        basal2 (random-pattern r 1000 w)
        apical1 (random-pattern r 1000 w)
        apical2 (random-pattern r 1000 w)
        [model active1] (reduce (fn [[m _] _]
                                  (let [m (pair-compute m active-columns basal1 apical1 true)]
                                    [m (tm/get-active-cells m)]))
                                [model nil] (range 3))
        [model active2] (reduce (fn [[m _] _]
                                  (let [m (pair-compute m active-columns basal2 apical2 true)]
                                    [m (tm/get-active-cells m)]))
                                [model nil] (range 3))
        model (pair-compute model active-columns (into (set basal1) basal2) [] false)]
    (is (= (set/union (cell-set active1) (cell-set active2))
           (cell-set (tm/get-active-cells model))))))

(defn- learn3 [m active-columns basal apical]
  (reduce (fn [m _] (pair-compute m active-columns basal apical true)) m (range 3)))

(deftest apical-narrows-the-predictions
  (let [r (rng/make-rng 103)
        model (pair-tm {})
        active-columns (random-pattern r)
        basal1 (random-pattern r 1000 w)
        basal2 (random-pattern r 1000 w)
        apical1 (random-pattern r 1000 w)
        apical2 (random-pattern r 1000 w)
        m (-> model
              (learn3 active-columns basal1 apical1)
              (learn3 active-columns basal2 apical2))
        m (learn3 m active-columns basal1 apical1)
        active1 (tm/get-active-cells m)
        m (learn3 m active-columns basal2 apical2)
        active2 (tm/get-active-cells m)
        m (pair-compute m active-columns (into (set basal1) basal2) apical1 false)]
    (is (= (cell-set active1) (cell-set (tm/get-active-cells m))))))

(deftest union-of-feedback
  (let [r (rng/make-rng 104)
        model (pair-tm {})
        active-columns (random-pattern r)
        basals (vec (repeatedly 3 #(random-pattern r 1000 w)))
        apicals (vec (repeatedly 3 #(random-pattern r 1000 w)))
        m (reduce (fn [m [b ap]] (learn3 m active-columns b ap))
                  model (map vector basals apicals))
        [m active-cells] (reduce (fn [[m out] [b ap]]
                                   (let [m (learn3 m active-columns b ap)]
                                     [m (conj out (cell-set (tm/get-active-cells m)))]))
                                 [m []] (map vector basals apicals))
        m (pair-compute m active-columns
                        (into (set (nth basals 0)) (concat (nth basals 1) (nth basals 2)))
                        (into (set (nth apicals 0)) (nth apicals 1))
                        false)]
    (is (= (set/union (nth active-cells 0) (nth active-cells 1))
           (cell-set (tm/get-active-cells m))))))

;; --- basic sequence memory tests ------------------------------------------------------------

(defn- seq-params [overrides]
  (merge {:column-count n
          :cells-per-column 32
          :initial-permanence 0.5
          :connected-permanence 0.6
          :min-threshold 25
          :sample-size 30
          :permanence-increment 0.1
          :permanence-decrement 0.02
          :basal-predicted-segment-decrement 0.08
          :activation-threshold 25
          :seed 42
          :apical-input-size 0}
         overrides))

(defn- seq-compute [model active-columns learn?]
  (tm/compute model active-columns (long-array 0) nil learn?))

(deftest B1-basic-first-order-sequence
  (let [r (rng/make-rng 201)
        model (tm/sequence-memory (seq-params {:cells-per-column 1}))
        sequence (vec (repeatedly 100 #(random-pattern r)))
        model (reduce (fn [m _]
                        (let [m (reduce (fn [m p] (seq-compute m p true)) m sequence)]
                          (tm/reset m)))
                      model (range 2))]
    (loop [i 0 m model]
      (if (< i (count sequence))
        (let [m (seq-compute m (nth sequence i) false)]
          (when (pos? i)
            (is (= (cell-set (tm/get-predicted-cells m))
                   (cell-set (tm/get-active-cells m)))))
          (recur (inc i) m))
        (is true)))))

(deftest B5-first-order-with-32-cells
  (let [r (rng/make-rng 202)
        model (tm/sequence-memory (seq-params {}))
        sequence (vec (repeatedly 100 #(random-pattern r)))
        model (reduce (fn [m _]
                        (let [m (reduce (fn [m p] (seq-compute m p true)) m sequence)]
                          (tm/reset m)))
                      model (range 2))]
    (loop [i 0 m model]
      (if (< i (count sequence))
        (let [m (seq-compute m (nth sequence i) false)]
          (when (pos? i)
            (is (= (cell-set (tm/get-predicted-cells m))
                   (cell-set (tm/get-active-cells m)))))
          (recur (inc i) m))
        (is true)))))

(deftest B7-B8-slow-learning
  (doseq [cpc [1 32]]
    (let [r (rng/make-rng 203)
          model (tm/sequence-memory (seq-params {:cells-per-column cpc
                                                 :initial-permanence 0.2
                                                 :connected-permanence 0.7
                                                 :permanence-increment 0.2}))
          sequence (vec (repeatedly 100 #(random-pattern r)))
          model (reduce (fn [m _]
                          (let [m (reduce (fn [m p] (seq-compute m p true)) m sequence)]
                            (tm/reset m)))
                        model (range 4))]
      (loop [i 0 m model]
        (if (< i (count sequence))
          (let [m (seq-compute m (nth sequence i) false)]
            (when (pos? i)
              (is (= (cell-set (tm/get-predicted-cells m))
                     (cell-set (tm/get-active-cells m)))))
            (recur (inc i) m))
          (is true))))))

(deftest B9-not-enough-training
  (let [r (rng/make-rng 204)
        model (tm/sequence-memory (seq-params {:initial-permanence 0.2
                                               :connected-permanence 0.7
                                               :permanence-increment 0.2}))
        sequence (vec (repeatedly 100 #(random-pattern r)))
        model (reduce (fn [m _]
                        (let [m (reduce (fn [m p] (seq-compute m p true)) m sequence)]
                          (tm/reset m)))
                      model (range 3))]
    (loop [i 0 m model]
      (if (< i (count sequence))
        (let [m (seq-compute m (nth sequence i) false)]
          (when (pos? i)
            (is (empty? (cell-set (tm/get-predicted-cells m))))
            (is (= (* w 32) (count (tm/get-active-cells m)))))
          (recur (inc i) m))
        (is true)))))

(deftest B11-spatial-noise-in-inference
  (let [r (rng/make-rng 205)
        model (tm/sequence-memory (seq-params {}))
        sequence (vec (repeatedly 100 #(random-pattern r)))
        model (reduce (fn [m _]
                        (let [m (reduce (fn [m p] (seq-compute m p true)) m sequence)]
                          (tm/reset m)))
                      model (range 2))]
    (loop [i 0 m model]
      (if (< i (count sequence))
        (let [p (noise r (nth sequence i) 3 n)
              m (seq-compute m p false)]
          (when (pos? i)
            (is (= (- w 3) (count (predicted-active m))))
            (is (= 3 (count (predicted-inactive m))))
            (is (= 3 (count (bursting-columns m 32)))))
          (recur (inc i) m))
        (is true)))))

(deftest H2-shared-subsequence-in-the-middle
  (let [r (rng/make-rng 206)
        model (tm/sequence-memory (seq-params {}))
        shared (vec (repeatedly 5 #(random-pattern r)))
        mk-seq (fn [] (vec (concat (repeatedly 10 #(random-pattern r))
                                   shared
                                   (repeatedly 5 #(random-pattern r)))))
        sequences [(mk-seq) (mk-seq)]
        model (reduce (fn [m _]
                        (let [m (reduce (fn [m seq]
                                          (let [m (reduce (fn [m p] (seq-compute m p true)) m seq)]
                                            (tm/reset m)))
                                        m sequences)]
                          m))
                      model (range 20))]
    (doseq [seq sequences]
      (loop [i 0 m model]
        (if (< i (count seq))
          (let [m (seq-compute m (nth seq i) false)]
            (when (pos? i)
              (is (= (cell-set (tm/get-predicted-cells m))
                     (cell-set (tm/get-active-cells m)))))
            (recur (inc i) m))
          (is true))))))

(deftest H3-shared-subsequence-at-the-beginning
  (let [r (rng/make-rng 207)
        model (tm/sequence-memory (seq-params {}))
        shared (vec (repeatedly 5 #(random-pattern r)))
        sequences [(vec (concat shared (repeatedly 15 #(random-pattern r))))
                   (vec (concat shared (repeatedly 15 #(random-pattern r))))]
        model (reduce (fn [m _]
                        (reduce (fn [m seq]
                                  (let [m (reduce (fn [m p] (seq-compute m p true)) m seq)]
                                    (tm/reset m)))
                                m sequences))
                      model (range 20))]
    (doseq [seq sequences]
      (loop [i 0 m model]
        (if (< i (count seq))
          (let [m (seq-compute m (nth seq i) false)]
            (when (pos? i)
              (if (= i 5)
                (do
                  (is (set/subset? (cell-set (tm/get-active-cells m))
                                           (cell-set (tm/get-predicted-cells m))))
                  (is (> (count (tm/get-predicted-cells m)) (count (tm/get-active-cells m)))))
                (is (= (cell-set (tm/get-predicted-cells m))
                       (cell-set (tm/get-active-cells m))))))
            (recur (inc i) m))
          (is true))))))

(deftest cell-death-fault-tolerance
  (testing "killing cells mid-training degrades gracefully and recovers"
    (let [r (rng/make-rng 208)
          model (tm/sequence-memory (seq-params {}))
          shared (vec (repeatedly 5 #(random-pattern r)))
          sequences [(vec (concat (repeatedly 10 #(random-pattern r))
                                  shared
                                  (repeatedly 5 #(random-pattern r))))
                     (vec (concat (repeatedly 10 #(random-pattern r))
                                  shared
                                  (repeatedly 5 #(random-pattern r))))]
          train-pass (fn [m]
                       (reduce (fn [m seq]
                                 (let [m (reduce (fn [m p] (seq-compute m p true)) m seq)]
                                   (tm/reset m)))
                               m sequences))
          model (reduce (fn [m _] (train-pass m)) model (range 10))
          model (tm/kill-cells! model 0.4)]
      (loop [i 0 m (train-pass model)]
        (if (< i 20)
          (let [m (seq-compute m (nth (first sequences) i) false)]
            (recur (inc i) m))
          (is true))))))
