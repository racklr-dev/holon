(ns holon.sequence-bench-test
  "Capability tests T1/T2 from the proposal: high-order sequence learning,
  multiple predictions on branching sequences, adaptation after the stream's
  rules change, and fault tolerance (cell death) on the benchmark stream.
  Ported from htmresearch's sequence_simulations.py and the paper's figures."
  (:require [clojure.set :as set]
            [clojure.test :refer [deftest is testing]]
            [holon.bench.sequences :as bench]
            [holon.columns.temporal-memory :as tm]
            [holon.rng :as rng]))

(defn- moving-acc [accs from to]
  (let [xs (subvec (vec accs) from to)]
    (/ (reduce + xs) (count xs))))

(deftest T1-high-order-online-learning
  (let [r (rng/make-rng 42)
        model (bench/new-benchmark-tm {})
        iterations 1200
        {:keys [model accuracies]} (bench/run-stream model r iterations
                                                     {:switchover 10000 :w 40 :n 2048})]
    (testing "predictions become accurate on the high-order sequences (random vectors cap the average)"
      (let [early (moving-acc accuracies 0 200)
            late (moving-acc accuracies 800 1200)]
        (is (> late early))
        ;; 9 of every 15 vectors are random (unpredictable) and 10 of 15 are
        ;; unpredicted in a perfect model (5 of 6 letters follow another), so
        ;; the theoretical ceiling is 5/15 = 0.333; 0.25 is 75% of it.
        (is (> late 0.25) (str "late accuracy " late))))
    (testing "learned transitions are exact on clean sequences (no burst after first symbol)"
      ;; after training, replay a known sequence from the learned set and check
      ;; predictions match the next symbol's columns
      (let [seq (mapv #(bench/letter-sdr % 40) "XABCDE")
            r2 (rng/make-rng 99)
            model (bench/new-benchmark-tm {:seed 99})
            {:keys [model]} (bench/run-stream model r2 1200 {:switchover 10000 :w 40 :n 2048})
            cpc (tm/get-cells-per-column model)
            cols (fn [cells] (set (map #(quot (long %) cpc) (vec cells))))
            m (tm/reset model)
            hits
            (loop [i 0 m m hits []]
              (if (< i (count seq))
                (let [m (tm/compute m (nth seq i) (long-array 0) nil false)
                      pred (cols (tm/get-next-predicted-cells m))]
                  (if (< i (dec (count seq)))
                    (recur (inc i) m
                           (conj hits (set/subset? (set (vec (nth seq (inc i)))) pred)))
                    (recur (inc i) m hits)))
                hits))]
        (is (>= (count (filter true? hits)) 4)
            (str "replayed sequence transition predictions (XABCDE): " hits))))))

(deftest T2-rule-switch-recovery
  (let [r (rng/make-rng 43)
        model (bench/new-benchmark-tm {})
        iterations 2100
        switchover 800
        {:keys [model accuracies switch-step]}
        (bench/run-stream model r iterations {:switchover switchover :w 40 :n 2048})
        accs (vec accuracies)
        sw (long switch-step)
        before (moving-acc accs (- sw 300) sw)
        after (moving-acc accs sw (min (count accs) (+ sw 150)))
        recovered (moving-acc accs (- (count accs) 350) (count accs))]
    (is (> before 0.24) (str "accuracy before switch " before))
    (is (< after (* 0.85 before))
        (str "accuracy drops when the sequences change: " after " vs " before))
    (is (> recovered (* 0.8 before))
        (str "recovers after switch: " recovered " vs " before))))

(deftest T1-branching-predictions-stay-ambiguous-until-disambiguated
  (testing "two sequences share a prefix; all continuations are predicted at the branch point,
            then collapse once the disambiguating symbol arrives"
    (let [r (rng/make-rng 44)
          model (tm/sequence-memory (bench/benchmark-params {}))
          encode (fn [s] (mapv #(bench/letter-sdr % 40) s))
          seq1 (encode "ABCDEFGH")
          seq2 (encode "ABCDWXYZ")
          run-seq (fn [m pats]
                    (reduce (fn [m pat] (tm/compute m pat (long-array 0) nil true))
                            m pats))
          train-pass (fn [m] (-> m (run-seq seq1) tm/reset (run-seq seq2) tm/reset))
          model (reduce (fn [m _] (train-pass m)) model (range 20))
          cpc (tm/get-cells-per-column model)
          cols (fn [m cells] (set (map #(quot (long %) cpc) (vec cells))))
          ;; replay prefix A B C D with no learning; check prediction before symbol 5
          replay (fn [m seq upto]
                   (reduce (fn [m i]
                             (tm/compute m (nth seq i) (long-array 0) nil false))
                           m (range upto)))
          m4 (replay model seq1 4)                ; A B C D seen; prediction is for next
          pred4 (cols m4 (tm/get-next-predicted-cells m4))
          next1 (set (vec (nth seq1 4)))          ; E columns
          next2 (set (vec (nth seq2 4)))          ; W columns
          m5 (replay m4 seq1 5)]                  ; E arrives (active); prediction now for F
      ;; predicted columns at the branch point include both E and W columns
      (is (set/subset? next1 pred4) (str "pred " pred4 " next1 " next1))
      (is (set/subset? next2 pred4) (str "pred " pred4 " next2 " next2))
      ;; after E is observed, the prediction narrows to the seq1 continuation F
      (let [cols5 (cols m5 (tm/get-active-cells m5))
            pred5 (cols m5 (tm/get-next-predicted-cells m5))
            f-col (set (vec (nth seq1 5)))
            x-col (set (vec (nth seq2 5)))]
        (is (not (some pred5 x-col)))
        (is (set/subset? f-col pred5))))))

(deftest T2-cell-death-on-benchmark-stream
  (testing "60% cell death mid-stream drops accuracy, which recovers by relearning
            (htmresearch reports little impact up to 40%; our own 40% runs show ~no drop)"
    (let [r (rng/make-rng 45)
          model (bench/new-benchmark-tm {})
          iterations 1600
          kill-at 700
          {:keys [accuracies kill-step]}
          (loop [i 0 m model accs [] kill-step nil]
            (if (< i iterations)
              (let [kill-now? (= i kill-at)
                    kill-step (if kill-now? (count accs) kill-step)
                    m (if kill-now? (tm/kill-cells! m 0.6) m)
                    res (bench/stream-step m r i {:switchover 10000 :w 40 :n 2048})]
                (recur (inc i) (:model res) (into accs (:accuracies res)) kill-step))
              {:accuracies accs :kill-step kill-step}))
          accs (vec accuracies)
          ks (long kill-step)
          before (moving-acc accs (- ks 300) ks)
          after (moving-acc accs ks (min (count accs) (+ ks 150)))
          recovered (moving-acc accs (- (count accs) 350) (count accs))]
      (is (> before 0.24) (str "before kill " before))
      (is (< after (* 0.85 before)) (str "accuracy drops when 60% of cells die: " after " vs " before))
      (is (> recovered (* 0.75 before))
          (str "accuracy recovers with remaining cells: " recovered " vs " before)))))

(deftest add-noise-works-and-stream-step-accepts-noise
  (let [vecs [(long-array [0 2 4 6]) (long-array [1 3 5 7])]]
    (testing "percent 0 leaves vectors unchanged"
      (is (= (mapv vec vecs)
             (mapv vec (bench/add-noise (rng/make-rng 1) vecs 0.0 16)))))
    (testing "percent 1 replaces active bits with valid sorted unique bits"
      (let [out (bench/add-noise (rng/make-rng 2) vecs 1.0 16)]
        (is (= 2 (count out)))
        (doseq [v out]
          (is (every? #(<= 0 % 15) v))
          (is (= (vec (sort (distinct v))) (vec v))))))
    (testing "the stream step runs with noise enabled"
      (let [r (rng/make-rng 3)
            model (bench/new-benchmark-tm {:seed 3 :column-count 64 :cells-per-column 4
                                           :w 4 :n 64})
            res (bench/stream-step model r 3 {:switchover 100 :w 4 :n 64 :noise 0.5})]
        (is (seq (:accuracies res)))
        (is (every? #(<= 0.0 % 1.0) (:accuracies res)))))))
