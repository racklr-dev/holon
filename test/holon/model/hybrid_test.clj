(ns holon.model.hybrid-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.controller :as ctl]
            [holon.lattice.calibrate :as cal]
            [holon.experts.blend :as blend]
            [holon.memory.gla :as gla]
            [holon.model.hybrid :as hybrid]
            [holon.model.unified]))

(deftest hybrid-leans-on-the-expert-that-can-use-context
  (testing "on context-dependent sequences a transition-only delta memory cannot
            resolve the branch, so the pool shifts weight to the temporal-memory
            expert and the hybrid beats the delta expert alone"
    (let [seqs [[0 1 2 3 4 5 0 1 2 3 4 5]
                [0 1 2 4 5 3 0 1 2 4 5 3]]
          h0 (hybrid/make-hybrid {:vocab 6 :seed 61})
          h (hybrid/train h0 seqs 25)
          ev (hybrid/evaluate h seqs)
          w (blend/weights (:pool h))]
      (is (> (aget w 0) 0.7) (str "TM weight " (aget w 0) " delta weight " (aget w 1)))
      (is (< (aget w 1) 0.3) (str "delta weight " (aget w 1)))
      (is (< (:hybrid-loss ev) (:delta-loss ev))
          (str "hybrid loss " (:hybrid-loss ev) " delta loss " (:delta-loss ev)))
      (is (<= (:hybrid-loss ev) (+ (:tm-loss ev) 1e-9))
          (str "hybrid loss " (:hybrid-loss ev) " tm loss " (:tm-loss ev)))
      (is (> (:accuracy ev) 0.85) (str "hybrid accuracy " (:accuracy ev))))))

(deftest hybrid-can-pool-a-pretrained-gla-expert
  (let [seqs [[0 1 2 3 4 5 0 1 2 3 4 5]
              [0 1 2 4 5 3 0 1 2 4 5 3]
              [5 4 3 2 1 0 5 4 3 2 1 0]]
        gla-model (reduce (fn [m _]
                            (reduce (fn [m s]
                                      (:model (gla/train-step! m s {:lr 0.05})))
                                    m seqs))
                          (gla/init-model {:vocab 6 :d-in 8 :d-k 6 :d-v 4 :seed 5})
                          (range 300))
        h0 (hybrid/make-hybrid {:vocab 6 :seed 61 :gla gla-model})
        h (hybrid/train h0 seqs 25)
        ev (hybrid/evaluate h seqs)
        w (blend/weights (:pool h))]
    (is (= 3 (alength w)))
    (is (>= (aget w 2) 0.5) (str "GLA weight " (aget w 2) " weights " (vec w)))
    (is (<= (:hybrid-loss ev) (+ (:gla-loss ev) 1e-9))
        (str "hybrid " (:hybrid-loss ev) " gla " (:gla-loss ev)))
    (is (> (:accuracy ev) 0.9) (str "accuracy " (:accuracy ev)))))

(deftest controller-restricts-the-active-expert-set
  (let [seqs [[0 1 2 3 4 5 0 1 2 3 4 5]
              [0 1 2 4 5 3 0 1 2 4 5 3]
              [5 4 3 2 1 0 5 4 3 2 1 0]]
        gla-model (reduce (fn [m _]
                            (reduce (fn [m s]
                                      (:model (gla/train-step! m s {:lr 0.05})))
                                    m seqs))
                          (gla/init-model {:vocab 6 :d-in 8 :d-k 6 :d-v 4 :seed 5})
                          (range 300))
        controller (ctl/make-controller {:max-experts 1 :uncertainty-weight 0.0 :cost-weight 0.0})
        h0 (hybrid/make-hybrid {:vocab 6 :seed 61 :gla gla-model :controller controller})
        h (hybrid/train h0 seqs 25)
        ev (hybrid/evaluate h seqs)
        w (blend/weights (:pool h))]
    (is (= 1.0 (:mean-active ev)) "only one expert runs per token under the budget")
    (is (>= (aget w 2) 0.5) (str "GLA weight " (aget w 2)))
    (is (> (:accuracy ev) 0.9) (str "accuracy " (:accuracy ev)))
    (is (<= (:hybrid-loss ev) (+ (:gla-loss ev) 1e-9))
        (str "hybrid " (:hybrid-loss ev) " gla " (:gla-loss ev)))))

(deftest controller-sweeps-scale-with-prediction-uncertainty
  (let [controller (ctl/make-controller {:max-sweeps 3 :sweep-threshold 0.2})
        h0 (hybrid/make-hybrid {:vocab 6 :seed 61 :controller controller})
        [_ info] (hybrid/step-token h0 nil [] 0 false)
        sweeps (:sweeps info)]
    (is (<= 1 sweeps 3))
    (is (pos? (:uncertainty info)))
    (is (> sweeps 1) (str "uniform early prediction spends extra sweeps: " sweeps))
    (let [h1 (hybrid/train h0 [[0 1 2 3 4 5 0 1 2 3 4 5]] 20)
          [_ info2] (hybrid/step-token h1 nil [] 0 false)]
      (is (<= 1 (:sweeps info2) 3))
      (is (<= 1 (:sweeps info2) (long (:max-sweeps controller)))))))


(deftest temperature-and-calibrator-change-issued-mixture
  (let [seqs [[0 1 2 3 4 5 0 1 2 3 4 5]
              [0 1 2 4 5 3 0 1 2 4 5 3]
              [5 4 3 2 1 0 5 4 3 2 1 0]]
        fresh (fn [] (hybrid/train (hybrid/make-hybrid {:vocab 6 :seed 61}) seqs 30))
        advance (fn [h tok] (first (hybrid/step-token h nil [] tok false)))
        h-base (fresh)
        h-flat (fresh)
        h-cal (assoc (fresh) :calibrator (cal/make-calibrator {:a 0.3 :b -1.0}))
        prefix [0 1 2 3 4]
        run-prefix (fn [h]
                     (reduce (fn [h tok]
                               (second (hybrid/step-token h nil prefix tok false)))
                             h prefix))
        [_ base] (hybrid/step-token (reduce advance h-base prefix) nil prefix 5 false)
        [_ flat] (hybrid/step-token (reduce advance h-flat prefix) nil prefix 5 false
                                    {:mix-temperature 2.0})
        energy (fn [^doubles p]
                 (loop [i 0 s 0.0]
                   (if (< i (alength p)) (recur (inc i) (+ s (* (aget p i) (aget p i)))) s)))
        max-prob (fn [^doubles p]
                   (loop [i 0 m 0.0] (if (< i (alength p)) (recur (inc i) (max m (aget p i))) m)))]
    (is (> (max-prob ^doubles (:mix base)) 0.5)
        "the trained mixture used in the test is non-uniform")
    (is (not= (vec (:mix base)) (vec (:mix flat))))
    (is (< (energy ^doubles (:mix flat)) (energy ^doubles (:mix base)))
        "higher temperature flattens the issued distribution")
    (is (< (max-prob ^doubles (:mix flat)) (max-prob ^doubles (:mix base))))
    ;; low-q calibrator must preserve the argmax across contexts
    (doseq [tok (range 6)]
      (let [h-prefix (reduce advance h-cal prefix)
            [_ info] (hybrid/step-token h-prefix nil prefix tok false)
            argmax (fn [^doubles p]
                     (loop [i 1 bi 0 bv (aget p 0)]
                       (if (< i (alength p))
                         (if (> (aget p i) bv) (recur (inc i) i (aget p i)) (recur (inc i) bi bv))
                         bi)))]
        (is (= (argmax ^doubles (:pre-calibration-mix info))
               (argmax ^doubles (:mix info)))
            (str "low-q calibration flipped argmax for token " tok))
        (is (not= (:pre-calibration-confidence info) (:calibrated-confidence info)))))))

(deftest native-mixture-helpers-match-reference-values
  (let [h0 (hybrid/make-hybrid {:vocab 6 :seed 61 :calibrator (cal/make-calibrator {})})
        seq [0 1 2 3 4 5 0 1 2 3 4 5]
        [h1] (hybrid/run-sequence h0 seq 3)
        info (loop [i 0 h h1 prev 4 ctx [0 1 2] last-info nil]
               (if (< i 12)
                 (let [[h' info] (hybrid/step-token h prev ctx (nth seq i) true)]
                   (recur (inc i) h' (nth seq i) (conj ctx (nth seq i)) info))
                 last-info))
        expected [0.05528714586929885 0.029378120138051807 0.029378120138051807
                  0.029378120138051807 0.029378120138051807 0.8272003735784937]]
    (doseq [[e a] (map vector expected (vec ^doubles (:mix info)))]
      (is (< (Math/abs (- (double e) (double a))) 1e-12)))))

(deftest private-helper-non-finite-behavior-matches-clojure-semantics
  (let [max-prob (var-get #'holon.model.hybrid/max-prob)
        apply-temp (var-get #'holon.model.hybrid/apply-temperature)
        recal (var-get #'holon.model.hybrid/recalibrate-top)
        smix (var-get #'holon.model.hybrid/selected-mix)
        nan-probs (double-array [0.2 Double/NaN 0.5])
        inf-probs (double-array [0.2 Double/POSITIVE_INFINITY 0.5])
        ninf-probs (double-array [0.2 Double/NEGATIVE_INFINITY 0.5])]
    (is (not= (max-prob nan-probs) (max-prob nan-probs)))
    (is (= Double/POSITIVE_INFINITY (max-prob inf-probs)))
    (is (= 0.5 (max-prob ninf-probs)))
    (let [out (apply-temp nan-probs 2.0)]
      (is (every? #(not= % %) (vec out))))
    (let [out (apply-temp inf-probs 2.0)]
      (is (zero? (aget out 0)))
      (is (not= (aget out 1) (aget out 1)))
      (is (zero? (aget out 2))))
    (let [out (apply-temp ninf-probs 0.5)]
      (is (< (Math/abs (- 0.13793103448275862 (aget out 0))) 1e-15))
      (is (zero? (aget out 1)))
      (is (< (Math/abs (- 0.8620689655172413 (aget out 2))) 1e-15)))
    (let [out (recal nan-probs 0.7)]
      (is (< (Math/abs (- 0.12 (aget out 0))) 1e-12))
      (is (not= (aget out 1) (aget out 1)))
      (is (< (Math/abs (- 0.7 (aget out 2))) 1e-12)))
    (let [out (recal nan-probs Double/NaN)]
      (is (every? #(not= % %) (vec out))))
    (let [out (recal inf-probs 0.7)]
      (is (< (Math/abs (- 0.2 (aget out 0))) 1e-15))
      (is (= Double/POSITIVE_INFINITY (aget out 1)))
      (is (< (Math/abs (- 0.5 (aget out 2))) 1e-15)))
    (let [out (recal ninf-probs 0.7)]
      (is (< (Math/abs (- 0.12 (aget out 0))) 1e-12))
      (is (= Double/NEGATIVE_INFINITY (aget out 1)))
      (is (< (Math/abs (- 0.7 (aget out 2))) 1e-12)))
    (let [experts [(double-array [0.2 0.3 0.5])
                   (double-array [0.1 0.2 0.7])
                   (double-array [0.3 0.3 0.4])]]
      (let [out (smix (double-array [0.3 Double/NaN 0.5]) experts [0 1 2] 3)]
        (is (every? #(not= % %) (vec out))))
      (let [out (smix (double-array [0.3 Double/POSITIVE_INFINITY 0.5]) experts [0 1 2] 3)]
        (is (every? #(not= % %) (vec out))))
      (let [out (smix (double-array [0.0 0.0 0.0]) experts [0 1 2] 3)]
        (is (< (Math/abs (- (/ 1.0 3.0) (aget out 0))) 1e-15))))))


(deftest pool-options-thread-through-hybrid-and-unified
  (is (= {:discount 0.995 :temper 1.0} (hybrid/pool-options {})))
  (is (= {:discount 0.9 :temper 0.25} (hybrid/pool-options {:pool-discount 0.9 :pool-temper 0.25})))
  (let [h0 (hybrid/make-hybrid {:vocab 6 :seed 61})
        h1 (hybrid/make-hybrid {:vocab 6 :seed 61 :pool-temper 0.5 :pool-discount 0.9})]
    (is (= 0.995 (:discount (:pool h0))))
    (is (= 1.0 (:temper (:pool h0))))
    (is (= 0.9 (:discount (:pool h1))))
    (is (= 0.5 (:temper (:pool h1))))
    (let [u0 (holon.model.unified/make-unified {:hybrid-opts {:vocab 6 :seed 61 :pool-temper 0.25 :pool-discount 0.92}})]
      (is (= 0.92 (get-in u0 [:hybrid :pool :discount])))
      (is (= 0.25 (get-in u0 [:hybrid :pool :temper]))))))
