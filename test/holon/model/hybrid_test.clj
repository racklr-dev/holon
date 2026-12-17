(ns holon.model.hybrid-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.controller :as ctl]
            [holon.lattice.calibrate :as cal]
            [holon.experts.blend :as blend]
            [holon.memory.gla :as gla]
            [holon.model.hybrid :as hybrid]))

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
  (let [h0 (hybrid/make-hybrid {:vocab 6 :seed 61})
        [_ base] (hybrid/step-token h0 nil [] 0 false)
        [_ flat] (hybrid/step-token h0 nil [] 0 false {:mix-temperature 2.0})
        h-cal (hybrid/make-hybrid {:vocab 6 :seed 61
                                   :calibrator (cal/make-calibrator {:a 2.5 :b 0.4})})
        [_ calinfo] (hybrid/step-token h-cal nil [] 0 false)
        energy (fn [^doubles p]
                 (loop [i 0 s 0.0]
                   (if (< i (alength p)) (recur (inc i) (+ s (* (aget p i) (aget p i)))) s)))]
    (is (not= (vec (:mix base)) (vec (:mix flat))))
    (is (< (energy ^doubles (:mix flat)) (energy ^doubles (:mix base)))
        "higher temperature flattens the issued distribution")
    (is (not= (vec (:mix base)) (vec (:mix calinfo))))
    (is (not= (:pre-calibration-confidence calinfo) (:calibrated-confidence calinfo)))
    (is (number? (:burst-rate calinfo)))
    (is (= (vec (:mix base)) (vec (:mix (second (hybrid/step-token h0 nil [] 0 false))))))
    (is (number? (:pre-calibration-confidence base)))
    (is (number? (:calibrated-confidence base)))))
