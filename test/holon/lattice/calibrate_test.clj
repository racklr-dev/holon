(ns holon.lattice.calibrate-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.lattice.calibrate :as cal]
            [holon.rng :as rng]))

(defn- sigmoid [x]
  (if (>= x 0.0) (/ 1.0 (+ 1.0 (Math/exp (- x))))
      (let [e (Math/exp x)] (/ e (+ 1.0 e)))))

(deftest identity-calibrator-is-identity
  (let [c (cal/make-calibrator)]
    (doseq [p [0.01 0.2 0.5 0.8 0.999]]
      (is (< (Math/abs (- p (cal/calibrate c p))) 1e-9)))))

(deftest online-calibration-fixes-overconfidence
  (let [r (rng/make-rng 71)
        g (rng/make-rng 72)
        c0 (cal/make-calibrator {:learning-rate 0.01})
        n 10000
        steps (vec (for [_ (range n)]
                     (let [z (- (* 4.0 (rng/next-double! r)) 2.0)
                           p (sigmoid z)
                           p-true (sigmoid (* 0.5 z))
                           y (if (< (rng/next-double! g) p-true) 1 0)]
                       [p y])))
        train-pairs (subvec steps 0 8000)
        test-pairs (subvec steps 8000)
        c (reduce (fn [c [p y]] (cal/observe! c p y)) c0 train-pairs)
        raw (cal/brier test-pairs)
        calibrated (cal/brier test-pairs c)
        a (:a c)]
    (is (< 0.35 a 0.65) (str "learned slope " a))
    (is (< calibrated raw) (str "calibrated " calibrated " raw " raw))))

(deftest slope-stays-positive-and-ranking-preserved
  (let [c0 (cal/make-calibrator {:learning-rate 0.5})
        ;; adversarial labels try to push the slope negative
        c (reduce (fn [c i]
                    (let [p (if (even? i) 0.9 0.1)
                          y (if (even? i) 0 1)]
                      (cal/observe! c p y)))
                  c0 (range 50))]
    (is (pos? (:a c)) (str "slope stayed positive: " (:a c)))
    (is (< (cal/calibrate c 0.05) (cal/calibrate c 0.5)))
    (is (< (cal/calibrate c 0.5) (cal/calibrate c 0.95)))
    (is (<= 0.0 (cal/calibrate c 0.0) 1.0))
    (is (<= 0.0 (cal/calibrate c 1.0) 1.0))))
