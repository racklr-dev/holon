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

(deftest learn-by-preserves-shock-state-across-periods
  (let [row {:level :country :channel :violence :stratum :active
             :q10 1.0 :q50 2.0 :q90 3.0 :actual 10.0}
        rows [row]
        spread {[:shock :country :violence] {:sd 0.8}}
        by (cal/learn-by :default spread rows {:shock-sd 0.5})
        expected (cal/learn-shock spread rows 0.5)
        sd-by (get-in by [[:shock :country :violence] :sd])
        sd-exp (get-in expected [[:shock :country :violence] :sd])]
    (is (not= 0.8 sd-exp) "test row moves the shock")
    (is (< (Math/abs (- (double sd-by) (double sd-exp))) 1e-12)
        (str "shock not decayed by spread learning: " sd-by " vs " sd-exp))
    (let [sp2 (cal/learn-spread spread rows)]
      (is (= 0.8 (get-in sp2 [[:shock :country :violence] :sd]))
          "learn-spread leaves shock entries untouched"))))

(deftest learn-spread-residual-ignores-unapplied-skew-shift
  (let [row {:level :country :channel :violence :stratum :active
             :q10 1.0 :q50 4.0 :q90 9.0 :actual 12.0}
        spread {[:country :violence :active]
                {:e2 4.0 :v 1.0 :n 4.0 :e2-up 4.0 :v-up 1.0 :n-up 4.0
                 :e2-lo 0.0 :v-lo 1.0 :n-lo 0.0}}
        {fshift :shift} (cal/spread-factors spread [:country :violence :active])
        sp (cal/learn-spread spread [row])
        s (get sp [:country :violence :active])
        e (- (Math/log1p 12.0) (Math/log1p 4.0))]
    (is (not (zero? (double fshift))) "test prior has nonzero skew shift")
    (is (< (Math/abs (- (double (:e2 s)) (+ 3.6 (* e e)))) 1e-12))
    (is (< (Math/abs (- (double (:e2-up s)) (+ 3.6 (* e e)))) 1e-12))
    (is (< (Math/abs (double (:e2-lo s))) 1e-12))))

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
