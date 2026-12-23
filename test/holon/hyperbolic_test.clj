(ns holon.hyperbolic-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.hyperbolic.geometry :as g]
            [holon.hyperbolic.space :as sp]
            [holon.hyperbolic.pages :as pg]
            [holon.hyperbolic.contract :as ct]
            [holon.hyperbolic.dynamics :as dy]
            [holon.hyperbolic.train :as tr]))

(defn- v [& xs] (double-array xs))

(deftest geometry-identities
  (testing "dist symmetric and zero on diagonal"
    (let [u (v 0.1 0.2) w (v -0.3 0.05)]
      (is (< (Math/abs (- (g/dist u w) (g/dist w u))) 1e-12))
      (is (< (g/dist u u) 1e-12))))
  (testing "mobius-add stays in ball"
    (let [u (v 0.2 0.1) w (v -0.1 0.3)]
      (is (g/ball? (g/mobius-add u w)))))
  (testing "gyr is an isometry: d(gyr c, gyr c') = d(c,c')"
    (let [a (v 0.1 0.2) b (v -0.2 0.1) c (v 0.05 0.05) c2 (v -0.1 0.2)
          gc (g/gyr a b c) gc2 (g/gyr a b c2)]
      (is (< (Math/abs (- (g/dist gc gc2) (g/dist c c2))) 1e-9))))
  (testing "associativity up to gyr: a+(b+c) = (a+b)+gyr[a,b]c"
    (let [a (v 0.1 0.2) b (v -0.2 0.1) c (v 0.05 0.05)
          lhs (g/mobius-add a (g/mobius-add b c))
          rhs (g/mobius-add (g/mobius-add a b) (g/gyr a b c))]
      (is (< (g/dist lhs rhs) 1e-9)))))

(deftest sizing
  (is (< (Math/abs (- (sp/r-max 1.1102230246251565E-16) 18.71)) 0.01))
  (is (= 4 (sp/d-k 20.0)))       ; ceil(1+log20)=ceil(3.99)=4
  (is (= 8 (sp/d-k 1e6))))       ; clamped

(deftest d-q-and-fanout
  (let [space (sp/make-space [2 2])
        xs (v 0.1 0.0 0.2 0.0) ys (v 0.1 0.0 0.2 0.0)
        idx (long-array [0 1]) ws (v 0.5 0.5)]
    (is (< (sp/d-q2 xs ys idx ws space) 1e-12))
    (is (pos? (pg/fanout 2.0 (v 1.0 1.0) idx (long-array [4 4]) (long-array [2 2]))))))

(deftest contract-and-dynamics
  (testing "delta-hyp on a 4-point tree is nonneg"
    (let [pts [(v 0.1 0.0) (v -0.1 0.0) (v 0.0 0.1) (v 0.0 -0.1)]]
      (is (>= (ct/delta-hyp-block pts) 0.0))))
  (testing "thin-support fraction in [0,1]"
    (is (<= 0.0 (ct/thin-support? [1 2 3] (fn [q] (even? q))) 1.0)))
  (testing "safety reads positive"
    (is (pos? (ct/safety-reads 3 20 1000000))))
  (testing "rebuild/resume hysteresis"
    (is (dy/rebuild? 0.9 0.8 0.0 1.0))
    (is (not (dy/rebuild? 0.1 0.8 0.0 1.0)))
    (is (dy/resume? 0.1 0.5)))
  (testing "compaction is an isometry"
    (let [a (v 0.2 -0.1) x (v 0.05 0.2) x2 (v -0.1 0.1)
          ca (dy/compact a x) cb (dy/compact a x2)]
      (is (< (Math/abs (- (g/dist ca cb) (g/dist x x2))) 1e-9))))
  (testing "cusum monotone reset at 0"
    (is (>= (dy/cusum-step 0.0 0.0 0.5 0.1) 0.0))))

(deftest train-and-distill
  (testing "brier grad bound = 2 sqrt2 B_h"
    (is (< (Math/abs (- (tr/brier-grad-bound 3.0) (* 2.0 (Math/sqrt 2.0) 3.0))) 1e-12)))
  (testing "distill-grad KL matches inv-n (p - dist)"
    (let [p (v 0.5 0.5) d (v 0.2 0.8) inv 0.5
          out (tr/distill-grad p d inv false)]
      (is (< (Math/abs (- (aget out 0) (* 0.5 (- 0.5 0.2)))) 1e-12))
      (is (< (Math/abs (- (aget out 1) (* 0.5 (- 0.5 0.8)))) 1e-12))))
  (testing "kl nonneg on matching dist"
    (let [d (v 0.5 0.5)] (is (>= (tr/kl d d) 0.0))))
  (testing "direction update stays unit"
    (let [u (v 1.0 0.0) grad (v 0.1 0.3) nu (tr/direction-update u 0.5 grad)]
      (is (< (Math/abs (- (g/norm2 nu) 1.0)) 1e-9)))))
