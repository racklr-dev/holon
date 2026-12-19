(ns holon.agent.curves-test
  (:require [clojure.test :refer [deftest is]]
            [holon.agent.curves :as c]))

(defn- approx [a b] (< (Math/abs (- (double a) (double b))) 1e-9))

(deftest utilitai-formula-golden-grid
  (let [xs [0.0 0.25 0.5 0.75 1.0 1.3 -0.2]
        golden
        {0.0 {:lin 0.0 :invlin 1.0 :quad 0.0 :invquad 0.0 :log 0.006692850924284856 :log2 0.23147521650098238 :exp 0.0 :exp5 0.0 :smooth 0.0 :clamp 0.0}
         0.25 {:lin 0.25 :invlin 0.75 :quad 0.0625 :invquad 0.4375 :log 0.07585818002124356 :log2 0.4501660026875221 :exp 0.18920711500272103 :exp5 0.12383719530530513 :smooth 0.15625 :clamp 0.25}
         0.5 {:lin 0.5 :invlin 0.5 :quad 0.25 :invquad 0.75 :log 0.5 :log2 0.6899744811276125 :exp 0.41421356237309515 :exp5 0.30901699437494745 :smooth 0.5 :clamp 0.5}
         0.75 {:lin 0.75 :invlin 0.25 :quad 0.5625 :invquad 0.9375 :log 0.9241418199787566 :log2 0.8581489350995123 :exp 0.681792830507429 :exp5 0.5859253812205275 :smooth 0.84375 :clamp 0.75}
         1.0 {:lin 1.0 :invlin 0.0 :quad 1.0 :invquad 1.0 :log 0.9933071490757153 :log2 0.9426758241011313 :exp 1.0 :exp5 1.0 :smooth 1.0 :clamp 1.0}
         1.3 {:lin 1.3 :invlin -0.30000000000000004 :quad 1.6900000000000002 :invquad 0.9099999999999999 :log 0.9996646498695336 :log2 0.9820137900379085 :exp 1.4622888266898326 :exp5 1.7758207458659534 :smooth 1.0 :clamp 1.0}
         -0.2 {:lin -0.2 :invlin 1.2 :quad 0.04000000000000001 :invquad -0.43999999999999995 :log 0.0009110511944006454 :log2 0.11920292202211755 :exp -0.12944943670387588 :exp5 -0.06880508408057612 :smooth 0.0 :clamp 0.0}}]
    (doseq [x xs :let [g (golden x)]]
      (is (approx (c/linear x) (:lin g)))
      (is (approx (c/inverse-linear x) (:invlin g)))
      (is (approx (c/quadratic x) (:quad g)))
      (is (approx (c/inverse-quadratic x) (:invquad g)))
      (is (approx (c/logistic x) (:log g)))
      (is (approx (c/logistic x 0.3 4.0) (:log2 g)))
      (is (approx (c/exponential x) (:exp g)))
      (is (approx (c/exponential x 5.0) (:exp5 g)))
      (is (approx (c/smoothstep x) (:smooth g)))
      (is (approx (c/clamped x) (:clamp g))))))

(deftest step-and-geometric-mean
  (is (= 1.0 (c/is-gt-zero 0.2)))
  (is (= 0.0 (c/is-gt-zero 0.0)))
  (is (= 1.0 (c/is-le-zero 0.0)))
  (is (= 0.0 (c/is-le-zero 0.2)))
  (is (approx (c/geometric-mean [0.5 0.5]) 0.5))
  (is (approx (c/geometric-mean [0.25 0.25 0.25]) 0.25))
  (is (thrown? clojure.lang.ExceptionInfo (c/geometric-mean [])))
  (is (thrown? clojure.lang.ExceptionInfo (c/geometric-mean [0.5 -0.1])))
  (is (thrown? clojure.lang.ExceptionInfo (c/exponential 0.5 1.0)))
  (let [n (c/clamped ##NaN)] (is (not= n n))))

(deftest geometric-mean-large-small-and-zero-vectors
  (let [rel-close? (fn [a b] (< (Math/abs (- (/ (double a) (double b)) 1.0)) 1e-9))]
    (is (rel-close? (c/geometric-mean (repeat 400 1.0e100)) 1.0e100))
    (is (rel-close? (c/geometric-mean (repeat 400 1.0e-100)) 1.0e-100))
    (is (rel-close? (c/geometric-mean (concat (repeat 199 1.0e100)
                                               (repeat 199 1.0e-100)
                                               [1.0]))
                     1.0)))
  (is (= 0.0 (c/geometric-mean [0.0])))
  (is (= 0.0 (c/geometric-mean [0.0 0.5 2.0])))
  (is (approx (c/geometric-mean [0.25 4.0]) 1.0))
  (is (thrown? clojure.lang.ExceptionInfo (c/geometric-mean [0.0 -1.0]))))

(deftest keyframe-duplicate-x-is-deterministic
  (let [pts [[0.0 0.1] [0.5 0.2] [0.5 0.8] [1.0 0.9]]]
    (is (approx (c/keyframe pts 0.5) 0.8)
        "duplicate x keeps the last point at that x")
    (is (approx (c/keyframe pts 0.25) (+ 0.1 (* 0.5 (- 0.8 0.1)))))
    (is (approx (c/keyframe pts 0.75) (+ 0.8 (* 0.5 (- 0.9 0.8)))))
    (doseq [x [0.0 0.25 0.5 0.75 1.0]]
      (let [v (c/keyframe pts x)] (is (= v v)))))
  (is (approx (c/keyframe [[0.5 0.2] [0.5 0.8]] 0.5) 0.8))
  (is (approx (c/keyframe [[0.0 0.1] [0.0 0.3] [1.0 0.9]] 0.0) 0.3))
  (is (approx (c/keyframe [[0.0 0.1] [0.0 0.3] [1.0 0.9]] 0.5)
              (+ 0.3 (* 0.5 (- 0.9 0.3))))))

(deftest keyframe-curve-golden
  (let [pts [[0.0 0.1] [0.3 0.7] [0.6 0.2] [1.0 0.9]]]
    (doseq [[x y] [[0.0 0.1] [0.15 0.4] [0.3 0.7] [0.45 0.44999999999999996]
                   [0.6 0.2] [0.8 0.55] [1.0 0.9] [-1.0 0.1] [2.0 0.9]]]
      (is (approx (c/keyframe pts x) y)))))
