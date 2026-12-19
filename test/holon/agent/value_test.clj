(ns holon.agent.value-test
  (:require [clojure.test :refer [deftest is]]
            [holon.agent.value :as v]
            [holon.rng :as rng]))

(deftest td0-converges-on-random-walk
  (let [critic (v/make-critic 5 {:alpha 0.05 :gamma 1.0})
        r (rng/make-rng 7)]
    (dotimes [_ 50000]
      (let [s (+ 1 (rng/next-int! r 3))
            right? (< (rng/next-double! r) 0.5)
            s' (if right? (inc s) (dec s))
            reward (if (= s' 4) 1.0 0.0)
            done? (or (= s' 0) (= s' 4))]
        (v/learn! critic (long-array [s]) reward (long-array [s']) done?)))
    (is (< (Math/abs (- (v/estimate critic (long-array [1])) 0.25)) 0.12))
    (is (< (Math/abs (- (v/estimate critic (long-array [2])) 0.5)) 0.12))
    (is (< (Math/abs (- (v/estimate critic (long-array [3])) 0.75)) 0.12))))

(deftest done-stops-bootstrap
  (let [c (v/make-critic 4 {:alpha 1.0 :gamma 0.5})]
    (v/learn! c (long-array [0]) 1.0 (long-array [1]) true)
    (is (= 1.0 (v/estimate c (long-array [0]))))
    (is (= 0.0 (v/estimate c (long-array [1]))))
    (let [c2 (v/make-critic 4 {:alpha 1.0 :gamma 0.5})]
      (v/learn! c2 (long-array [0]) 1.0 (long-array [1]) false)
      (is (= 1.0 (v/estimate c2 (long-array [0]))))
      (is (= 0.0 (v/estimate c2 (long-array [1])))))))

(deftest td-lambda-visits-count-active-features-only
  (let [opts {:alpha 0.1 :gamma 0.9 :visit-kappa 1.0}
        phi1 (long-array [0])
        phi2 (long-array [1])
        c0 (v/make-critic 4 (assoc opts :lambda 0.8))
        [c1 _ _] (v/learn-with-stats! c0 phi1 1.0 phi2 false)
        visits1 (vec (:visits c1))
        [c2 _ _] (v/learn-with-stats! c1 phi2 0.0 phi2 false)
        visits2 (vec (:visits c2))
        d0 (v/make-critic 4 opts)
        [d1 _ _] (v/learn-with-stats! d0 phi1 1.0 phi2 false)
        td0-visits1 (vec (:visits d1))
        [d2 _ _] (v/learn-with-stats! d1 phi2 0.0 phi2 false)
        td0-visits2 (vec (:visits d2))]
    (is (= [1 0 0 0] td0-visits1))
    (is (= [1 1 0 0] td0-visits2))
    (is (= [1 0 0 0] visits1)
        "one activation increments only the active feature's visit count")
    (is (= [1 1 0 0] visits2)
        "decayed trace feature is not counted as a visit again")
    (is (= td0-visits2 visits2)
        "TD(lambda) visit counts match TD(0) for the same activations")))
