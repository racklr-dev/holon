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
