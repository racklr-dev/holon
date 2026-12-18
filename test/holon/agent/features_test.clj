(ns holon.agent.features-test
  (:require [clojure.test :refer [deftest is]]
            [holon.agent.features :as f]
            [holon.sdr :as sdr]))

(deftest offsets-union-and-scalar-overlap
  (let [sp (f/make-space [{:id :a :width 10}
                          {:id :s :kind :scalar
                           :scalar {:min 0.0 :max 1.0 :w 4 :buckets 5}}
                          {:id :b :width 7}])]
    (is (= 25 (:n sp)))
    (is (= 0 (get-in sp [:blocks :a :offset])))
    (is (= 10 (get-in sp [:blocks :s :offset])))
    (is (= 18 (get-in sp [:blocks :b :offset])))
    (let [a (f/encode-bits sp :a [3 1 3 1])
          s0 (f/encode-scalar sp :s 0.0)
          s1 (f/encode-scalar sp :s 0.25)
          b (f/encode-bits sp :b [0 6])
          u (f/union [a s0 b])]
      (is (= [1 3] (vec a)))
      (is (sdr/sdr? a))
      (is (= [10 11 12 13] (vec s0)))
      (is (= [11 12 13 14] (vec s1)))
      (is (= 3 (sdr/overlap s0 s1)))
      (is (= [1 3 10 11 12 13 18 24] (vec u)))
      (is (= (vec u) (vec (sort (distinct (concat [1 3] (vec s0) [18 24]))))))
      (is (= (vec a) (vec (f/encode-bits sp :a [3 1 3 1])))))))

(deftest rejects-out-of-range-bits-and-unknown-block
  (let [sp (f/make-space [{:id :a :width 4}])]
    (is (thrown? clojure.lang.ExceptionInfo (f/encode-bits sp :a [4])))
    (is (thrown? clojure.lang.ExceptionInfo (f/encode-bits sp :a [-1])))
    (is (thrown? clojure.lang.ExceptionInfo (f/encode-bits sp :nope [0])))))
