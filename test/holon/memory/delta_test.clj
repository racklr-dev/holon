(ns holon.memory.delta-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.memory.delta :as delta]
            [holon.rng :as rng]))

(defn- random-unit-key [rng d]
  (let [k (double-array d)
        norm (loop [i 0 s 0.0]
               (if (< i d)
                 (let [x (- (rng/next-double! rng) 0.5)]
                   (aset k i x)
                   (recur (inc i) (+ s (* x x))))
                 (Math/sqrt s)))]
    (dotimes [i d] (aset k i (/ (aget k i) norm)))
    k))

(defn- random-vector [rng d]
  (let [v (double-array d)]
    (dotimes [i d] (aset v i (- (rng/next-double! rng) 0.5)))
    v))

(deftest exact-recall-on-orthogonal-keys
  (let [d 8
        mem (delta/make-delta-memory d d)
        pairs (for [i (range d)]
                (let [k (double-array d)
                      v (double-array d)]
                  (aset k i 1.0)
                  (dotimes [j d] (aset v j (double (+ (* 10 i) j))))
                  [k v]))]
    (doseq [[k v] pairs] (delta/observe! mem k v 1.0 1.0))
    (doseq [[k v] pairs]
      (let [got (delta/read mem k)]
        (dotimes [j d]
          (is (< (Math/abs (- (aget got j) (aget v j))) 1e-9)))))))

(deftest delta-rule-learns-associations
  (let [r (rng/make-rng 31)
        d 32
        m 12
        keys (mapv (fn [_] (random-unit-key r d)) (range m))
        vals (mapv (fn [_] (random-vector r d)) (range m))
        mem (delta/make-delta-memory d d)
        mse (fn []
              (/ (reduce + (for [i (range m)]
                             (delta/squared-error (delta/read mem (nth keys i)) (nth vals i))))
                 m))]
    (dotimes [_ 3] (doseq [i (range m)] (delta/observe! mem (nth keys i) (nth vals i) 0.7 1.0)))
    (let [early (mse)]
      (dotimes [_ 30] (doseq [i (range m)] (delta/observe! mem (nth keys i) (nth vals i) 0.7 1.0)))
      (let [later (mse)]
        (is (< later early))
        (is (< later 1e-4) (str "mse after training " later))))))

(deftest decay-forgets-and-memory-is-constant-size
  (let [r (rng/make-rng 32)
        d 16
        mem (delta/make-delta-memory d d)
        k (random-unit-key r d)
        v (random-vector r d)]
    (delta/observe! mem k v 1.0 1.0)
    (is (< (delta/squared-error (delta/read mem k) v) 1e-12))
    (delta/decay! mem 0.5)
    (let [got (delta/read mem k)]
      (dotimes [i d] (is (< (Math/abs (- (aget got i) (* 0.5 (aget v i)))) 1e-12))))
    (testing "state size does not grow with the number of writes"
      (let [before (alength (:state mem))]
        (dotimes [i 100]
          (delta/observe! mem (random-unit-key r d) (random-vector r d) 0.5 1.0))
        (is (= before (alength (:state mem))))
        (is (= 101 (delta/writes mem)))))))

(deftest skipped-writes-do-not-increment-write-count
  (let [mem (delta/make-delta-memory 3 2)
        key (double-array [1.0 0.0 0.0])
        val (double-array [1.0 2.0])]
    (delta/observe! mem (double-array [0.0 0.0 0.0]) val 1.0 1.0)
    (is (= 0 (delta/writes mem)) "a zero key skips the write")
    (delta/observe! mem key val 0.0 1.0)
    (is (= 0 (delta/writes mem)) "beta <= 0 skips the write")
    (delta/observe! mem key val 1.0 1.0)
    (is (= 1 (delta/writes mem)) "an applied write increments the count")))
