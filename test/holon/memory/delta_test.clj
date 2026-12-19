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


(deftest one-hot-fast-path-matches-dense-reference
  (let [dense-key (fn [V c]
                    (let [k (double-array V)] (aset k c 1.0) k))
        dense-read (fn [^doubles state key V]
                     (let [y (double-array V)]
                       (dotimes [i V]
                         (loop [j 0 acc 0.0]
                           (if (< j V)
                             (recur (inc j) (+ acc (* (aget state (+ (* i V) j))
                                                      (aget key j))))
                             (aset y i acc))))
                       y))
        dense-observe! (fn [^doubles state key val V ^double beta ^double gamma writes]
                         (let [knorm (loop [j 0 acc 0.0]
                                       (if (< j V)
                                         (let [x (aget key j)]
                                           (recur (inc j) (+ acc (* x x))))
                                         acc))]
                           (when (not= gamma 1.0)
                             (dotimes [i (alength state)] (aset state i (* gamma (aget state i)))))
                           (when (and (pos? beta) (> knorm 1e-12))
                             (let [coef (/ beta knorm)
                                   err (double-array V)]
                               (dotimes [i V]
                                 (let [off (* i V)
                                       pred (loop [j 0 acc 0.0]
                                              (if (< j V)
                                                (recur (inc j) (+ acc (* (aget state (+ off j)) (aget key j))))
                                                acc))]
                                   (aset err i (- (aget val i) pred))))
                               (dotimes [i V]
                                 (let [off (* i V) e (aget err i)]
                                   (when (not= e 0.0)
                                     (let [scale (* coef e)]
                                       (dotimes [j V]
                                         (aset state (+ off j) (+ (aget state (+ off j))
                                                                  (* scale (aget key j))))))))))
                             (aset ^longs writes 0 (inc (aget ^longs writes 0))))))]
    (doseq [V [3 6 13]
            seed [1 2 3]]
      (let [r (rng/make-rng (+ (* 100 V) seed))]
        (doseq [trial (range 8)]
          (let [beta (- (rng/next-double! r) 0.2)
                gamma (if (zero? (mod trial 3)) 1.0 (+ 0.5 (rng/next-double! r)))
                c (rng/next-int! r V)
                key (dense-key V c)
                val (double-array V)
                _ (dotimes [i V] (aset val i (- (rng/next-double! r) 0.5)))
                fast-mem (delta/make-delta-memory V V)
                dense-mem (delta/make-delta-memory V V)
                fst ^doubles (:state fast-mem)
                dst ^doubles (:state dense-mem)
                _ (dotimes [i (alength fst)]
                    (let [x (- (rng/next-double! r) 0.5)]
                      (aset fst i x)
                      (aset dst i x)))
                fast-r (delta/read fast-mem key)
                dense-r (dense-read dst key V)
                _ (delta/observe! fast-mem key val beta gamma)
                _ (dense-observe! dst key val V beta gamma (:writes dense-mem))]
            (dotimes [i V]
              (is (= (aget dense-r i) (aget fast-r i))
                  (str "read mismatch V " V " trial " trial " i " i)))
            (dotimes [i (alength fst)]
              (is (= (aget dst i) (aget fst i))
                  (str "state mismatch V " V " trial " trial " index " i)))
            (is (= (delta/writes fast-mem) (delta/writes dense-mem)))))))))

(deftest one-hot-detection-rejects-non-one-hot-keys
  (testing "a trailing 1.0 does not make a non-one-hot key look one-hot"
    (let [V 4
          mem (delta/make-delta-memory V V)
          col0 (double-array [1.0 2.0 3.0 4.0])
          col1 (double-array [10.0 20.0 30.0 40.0])
          col2 (double-array [100.0 200.0 300.0 400.0])]
      (delta/observe! mem (double-array [1.0 0.0 0.0 0.0]) col0 1.0 1.0)
      (delta/observe! mem (double-array [0.0 1.0 0.0 0.0]) col1 1.0 1.0)
      (delta/observe! mem (double-array [0.0 0.0 1.0 0.0]) col2 1.0 1.0)
      (let [key (double-array [0.5 1.0 0.0 0.0])
            got (delta/read mem key)]
        (dotimes [i V]
          (is (< (Math/abs (- (aget got i)
                              (+ (* 0.5 (aget col0 i)) (aget col1 i))))
                 1e-12))
              (str "dense read mismatch at " i)))
      (testing "multiple 1.0 entries are dense, not a single-column copy"
        (let [key (double-array [1.0 1.0 1.0 0.0])
              got (delta/read mem key)]
          (dotimes [i V]
            (is (< (Math/abs (- (aget got i)
                                (+ (aget col0 i) (aget col1 i) (aget col2 i))))
                   1e-12))
                (str "sum-column read mismatch at " i)))))
    (testing "observe! uses the dense update for [1.0 1.0] keys"
      (let [V 3
            mem (delta/make-delta-memory V V)
            key (double-array [1.0 1.0 0.0])
            val (double-array [2.0 4.0 6.0])
            dense-key (double-array [1.0 1.0 0.0])
            dense-mem (delta/make-delta-memory V V)
            dst ^doubles (:state dense-mem)]
        (delta/observe! mem key val 1.0 1.0)
        ;; dense reference update of zero state: coef=beta/2; err=val; S += coef*err*k^T
        (dotimes [i V]
          (dotimes [j V]
            (aset dst (+ (* i V) j)
                  (+ (aget dst (+ (* i V) j))
                     (* (/ 1.0 2.0) (aget val i) (aget dense-key j))))))
        (dotimes [i (alength ^doubles (:state mem))]
          (is (< (Math/abs (- (aget ^doubles (:state mem) i)
                              (aget dst i)))
                 1e-12)))
        (is (= 1 (delta/writes mem)))))
    (testing "valid one-hot keys still take the fast path"
      (let [V 3
            mem (delta/make-delta-memory V V)]
        (delta/observe! mem (double-array [0.0 1.0 0.0]) (double-array [1.0 2.0 3.0]) 1.0 1.0)
        (is (= [1.0 2.0 3.0] (vec (delta/read mem (double-array [0.0 1.0 0.0])))))
        (is (= 1 (delta/writes mem)))))
    (testing "all-zero and invalid keys stay dense"
      (let [V 2
            mem (delta/make-delta-memory V V)
            st ^doubles (:state mem)]
        (aset st 0 5.0)
        (aset st 1 7.0)
        (aset st 2 2.0)
        (aset st 3 3.0)
        (is (= [0.0 0.0] (vec (delta/read mem (double-array [0.0 0.0])))))
        (delta/observe! mem (double-array [0.0 0.0]) (double-array [1.0 1.0]) 1.0 1.0)
        (is (= 0 (delta/writes mem)))
        (let [got (delta/read mem (double-array [0.5 0.5]))]
          (is (= 6.0 (aget got 0)))
          (is (= 2.5 (aget got 1))))))))

(deftest one-hot-beta-infinity-falls-back-to-dense-update
  (let [V 3
        key (double-array [1.0 0.0 0.0])
        val (double-array [2.0 3.0 4.0])
        mem (delta/make-delta-memory V V)
        st ^doubles (:state mem)]
    (dotimes [i (alength st)] (aset st i 0.5))
    (delta/observe! mem key val Double/POSITIVE_INFINITY 1.0)
    (is (= 1 (delta/writes mem)))
    (is (= Double/POSITIVE_INFINITY (aget st 0)))
    (is (not= (aget st 1) (aget st 1))
        "dense 0*Inf propagation makes the off-column state entries NaN")
    (is (not= (aget st 2) (aget st 2)))
    (is (= Double/POSITIVE_INFINITY (aget st 3)))
    (is (not= (aget st 4) (aget st 4)))
    (is (not= (aget st 5) (aget st 5)))))
