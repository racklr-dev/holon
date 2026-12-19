(ns holon.spiking-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.rng :as rng]
            [holon.spiking :as spk]))

(defn- random-counts [rng n lo hi]
  (let [a (long-array n)]
    (dotimes [i n]
      (aset a i (+ lo (rng/next-int! rng (- hi lo -1)))))
    a))

(defn- signed-counts [rng n lim]
  (let [a (long-array n)]
    (dotimes [i n]
      (aset a i (- (rng/next-int! rng (inc (* 2 lim))) lim)))
    a))

(deftest adaptive-threshold-matches-spikingbrain
  (let [x (double-array [1.0 -2.0 0.5 3.0 -0.25 0.0])
        {:keys [counts vth]} (spk/adaptive-threshold x 3.0)
        mean-abs (/ (+ 1.0 2.0 0.5 3.0 0.25 0.0) 6.0)
        expect-vth (max 1e-5 (min 1e4 (/ mean-abs 3.0)))]
    (is (< (Math/abs (- vth expect-vth)) 1e-12))
    (is (= [3 -5 1 8 -1 0] (vec counts))))
  (testing "rounding is half to even, like Python round"
    (let [x (double-array [0.5 1.5 2.5 -0.5 -1.5])
          ;; mean(|x|)=1.3; k=1.3 -> vth=1
          {:keys [counts vth]} (spk/adaptive-threshold x 1.3)]
      (is (< (Math/abs (- vth 1.0)) 1e-12))
      (is (= [0 2 2 0 -2] (vec counts)))))
  (testing "clamps: zero row gives vth 1e-5 and zero counts; huge row clamps at 1e4"
    (let [z (spk/adaptive-threshold (double-array 4) 3.0)]
      (is (= 1e-5 (:vth z)))
      (is (= [0 0 0 0] (vec (:counts z)))))
    (let [big (double-array (repeat 10 1e9))
          r (spk/adaptive-threshold big 3.0)]
      (is (= 1e4 (:vth r)))
      (is (every? #(= 100000 % ) (vec (:counts r))))))
  (testing "dequantize reconstructs within half a threshold per element"
    (let [r (rng/make-rng 11)
          x (double-array 256)]
      (dotimes [i 256] (aset x i (- (rng/next-double! r) 0.5)))
      (let [{:keys [counts vth]} (spk/adaptive-threshold x 3.0)
            back (spk/dequantize counts vth)]
        (dotimes [i 256]
          (is (<= (Math/abs (- (aget x i) (aget back i))) (* 0.5 vth 1.0000001))))))))

(deftest binary-and-ternary-round-trip
  (let [r (rng/make-rng 5)
        counts (random-counts r 64 0 15)]
    (doseq [enc [(spk/binary-spikes counts) (spk/ternary-spikes counts)]]
      (is (= (vec counts) (vec (spk/decode enc))))
      (is (pos? (spk/firing-rate enc)))))
  (let [r (rng/make-rng 6)
        counts (signed-counts r 64 15)]
    (let [enc (spk/ternary-spikes counts)]
      (is (= (vec counts) (vec (spk/decode enc))))
      (is (every? (fn [^longs s] (every? #(contains? #{-1 0 1} %) (vec s))) (:spikes enc)))
      (is (= (aget counts 0) (aget (spk/decode enc) 0)))))
  (testing "T defaults to max count / max abs and can be given"
    (let [c (long-array [3 -2 0])]
      (is (= 3 (:T (spk/ternary-spikes c))))
      (is (= 4 (:T (spk/ternary-spikes c 4))))
      (is (= (vec c) (vec (spk/decode (spk/ternary-spikes c 4)))))))
  (testing "negative counts are refused for binary coding"
    (is (thrown? Exception (spk/binary-spikes (long-array [-1 2]))))))

(deftest bitwise-round-trip
  (let [r (rng/make-rng 9)
        counts (random-counts r 64 0 255)
        enc (spk/bitwise-spikes counts)]
    (is (= 8 (:T enc)))
    (is (= (vec counts) (vec (spk/decode enc)))))
  (let [r (rng/make-rng 10)
        counts (signed-counts r 64 31)]
    (testing "bidirectional sign-magnitude"
      (let [enc (spk/bitwise-spikes counts {:bidirectional? true})]
        (is (= (vec counts) (vec (spk/decode enc))))))
    (testing "two's complement"
      (let [enc (spk/bitwise-spikes counts {:two-complement? true})]
        (is (= (vec counts) (vec (spk/decode enc))))
        ;; a negative count has its sign bit 1 at t=0
        (is (some (fn [i] (and (neg? (aget counts i)) (= 1 (aget ^longs (first (:spikes enc)) i)))) (range 64))))))
  (testing "bit count examples from Int2Spike: 5 -> 101 / 0101, -5 -> -1 0 -1 / 1011"
    (let [c (long-array [5 -5])]
      (is (= [[1 -1] [0 0] [1 -1]] (mapv #(vec %) (:spikes (spk/bitwise-spikes c {:bidirectional? true :T 3})))))
      ;; with T=3, -5 does not fit 3-bit two's complement (-4..3), but T=4 does; check single values below
      (is (thrown? Exception (spk/bitwise-spikes c {:two-complement? true :T 3})))))
  (let [c (long-array [5 -5])
        enc (spk/bitwise-spikes c {:two-complement? true :T 4})]
    ;; +5 = 0101, -5 = 1011
    (is (= [[0 1] [1 0] [0 1] [1 1]] (mapv #(vec %) (:spikes enc))))
    (is (= [5 -5] (vec (spk/decode enc)))))
  (testing "unsigned coding refuses negatives, and bidirectional requires fit"
    (is (thrown? Exception (spk/bitwise-spikes (long-array [-1]))))
    (is (thrown? Exception (spk/bitwise-spikes (long-array [8]) {:bidirectional? true :T 3})))))

(deftest spike-trains-are-sparse
  (let [r (rng/make-rng 12)
        x (double-array 512)
        _ (dotimes [i 512] (aset x i (- (rng/next-double! r) 0.5)))
        {:keys [counts vth]} (spk/adaptive-threshold x 3.0)
        enc (spk/bitwise-spikes counts {:bidirectional? true})
        total (reduce + (map (fn [^longs s] (count (remove zero? (vec s)))) (:spikes enc)))
        slots (* (alength counts) (:T enc))]
    ;; adaptive threshold with k=3 gives integer counts clustered around +/-3,
    ;; so 7-bit bidirectional coding of small counts is mostly zeros
    (is (< (/ (double total) slots) 0.5))
    (is (= (vec counts) (vec (spk/decode enc))))
    (is (pos? vth))))

;; --- event-driven accumulation -------------------------------------------------------------

(deftest spike-accumulate-equals-dense
  (let [r (rng/make-rng 21)
        in-dim 24
        out-dim 8
        x (double-array in-dim)
        _ (dotimes [i in-dim] (aset x i (- (rng/next-double! r) 0.5)))
        {:keys [counts vth]} (spk/adaptive-threshold x 3.0)
        w (double-array (* out-dim in-dim))
        _ (dotimes [i (* out-dim in-dim)] (aset w i (- (rng/next-double! r) 0.5)))
        dense (spk/linear-from-counts counts w out-dim in-dim)
        dense-scaled (let [out (double-array out-dim)]
                       (dotimes [j out-dim] (aset out j (* vth (aget dense j))))
                       out)]
    (let [abs-counts (let [a (long-array in-dim)]
                       (dotimes [i in-dim] (aset a i (Math/abs (aget counts i))))
                       a)
          dense-abs (spk/linear-from-counts abs-counts w out-dim in-dim)]
      (doseq [[enc ref] [[(spk/ternary-spikes counts) dense]
                         [(spk/bitwise-spikes counts {:bidirectional? true}) dense]
                         [(spk/bitwise-spikes abs-counts) dense-abs]]]
        (let [y (spk/spike-accumulate enc w out-dim in-dim)]
          (dotimes [j out-dim]
            (is (< (Math/abs (- (aget y j) (aget ref j))) 1e-9))))))
    (let [enc (spk/bitwise-spikes counts {:bidirectional? true})
          y (spk/dequantized-linear enc w out-dim in-dim vth)]
      (dotimes [j out-dim]
        (is (< (Math/abs (- (aget y j) (aget dense-scaled j))) 1e-9))))
    (testing "bitwise counting is much sparser than dense when counts are small"
      (let [enc (spk/bitwise-spikes counts {:bidirectional? true})]
        (is (> (spk/sparsity enc) 0.5))
        (is (<= 0.0 (spk/firing-rate enc) 1.0))))))

(deftest zero-counts-decode-to-zeros
  (let [zeros (long-array [0 0 0 0])]
    (doseq [enc [(spk/binary-spikes zeros) (spk/ternary-spikes zeros)
                 (spk/bitwise-spikes zeros)]]
      (is (= [0 0 0 0] (vec (spk/decode enc)))
          (str "encoding " (:encoding enc) " T " (:T enc))))
    (is (= [0 0 0 0] (vec (spk/decode (spk/binary-spikes zeros 5)))))
    (is (= [0 0 0 0] (vec (spk/decode (spk/ternary-spikes zeros 5)))))
    (is (= [0 0 0 0] (vec (spk/decode (spk/bitwise-spikes zeros {:bidirectional? true})))))))

(deftest spike-accumulate-accepts-ordinary-vector-spike-trains
  (let [w (double-array [1.0 2.0 3.0 4.0])
        enc {:encoding :binary :T 2 :n 2
             :spikes (vector (long-array [1 0]) (long-array [0 1]))}
        y (spk/spike-accumulate enc w 2 2)]
    (is (< (Math/abs (- (aget y 0) 3.0)) 1e-12))
    (is (< (Math/abs (- (aget y 1) 7.0)) 1e-12)))
  (testing "a single-timestep train stored in a vector also works"
    (let [w (double-array [2.0 5.0])
          enc {:encoding :ternary :T 1 :n 2 :spikes [(long-array [1 -1])]}
          y (spk/spike-accumulate enc w 1 2)]
      (is (< (Math/abs (- (aget y 0) (- 2.0 5.0))) 1e-12)))))

(deftest spike-accumulate-matches-two-complement-dense
  (let [r (rng/make-rng 31)
        in-dim 16
        out-dim 6
        counts (signed-counts r in-dim 100)
        enc (spk/bitwise-spikes counts {:two-complement? true})
        w (double-array (* out-dim in-dim))
        _ (dotimes [i (* out-dim in-dim)] (aset w i (- (rng/next-double! r) 0.5)))
        decoded (spk/decode enc)
        dense (spk/linear-from-counts decoded w out-dim in-dim)
        sparse (spk/spike-accumulate enc w out-dim in-dim)
        scaled (spk/dequantized-linear enc w out-dim in-dim 2.0)]
    (is (= (vec counts) (vec decoded)))
    (dotimes [j out-dim]
      (is (< (Math/abs (- (aget sparse j) (aget dense j))) 1e-9)
          (str "two's complement accumulate mismatch at " j))
      (is (< (Math/abs (- (aget scaled j) (* 2.0 (aget dense j)))) 1e-9)))))
