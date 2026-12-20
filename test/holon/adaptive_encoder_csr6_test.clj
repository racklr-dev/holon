(ns holon.adaptive-encoder-csr6-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.bench.adaptive-encoder :as aeb]
            [holon.encoders.adaptive :as ade]
            [holon.rng :as rng]
            [holon.spiking :as spk]))

(defn- finite-double? [x]
  (and (number? x)
       (let [d (double x)] (and (= d d) (< (Math/abs d) Double/POSITIVE_INFINITY)))))

(defn- approx-value [a b]
  (< (Math/abs (- (double a) (double b))) 1e-12))

(defn- random-double-array [n seed]
  (let [r (rng/make-rng seed)
        a (double-array n)]
    (dotimes [i n] (aset a i (- (* 2.0 (rng/next-double! r)) 1.0)))
    a))

(deftest adaptive-encoder-validation-and-determinism
  (testing "config validation"
    (is (thrown? Exception (ade/make-adaptive-encoder {:k 0.0})))
    (is (thrown? Exception (ade/make-adaptive-encoder {:k -1.0})))
    (is (thrown? Exception (ade/make-adaptive-encoder {:k Double/NaN})))
    (is (thrown? Exception (ade/make-adaptive-encoder {:k Double/POSITIVE_INFINITY})))
    (is (thrown? Exception (ade/make-adaptive-encoder {:k "3"})))
    (is (thrown? Exception (ade/make-adaptive-encoder {:bits? :yes}))))
  (let [e (ade/make-adaptive-encoder {:k 3.0})
        x (double-array [1.0 -2.0 0.5 3.0 -0.25 0.0])
        r1 ((:encode e) x)
        r2 ((:encode e) x)
        r3 (ade/encode e (vec x))]
    (is (= 3.0 (:k e)))
    (is (false? (:bits? e)))
    (is (= [1e-5 1e4] (:clamp e)))
    (is (= (vec (:counts r1)) (vec (:counts r2))))
    (is (= (vec (:counts r1)) (vec (:counts r3))))
    (is (= (:vth r1) (:vth r2)))
    (is (= :adaptive-threshold (:encoding r1)))
    (is (= 6 (:n r1)))
    (is (approx-value (:vth r1) (max 1e-5 (min 1e4 (/ (+ 6.75 0.0) 6.0 3.0)))))
    (is (thrown? Exception (ade/encode e (double-array [1.0 Double/NaN]))))
    (is (thrown? Exception (ade/encode e (double-array [1.0 Double/POSITIVE_INFINITY]))))
    (is (thrown? Exception (ade/encode e "not-numbers")))
    (is (thrown? Exception (ade/encode e 42)))))

(deftest adaptive-encoder-rate-reconstruction-and-drift
  (let [e (ade/make-adaptive-encoder {:k 4.0})
        x (random-double-array 2048 7)
        r ((:encode e) x)
        ^longs counts (:counts r)
        vth (double (:vth r))
        recon (ade/decode r)
        mean-abs-count (/ (reduce + 0.0 (map #(Math/abs (double %)) (vec counts))) 2048.0)
        max-err (reduce max 0.0
                        (for [i (range 2048)]
                          (Math/abs (- (aget x i) (aget ^doubles recon i)))))]
    (is (= 2048 (alength counts)))
    (is (< (Math/abs (- mean-abs-count 4.0)) 0.15)
        (str "rate should track k=4, got " mean-abs-count))
    (is (approx-value (:mean-abs-count r) mean-abs-count))
    (is (approx-value (* 0.5 vth) (:error-bound r)))
    (is (<= max-err (* 0.5 vth (inc 1e-9))))
    (is (<= max-err (:max-abs-error r)))
    (is (approx-value max-err (:max-abs-error r)))
    (is (<= (:rmse r) (:error-bound r)))
    (is (<= 0.0 (:sparsity r) 1.0))
    (is (= (:active-count r) (alength ^longs (:active r))))
    (is (every? (fn [i] (not (zero? (aget counts (long i))))) (vec (:active r))))
    (testing "rate stays regulated across 100x drift in magnitude"
      (let [x2 (double-array (map #(* 100.0 %) (vec x)))
            r2 ((:encode e) x2)
            ^longs c2 (:counts r2)
            mean2 (/ (reduce + 0.0 (map #(Math/abs (double %)) (vec c2))) 2048.0)]
        (is (<= 1e-5 (double (:vth r2)) 1e4))
        (is (< (Math/abs (- (* 100.0 vth) (double (:vth r2)))) 1e-9))
        (is (every? true? (map = (vec counts) (vec c2)))
            "scaled drift gives the same integer spike counts")
        (is (< (Math/abs (- mean2 4.0)) 0.15))))
    (testing "clamps at zero and huge magnitudes"
      (let [z ((:encode e) (double-array 8))]
        (is (= 1e-5 (:vth z)))
        (is (every? zero? (vec (:counts z))))
        (is (= 1.0 (:sparsity z)))
        (is (= 0 (:max-abs-count z)))
        (is (false? (:burst? z)))
        (is (zero? (:max-abs-error z))))
      (let [big ((:encode e) (double-array (repeat 4 1e9)))]
        (is (= 1e4 (:vth big)))
        (is (every? #(= 100000 %) (vec (:counts big))))))))

(deftest adaptive-encoder-outlier-burst-and-bit-output
  (let [x (double-array 256)
        _ (dotimes [i 255] (aset x i (if (even? i) 0.02 -0.02)))
        _ (aset x 255 50.0)
        e (ade/make-adaptive-encoder {:k 3.0 :bits? true})
        r ((:encode e) x)
        ^longs counts (:counts r)
        spike-train (:spike-train r)
        active (vec (:active r))]
    (testing "rare large outlier bursts while the rest stays suppressed"
      (is (= [255] active))
      (is (= 1 (:active-count r)))
      (is (> (:max-abs-count r) 100))
      (is (true? (:burst? r)))
      (is (> (:sparsity r) 0.99)))
    (testing "bit output is sparse and round-trips to the counts"
      (is (= :bitwise (:encoding spike-train)))
      (is (= (vec counts) (vec (spk/decode spike-train))))
      (is (> (:bit-sparsity r) 0.5))
      (is (<= 0.0 (:bit-sparsity r) 1.0))
      (is (pos? (long (:T spike-train)))))
    (testing "diagnostics view omits bulky outputs"
      (let [d (ade/diagnostics r)]
        (is (not (contains? d :counts)))
        (is (not (contains? d :active)))
        (is (not (contains? d :spike-train)))
        (is (contains? d :vth))
        (is (contains? d :burst?))))))

(deftest adaptive-encoder-benchmark-smoke
  (let [b (aeb/run-benchmark {:n 128 :inputs 4 :iters 4 :seed 5 :k 3.0})]
    (is (= 128 (:n b)))
    (is (pos? (:counts-throughput b)))
    (is (pos? (:bit-throughput b)))
    (is (finite-double? (:counts-ms b)))
    (is (<= 0.0 (:count-sparsity b) 1.0))
    (is (<= 0.0 (:bit-sparsity b) 1.0))
    (is (>= (:bit-sparsity b) (:count-sparsity b)))))
