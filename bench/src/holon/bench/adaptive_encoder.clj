(ns holon.bench.adaptive-encoder
  "Small deterministic benchmark for the opt-in adaptive-threshold sparse
  encoder: compares count-only throughput with optional bitwise spike output,
  and reports count/bit sparsity."
  (:require [holon.encoders.adaptive :as ade]
            [holon.rng :as rng]))

(set! *unchecked-math* true)

(defn- make-inputs [^long n ^long count ^long seed]
  (let [r (rng/make-rng seed)]
    (vec (for [_ (range count)]
           (let [a (double-array n)]
             (dotimes [i n]
               (aset a i (- (* 2.0 (rng/next-double! r)) 1.0)))
             a)))))

(defn- timed-encode [encoder inputs ^long iters]
  (let [enc (:encode encoder)
        t0 (System/nanoTime)]
    (dotimes [_ iters]
      (doseq [^doubles x inputs] (enc x)))
    (/ (double (- (System/nanoTime) t0)) 1e6)))

(defn- mean-key [k results]
  (if (seq results)
    (/ (reduce + 0.0 (map #(double (get % k 0.0)) results))
       (double (count results)))
    0.0))

(defn run-benchmark
  "Run the small adaptive encoder benchmark. Options: :n (vector width, 512),
  :inputs (batch size, 8), :iters (50), :seed (7), :k (3.0). Returns timing
  in milliseconds, encodes/sec throughput, and mean sparsity/rate metrics."
  [{:keys [n inputs iters seed k]
    :or {n 512 inputs 8 iters 50 seed 7 k 3.0}}]
  (let [xs (make-inputs (long n) (long inputs) (long seed))
        ce (ade/make-adaptive-encoder {:k k :bits? false})
        be (ade/make-adaptive-encoder {:k k :bits? true})
        calls (* (double iters) (double inputs))
        cms (timed-encode ce xs (long iters))
        bms (timed-encode be xs (long iters))
        c-res (mapv (:encode ce) xs)
        b-res (mapv (:encode be) xs)]
    {:n (long n) :inputs (long inputs) :iters (long iters) :k (double k)
     :counts-ms cms :bit-ms bms
     :counts-throughput (/ (* calls 1000.0) cms)
     :bit-throughput (/ (* calls 1000.0) bms)
     :count-sparsity (mean-key :sparsity c-res)
     :bit-sparsity (mean-key :bit-sparsity b-res)
     :mean-abs-count (mean-key :mean-abs-count c-res)
     :mean-max-abs-count (mean-key :max-abs-count c-res)}))

(defn -main [& _]
  (let [b (run-benchmark {})]
    (println "adaptive-encoder benchmark")
    (doseq [[k v] (sort-by key b)]
      (println (name k) v))))
