(ns holon.rng
  "A small seedable PRNG (SplitMix64) over a mutable one-long state array.

  Used everywhere a model makes a random choice (synapse sampling, tie
  breaking, cell killing, shuffles) so a seeded run is reproducible and the
  state can be saved and restored. Constants are signed 64-bit forms of the
  SplitMix64 mixers."
  (:refer-clojure :exclude [next]))

(set! *unchecked-math* true)

(def ^:private gamma -7046029254386353131)        ; 0x9E3779B97F4A7C15
(def ^:private mix1 -4658895280553007687)          ; 0xBF58476D1CE4E5B9
(def ^:private mix2 -7723592293110705685)          ; 0x94D049BB133111EB

(defn make-rng
  "A new RNG state array seeded with `seed` (default 42)."
  ([] (make-rng 42))
  ([seed] (long-array [(unchecked-long seed)])))

(defn state ^long [^longs s] (aget s 0))

(defn set-state! [^longs s ^long v] (aset s 0 v) s)

(defn next-long!
  "Next 64-bit value (as a signed long)."
  ^long [^longs s]
  (let [z0 (unchecked-add (aget s 0) gamma)
        _ (aset s 0 z0)
        z1 (unchecked-multiply (bit-xor z0 (unsigned-bit-shift-right z0 30)) mix1)
        z2 (unchecked-multiply (bit-xor z1 (unsigned-bit-shift-right z1 27)) mix2)]
    (bit-xor z2 (unsigned-bit-shift-right z2 31))))

(defn next-double!
  "Uniform double in [0, 1)."
  ^double [^longs s]
  (let [z (next-long! s)]
    (* (double (unsigned-bit-shift-right z 11)) (/ 1.0 9007199254740992.0))))

(defn next-int!
  "Uniform integer in [0, n)."
  ^long [^longs s ^long n]
  (mod (bit-and (next-long! s) 0x7fffffff) n))

(defn permutation
  "A random permutation of 0..n-1 as a long-array (Fisher-Yates)."
  ^longs [^longs s ^long n]
  (let [a (long-array n)]
    (dotimes [i n] (aset a i i))
    (loop [i (dec n)]
      (if (pos? i)
        (let [j (next-int! s (inc i))
              tmp (aget a i)]
          (aset a i (aget a j))
          (aset a j tmp)
          (recur (dec i)))
        a))))

(defn sample-indices
  "k distinct indices in [0, n), uniformly, as a vector (selection order).
  Rejection sampling for sparse samples (k << n), partial Fisher-Yates when
  k is a large fraction of n (where rejection would be slow)."
  [^longs rng ^long n ^long k]
  (when (neg? n)
    (throw (ex-info "n must be non-negative" {:n n})))
  (when (neg? k)
    (throw (ex-info "k must be non-negative" {:k k})))
  (let [k (min k n)]
    (cond
      (zero? k) []
      (< (* 8 k) n)
      (loop [i 0 chosen #{} out []]
        (if (= i k)
          out
          (let [j (next-int! rng n)]
            (if (contains? chosen j)
              (recur i chosen out)
              (recur (inc i) (conj chosen j) (conj out j))))))
      :else
      (let [a (long-array n)]
        (dotimes [i n] (aset a i i))
        (dotimes [i k]
          (let [j (+ i (next-int! rng (- n i)))
                tmp (aget a i)]
            (aset a i (aget a j))
            (aset a j tmp)))
        (vec (java.util.Arrays/copyOf a (int k)))))))

(defn sample-vector
  "k distinct elements of `xs`, chosen uniformly at random, in selection order."
  [^longs rng xs k]
  (let [xs (vec xs)
        n (count xs)
        k (min k n)]
    (if (zero? k)
      []
      (let [idxs (sample-indices rng n k)]
        (mapv #(nth xs %) idxs)))))
