(ns holon.sdr
  "Sparse distributed representations: sorted long-arrays of active bit
  indices. Overlap, union and intersection are the primitives the temporal
  memory and decoders are built on."
  (:require [holon.rng :as rng]))

(set! *unchecked-math* true)

(def ^:private long-array-class (Class/forName "[J"))

(defn sdr?
  "Is x a long-array (an SDR of active bit indices)?"
  [x]
  (instance? long-array-class x))

(defn sdr
  "An SDR from `bits`: deduplicated and sorted into a long-array."
  ^longs [bits]
  (let [xs (sort (distinct (map long bits)))
        n (count xs)
        a (long-array n)]
    (dotimes [i n] (aset a i (long (nth xs i))))
    a))

(defn empty-sdr ^longs [] (long-array 0))

(defn size ^long [^longs a] (alength a))

(defn bits [^longs a] (vec a))

(defn contains-bit? [^longs a ^long bit]
  (loop [lo 0 hi (alength a)]
    (if (< lo hi)
      (let [mid (quot (+ lo hi) 2)
            v (aget a mid)]
        (cond
          (= v bit) true
          (< v bit) (recur (inc mid) hi)
          :else (recur lo mid)))
      false)))

(defn random-sdr
  "An SDR of width `w` drawn from `n` bits using `rng`."
  ^longs [^long n ^long w ^longs rng]
  (sdr (rng/sample-indices rng n w)))

(defn overlap
  "Number of bits active in both SDRs."
  ^long [^longs a ^longs b]
  (let [na (alength a) nb (alength b)]
    (loop [i 0 j 0 acc 0]
      (if (and (< i na) (< j nb))
        (let [x (aget a i) y (aget b j)]
          (cond
            (= x y) (recur (inc i) (inc j) (inc acc))
            (< x y) (recur (inc i) j acc)
            :else (recur i (inc j) acc)))
        acc))))

(defn union-sdr
  "Sorted union of two SDRs."
  ^longs [^longs a ^longs b]
  (let [na (alength a) nb (alength b)
        out (long-array (+ na nb))]
    (loop [i 0 j 0 k 0]
      (cond
        (and (< i na) (< j nb))
        (let [x (aget a i) y (aget b j)]
          (cond
            (= x y) (do (aset out k x) (recur (inc i) (inc j) (inc k)))
            (< x y) (do (aset out k x) (recur (inc i) j (inc k)))
            :else (do (aset out k y) (recur i (inc j) (inc k)))))
        (< i na) (do (aset out k (aget a i)) (recur (inc i) j (inc k)))
        (< j nb) (do (aset out k (aget b j)) (recur i (inc j) (inc k)))
        :else (java.util.Arrays/copyOf out (int k))))))

(defn union-many
  "Sorted union of any number of SDRs."
  ^longs [sdrs]
  (reduce union-sdr (empty-sdr) sdrs))

(defn intersect-sdr
  "Sorted intersection of two SDRs."
  ^longs [^longs a ^longs b]
  (let [na (alength a) nb (alength b)
        out (long-array (min na nb))]
    (loop [i 0 j 0 k 0]
      (if (and (< i na) (< j nb))
        (let [x (aget a i) y (aget b j)]
          (cond
            (= x y) (do (aset out k x) (recur (inc i) (inc j) (inc k)))
            (< x y) (recur (inc i) j k)
            :else (recur i (inc j) k)))
        (java.util.Arrays/copyOf out (int k))))))
