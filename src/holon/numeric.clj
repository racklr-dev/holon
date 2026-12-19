(ns holon.numeric
  "Shared native numeric primitives."
  (:require [jolt.native :refer [native]]))

(set! *unchecked-math* true)

(defn softmax-region
  "Numerically stable softmax over a flat double-array of length n. Returns a
  fresh double-array."
  ^doubles [^long n ^doubles z]
  (native ^{:specialize [n] :max-variants 16} [^long n ^doubles z]
    (let [out (double-array n)
          mx (loop [i 0 m (- 1.7976931348623157E308)]
               (if (< i n)
                 (let [v (aget z i)]
                   (recur (inc i) (if (> v m) v m)))
                 m))
          s (loop [i 0 s 0.0]
              (if (< i n)
                (let [e (Math/exp (- (aget z i) mx))]
                  (aset out i e)
                  (recur (inc i) (+ s e)))
                s))]
      (dotimes [i n] (aset out i (/ (aget out i) s)))
      out)))

(defn argmax
  "Index of the maximum value in a non-empty double-array; ties choose the
  lowest index (first element initialized as best, like the previous agent and
  unified loops)."
  ^long [^doubles p]
  (let [n (alength p)]
    (loop [i 1 bi 0 bv (aget p 0)]
      (if (< i n)
        (let [v (aget p i)]
          (recur (inc i) (if (> v bv) i bi) (if (> v bv) v bv)))
        bi))))
