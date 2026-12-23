(ns holon.hyperbolic.pages
  "Pages (S5): angular spherical codes, derived fanout c, locality/load
  gamma, and the prune/Steiner graph."
  (:require [holon.hyperbolic.geometry :as g]
            [holon.rng :as rng]))

(set! *unchecked-math* true)

(defn spherical-code [^long d ^long beta-k ^long seed]
  (let [a (Math/pow 2 beta-k) r (rng/make-rng seed)]
    (loop [j 0 acc []]
      (if (< j a)
        (let [v (double-array d)]
          (dotimes [i d] (aset v i (- (* 2.0 (rng/next-double! r)) 1.0)))
          (let [n (g/norm2 v)]
            (when (pos? n)
              (let [inv (/ 1.0 (Math/sqrt n))]
                (dotimes [i d] (aset v i (* (aget v i) inv)))))
            (recur (inc j) (conj acc v))))
        acc))))

(defn ang-k ^long [^doubles x code]
  (let [n (g/norm2 x) inv (if (pos? n) (/ 1.0 (Math/sqrt n)) 0.0)
        ux (double-array (alength x))]
    (dotimes [i (alength x)] (aset ux i (* (aget x i) inv)))
    (loop [j 0 bj 0 bv (- 1.7976931348623157E308)]
      (if (< j (count code))
        (let [c (nth code j) d (g/dot ux c)]
          (recur (inc j) (if (> d bv) j bj) (if (> d bv) d bv)))
        bj))))

(defn theta-min ^double [^long a ^long d]
  (Math/pow (double a) (/ -1.0 (double (dec d)))))

(defn fanout ^long [^double r ^doubles delta-rs ^longs idx a-k dks]
  (let [K (alength idx)]
    (loop [i 0 acc 1]
      (if (< i K)
        (let [k (aget idx i) dr (aget delta-rs k)
              tm (theta-min (nth a-k k) (aget dks k))
              rc (Math/ceil (/ r dr))
              ac (Math/ceil (Math/pow (/ r tm) (double (dec (aget dks k)))))]
          (recur (inc i) (* acc rc ac)))
        acc))))

(defn gamma-locality ^double [^double alpha ^double r]
  (- 1.0 (Math/exp (* -1.0 alpha r))))

(defn prune-edge? [u v w alpha-pr]
  (let [duv (g/dist u v) duw (g/dist u w) dwv (g/dist w v)]
    (and (< duw duv) (< dwv (/ duv alpha-pr)))))

(defn steiner-midpoint ^doubles [^doubles u ^doubles v]
  (let [n (alength u) out (double-array n)]
    (dotimes [i n] (aset out i (* 0.5 (+ (aget u i) (aget v i)))))
    (let [nu (g/norm2 u) nv (g/norm2 v) gm (Math/sqrt (* nu nv)) no (g/norm2 out)]
      (if (pos? no)
        (let [s (/ gm no)] (dotimes [i n] (aset out i (* (aget out i) s)))))
      out)))
