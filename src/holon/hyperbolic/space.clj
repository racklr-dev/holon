(ns holon.hyperbolic.space
  "Objects (S0), blocks/frames/ranking functional (S2), sizing (S3)."
  (:require [holon.hyperbolic.geometry :as g]))

(set! *unchecked-math* true)

(defn make-space [dks]
  {:dks (long-array dks) :P (reduce + 0 dks) :kappa g/kappa})

(defn block-dim ^long [space ^long k] (aget ^longs (:dks space) k))

(defn block-extract ^doubles [^doubles flat ^long off ^long d]
  (let [out (double-array d)]
    (dotimes [i d] (aset out i (aget flat (+ off i))))
    out))

(defn- code-dot ^double [^longs code f]
  (loop [i 0 s 0.0]
    (if (< i (alength code))
      (let [c (aget code i)] (recur (inc i) (+ s (* c (nth f i)))))
      s)))

(defn support [^longs code frames tau-s]
  (let [K (count frames)]
    (loop [k 0 acc []]
      (if (< k K)
        (let [dot (code-dot code (nth frames k))]
          (recur (inc k) (if (> dot tau-s) (conj acc k) acc)))
        acc))))

(defn frame-weights ^doubles [^longs idx ^doubles gs]
  (let [n (alength idx)
        mx (loop [i 0 m (- 1.7976931348623157E308)]
             (if (< i n) (let [v (aget gs i)] (recur (inc i) (if (> v m) v m))) m))
        out (double-array n)
        s (loop [i 0 s 0.0]
            (if (< i n)
              (let [e (Math/exp (- (aget gs i) mx))] (aset out i e) (recur (inc i) (+ s e)))
              s))]
    (dotimes [i n] (aset out i (/ (aget out i) s)))
    out))

(defn block-offsets [space]
  (let [dks (:dks space) n (alength dks) out (long-array (inc n))]
    (loop [k 0 o 0]
      (if (< k n)
        (do (aset out k o) (recur (inc k) (+ o (aget dks k))))
        (aset out n o)))
    out))

(defn d-q2 ^double [xs ys ^longs idx ^doubles ws space]
  (let [dks (:dks space) offs (block-offsets space)]
    (loop [i 0 s 0.0]
      (if (< i (alength idx))
        (let [k (aget idx i) w (aget ws i) o (aget offs k) dk (aget dks k)
              u (block-extract xs o dk) v (block-extract ys o dk)
              d (g/dist u v)]
          (recur (inc i) (+ s (* w d d))))
        s))))

(defn fiber-term ^double [^double lambda ^doubles zx ^doubles zy]
  (let [d (g/dist zx zy)] (* lambda d d)))

(defn r-max ^double [^double eps] (* 0.5 (Math/log (/ 2.0 eps))))

(defn l-max ^double [^double r-max ^long d ^double b]
  (/ (* r-max (dec d)) (Math/log b)))

(defn b-k ^double [^double h] (Math/exp h))

(defn tau-k ^double [^long d ^double b] (/ (Math/log b) (double (dec d))))

(defn d-k ^long [^double b] (max 2 (min 8 (Math/ceil (+ 1.0 (Math/log b))))))

(defn capacity ^double [^double b ^long d ^double eps]
  (Math/pow b (l-max (r-max eps) d b)))

(defn d-star ^double [^double b ^double alpha] (+ 1.0 (/ (Math/log b) alpha)))
