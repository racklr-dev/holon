(ns holon.hyperbolic.geometry
  "Mobius ball geometry at fixed curvature kappa = -1 (formalism S1)."
  (:require [holon.numeric :as numeric]))

(set! *unchecked-math* true)

(def kappa -1.0)

(defn norm2 ^double [^doubles x]
  (let [n (alength x)]
    (loop [i 0 s 0.0]
      (if (< i n)
        (let [v (aget x i)] (recur (inc i) (+ s (* v v))))
        s))))

(defn dot ^double [^doubles u ^doubles v]
  (let [n (alength u)]
    (loop [i 0 s 0.0]
      (if (< i n)
        (let [a (aget u i) b (aget v i)] (recur (inc i) (+ s (* a b))))
        s))))

(defn lambda-x ^double [^doubles x] (/ 2.0 (- 1.0 (norm2 x))))

(defn ball? [^doubles x] (< (norm2 x) 1.0))

(defn dist ^double [^doubles u ^doubles v]
  (let [n (alength u) nu (norm2 u) nv (norm2 v)]
    (loop [i 0 s 0.0]
      (if (< i n)
        (let [d (- (aget u i) (aget v i))] (recur (inc i) (+ s (* d d))))
        (let [den (* (- 1.0 nu) (- 1.0 nv))
              num (+ den (* 2.0 s)) x (/ num den)]
          (Math/log (+ x (Math/sqrt (- (* x x) 1.0)))))))))

(defn mobius-add ^doubles [^doubles u ^doubles v]
  (let [n (alength u) nu (norm2 u) nv (norm2 v) uv (dot u v)
        out (double-array n)
        ca (+ 1.0 (* 2.0 uv) nv)
        cb (- 1.0 nu)
        den (+ 1.0 (* 2.0 uv) (* nu nv))]
    (loop [i 0]
      (if (< i n)
        (do (aset out i (/ (+ (* ca (aget u i)) (* cb (aget v i))) den))
            (recur (inc i)))
        out))))

(defn neg ^doubles [^doubles x]
  (let [n (alength x) out (double-array n)]
    (loop [i 0]
      (if (< i n) (do (aset out i (- (aget x i))) (recur (inc i)))
      out))))

(defn mobius-sub [^doubles u ^doubles v] (mobius-add u (neg v)))

(defn gyr ^doubles [^doubles a ^doubles b ^doubles c]
  (mobius-add (neg (mobius-add a b))
              (mobius-add a (mobius-add b c))))

(defn translate ^doubles [^doubles a ^doubles x] (mobius-add a x))

(defn vol-log-growth ^double [^long d ^double r] (* (dec d) r))
