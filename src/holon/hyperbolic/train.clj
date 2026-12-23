(ns holon.hyperbolic.train
  "Optimization (S4): two-timescale split, Brier/log bounds, phi update,
  and the distillation head (KL/Brier)."
  (:require [holon.hyperbolic.geometry :as g]
            [holon.numeric :as numeric]))

(set! *unchecked-math* true)

(defn project-sphere ^doubles [^doubles u ^doubles grad]
  (let [n (alength grad) ud (g/dot u grad) out (double-array n)]
    (dotimes [i n] (aset out i (- (aget grad i) (* ud (aget u i)))))
    (let [nn (g/norm2 out)]
      (if (pos? nn)
        (let [s (/ 1.0 (Math/sqrt nn))]
          (dotimes [i n] (aset out i (* (aget out i) s)))))
      out)))

(defn direction-update ^doubles [^doubles u ^double eta-theta ^doubles grad]
  (let [n (alength u) tmp (double-array n)]
    (dotimes [i n] (aset tmp i (- (aget u i) (* eta-theta (aget grad i)))))
    (project-sphere u tmp)))

(defn magnitude-update ^double [^double r ^double eta-r ^double dr]
  (- r (* eta-r dr)))

(defn riemannian-grad ^doubles [^doubles x ^doubles geuc]
  (let [n (alength geuc) l (g/lambda-x x) inv (/ 1.0 (* l l)) out (double-array n)]
    (dotimes [i n] (aset out i (* inv (aget geuc i))))
    out))

(defn brier-loss ^double [^doubles p ^long pstar]
  (let [n (alength p)]
    (loop [i 0 s 0.0]
      (if (< i n)
        (let [d (- (aget p i) (if (= i pstar) 1.0 0.0))]
          (recur (inc i) (+ s (* d d))))
        s))))

(defn brier-grad-bound ^double [^double b-h] (* 2.0 (Math/sqrt 2.0) b-h))
(defn log-grad-bound ^double [^double b-h ^double pstar] (* b-h (/ 1.0 pstar)))

(defn phi-update ^doubles [^doubles psi ^double eta-theta ^doubles grad]
  (let [n (alength psi) out (double-array n)]
    (dotimes [i n] (aset out i (- (aget psi i) (* eta-theta (aget grad i)))))
    out))

(defn distill-grad ^doubles [^doubles probs ^doubles dist ^double inv-n brier?]
  (let [n (alength probs) out (double-array n) f (if brier? (* 2.0 inv-n) inv-n)]
    (dotimes [i n] (aset out i (* f (- (aget probs i) (aget dist i)))))
    out))

(defn kl ^double [^doubles dist ^doubles probs]
  (let [n (alength dist)]
    (loop [i 0 s 0.0]
      (if (< i n)
        (let [d (aget dist i) p (aget probs i)]
          (recur (inc i) (if (and (pos? d) (pos? p))
                           (+ s (* d (Math/log (/ d p))))
                           s)))
        s))))
