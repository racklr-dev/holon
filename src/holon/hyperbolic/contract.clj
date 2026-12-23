(ns holon.hyperbolic.contract
  "Contract (S6): per-block delta-hyp, thin-support (T), safety reads,
  miss union bound, fallback, liveness."
  (:require [holon.hyperbolic.geometry :as g]))

(set! *unchecked-math* true)

(defn four-point-slack ^double [d12 d34 d13 d24 d14 d23]
  (let [a (+ d12 d34) b (+ d13 d24) m (Math/max (+ d13 d24) (+ d14 d23))]
    (- (Math/max a b) m)))

(defn delta-hyp-block ^double [points]
  (let [n (count points) neg (- 1.7976931348623157E308)]
    (loop [i 0 j 0 k 0 l 0 best neg]
      (if (>= i n)
        best
        (let [q1 (nth points i) q2 (nth points j) q3 (nth points k) q4 (nth points l)
              s (four-point-slack (g/dist q1 q2) (g/dist q3 q4)
                                  (g/dist q1 q3) (g/dist q2 q4)
                                  (g/dist q1 q4) (g/dist q2 q3))
              best2 (if (> s best) s best)]
          (if (< l (dec n))
            (recur i j k (inc l) best2)
            (if (< k (dec n))
              (recur i j (inc k) 0 best2)
              (if (< j (dec n))
                (recur i (inc j) 0 0 best2)
                (recur (inc i) 0 0 0 best2)))))))))

(defn thin-support? ^double [queries resolved?]
  (let [n (count queries)]
    (if (zero? n) 1.0
      (/ (reduce (fn [c q] (if (resolved? q) (inc c) c)) 0 queries) n))))

(defn safety-reads ^long [^long c-kstar ^long b-kstar ^long n-kstar]
  (* c-kstar (Math/ceil (/ (Math/log n-kstar) (Math/log b-kstar)))))

(defn miss-budget ^double [^long k-max ^double delta-target] (/ delta-target k-max))

(defn read-budget ^long [^long k-max ^long max-c] (* k-max max-c))

(defn fallback-expected-reads ^double [^long c ^double gamma] (+ c (/ 1.0 gamma)))

(defn liveness-trigger? [^double delta-hyp ^double eps ^double miss ^double delta-hi]
  (or (> delta-hyp eps) (> miss delta-hi)))
