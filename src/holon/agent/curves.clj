(ns holon.agent.curves
  "Response curves for utility considerations and priors. The scalar curves
  are ports of utilitai (MIT) `src/utilitai/curves.py`; `keyframe` is a
  piecewise smooth keyframe curve adapted from the Godot Curve semantics of
  Pennycook/godot-utility-ai (MIT)."

  )

(set! *unchecked-math* true)

(defn linear ^double [^double v] v)
(defn inverse-linear ^double [^double v] (- 1.0 v))
(defn quadratic ^double [^double v] (* v v))
(defn inverse-quadratic ^double [^double v] (- 1.0 (* (- 1.0 v) (- 1.0 v))))

(defn clamped
  "Clamp to [0,1], propagating NaN."
  ^double [^double v]
  (if (not= v v)
    v
    (min 1.0 (max 0.0 v))))

(defn logistic
  "Logistic sigmoid with midpoint and steepness (utilitai defaults 0.5, 10)."
  (^double [^double v] (logistic v 0.5 10.0))
  (^double [^double v ^double midpoint ^double steepness]
   (let [z (* steepness (- v midpoint))]
     (if (>= z 0.0)
       (/ 1.0 (+ 1.0 (Math/exp (- z))))
       (let [e (Math/exp z)]
         (/ e (+ 1.0 e)))))))

(defn exponential
  "Normalised exponential curve (base^v - 1)/(base - 1), base > 1."
  (^double [^double v] (exponential v 2.0))
  (^double [^double v ^double base]
   (when (<= base 1.0)
     (throw (ex-info "exponential curve base must be greater than one" {:base base})))
   (/ (- (Math/pow base v) 1.0) (- base 1.0))))

(defn smoothstep
  "Hermite smoothstep 3t^2 - 2t^3 after clamping to [0,1]."
  ^double [^double v]
  (let [t (clamped v)]
    (* t t (- 3.0 (* 2.0 t)))))

(defn is-gt-zero ^double [^double v] (if (> v 0.0) 1.0 0.0))
(defn is-le-zero ^double [^double v] (if (<= v 0.0) 1.0 0.0))

(defn geometric-mean
  "Geometric mean of one or more non-negative values, computed in log space
  so long vectors do not overflow or underflow the running product."
  ^double [values]
  (let [vs (vec (map double values))
        n (count vs)]
    (when (zero? n)
      (throw (ex-info "geometric mean needs at least one value" {:values values})))
    (when (some neg? vs)
      (throw (ex-info "geometric mean values cannot be negative" {:values vs})))
    (if (some zero? vs)
      0.0
      (Math/exp (/ (reduce + 0.0 (map #(Math/log (double %)) vs))
                   (double n))))))

(defn- collapse-duplicate-xs [sorted-points]
  (loop [xs (seq sorted-points) out []]
    (if xs
      (let [p (first xs)
            xv (double (first p))]
        (if (and (seq out)
                 (== xv (double (first (peek out)))))
          (recur (next xs) (conj (pop out) p))
          (recur (next xs) (conj out p))))
      out)))

(defn keyframe
  "Piecewise smoothstep keyframe curve over sorted [x y] control points;
  values outside the point range clamp to the endpoint values. Duplicate x
  control points are collapsed deterministically, keeping the last point
  supplied for that x (no zero-width intervals)."
  ^double [points ^double x]
  (when (empty? points)
    (throw (ex-info "keyframe curve needs at least one point" {:points points})))
  (let [ps (collapse-duplicate-xs (sort-by first points))]
    (if (<= (count ps) 1)
      (double (second (first ps)))
      (cond
        (<= x (double (ffirst ps))) (double (second (first ps)))
        (>= x (double (first (last ps)))) (double (second (last ps)))
        :else
        (loop [i 1]
          (let [[x0 y0] (nth ps (dec i))
                [x1 y1] (nth ps i)]
            (if (<= x (double x1))
              (let [t (/ (- x (double x0)) (- (double x1) (double x0)))
                    s (* t t (- 3.0 (* 2.0 t)))]
                (+ (double y0) (* s (- (double y1) (double y0)))))
              (recur (inc i)))))))))
