(ns holon.agent.conjugate
  "Small shared conjugate-math helpers used by Bayesian belief/semi-Markov
  models: Dirichlet posterior predictive normalization over dense or sparse
  outcome maps and exponential count decay. Generic, EDN-safe, no state.")

(set! *unchecked-math* true)

(defn finite-number? [x]
  (and (number? x)
       (let [d (double x)]
         (and (== d d) (< (Math/abs d) Double/POSITIVE_INFINITY)))))

(defn check-factor
  "Validate and return a forgetting/shock factor in [0,1]."
  [factor label]
  (when-not (and (finite-number? factor) (<= 0.0 (double factor) 1.0))
    (throw (ex-info (str label " factor must be in [0,1]")
                    {:error :invalid-conjugate :factor factor :label label})))
  (double factor))

(defn decay-map
  "Scale every numeric value in map `m` by `factor`, dropping entries whose
  scaled value is zero (bounded sparse counting)."
  [m ^double factor]
  (if (== factor 1.0)
    m
    (into {}
          (keep (fn [[k v]]
                  (let [v' (* factor (double v))]
                    (when (> v' 0.0) [k v']))))
          m)))

(defn dirichlet-vector
  "Posterior predictive probabilities over n ordered outcomes from counts at
  `offset` with symmetric positive prior."
  [counts ^double prior ^long offset ^long n]
  (let [denom (+ (* (double n) prior)
                 (loop [i 0 acc 0.0]
                   (if (< i n)
                     (recur (inc i) (+ acc (double (nth counts (+ offset i)))))
                     acc)))]
    (vec (for [i (range n)]
           (/ (+ prior (double (nth counts (+ offset i)))) denom)))))

(defn dirichlet-map
  "Posterior predictive probability map over `keys` from sparse count map
  `counts` with symmetric positive prior. Keys include prior mass even when
  unobserved; keys outside `keys` are ignored."
  [counts ^double prior keys]
  (let [ks (vec keys)
        k (count ks)]
    (if (zero? k)
      {}
      (let [denom (+ (* prior (double k))
                     (reduce + 0.0 (map #(double (get counts % 0.0)) ks)))]
        (if (<= denom 0.0)
          {}
          (into {} (for [key ks]
                     [key (/ (+ prior (double (get counts key 0.0))) denom)])))))))
