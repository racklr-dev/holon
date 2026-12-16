(ns holon.experts.blend
  "Evidence-weighted online pooling of expert probability distributions.

  A pool keeps a log-weight per expert. Weights are softmax(log-weights); a
  forecast is the mixture of expert forecasts under those weights. After an
  outcome y is observed, each expert's log-weight is updated by its tempered
  log predictive score:

      log_w_i <- discount * log_w_i + temper * log p_i(y)

  (Hedge / Bayesian model averaging in log space). `discount` < 1 lets the
  pool forget old evidence and adapt when experts switch; `temper` < 1 shrinks
  each step's evidence so a noise expert cannot swing the weights on a few
  lucky predictions and a useless expert costs almost nothing. Weights are
  renormalised in log space (log-sum-exp) after every update."
  (:refer-clojure :exclude [update]))

(set! *unchecked-math* true)

(def ^:private eps 1e-300)

(defn make-pool
  "A pool over `n` experts. Optional :initial-log-weights double-array
  (default all zero, uniform), :discount (default 1.0), :temper (default 1.0)."
  [^long n & [{:keys [initial-log-weights discount temper]
               :or {discount 1.0 temper 1.0}}]]
  {:n n
   :log-weights (or initial-log-weights (double-array n))
   :discount (double discount)
   :temper (double temper)})

(defn- normalize-log-weights! [^doubles lw]
  (let [n (alength lw)
        mx (loop [i 0 m (- (Double/MAX_VALUE))]
             (if (< i n) (recur (inc i) (Math/max (double m) (aget lw i))) m))
        log-z (loop [i 0 s 0.0]
                (if (< i n)
                  (recur (inc i) (+ s (Math/exp (- (aget lw i) mx))))
                  (+ mx (Math/log (max s eps)))))]
    (dotimes [i n] (aset lw i (- (aget lw i) log-z)))
    lw))

(defn weights
  "Current expert weights (probability vector summing to one)."
  ^doubles [{:keys [^long n ^doubles log-weights]}]
  (normalize-log-weights! log-weights)
  (let [w (double-array n)]
    (dotimes [i n] (aset w i (Math/exp (aget log-weights i))))
    w))

(defn pool-probs
  "Mixture forecast: sum_i weights[i] * expert-probs[i]. `expert-probs` is a
  vector of equal-length double-arrays (one per expert)."
  ^doubles [{:keys [^long n] :as pool} expert-probs]
  (let [w (weights pool)
        k (alength ^doubles (nth expert-probs 0))
        out (double-array k)]
    (dotimes [i n]
      (let [wi (aget w i)
            ^doubles p (nth expert-probs i)]
        (when (> wi 0.0)
          (dotimes [c k] (aset out c (+ (aget out c) (* wi (aget p c))))))))
    out))

(defn observe!
  "Update the pool after seeing `outcome` (class index) with the experts'
  pre-outcome probabilities `expert-probs`. Returns the mixture probabilities
  that were issued before the update. Mutates log-weights in place."
  [{:keys [^long n ^doubles log-weights ^double discount ^double temper] :as pool}
   expert-probs ^long outcome]
  (let [mix (pool-probs pool expert-probs)]
    (dotimes [i n]
      (let [^doubles p (nth expert-probs i)
            pi (Math/max eps (aget p outcome))]
        (aset log-weights i (+ (* discount (aget log-weights i))
                               (* temper (Math/log pi))))))
    (normalize-log-weights! log-weights)
    mix))

(defn log-score
  "Log probability of `outcome` under a probability vector."
  ^double [^doubles probs ^long outcome]
  (Math/log (Math/max eps (aget probs outcome))))
