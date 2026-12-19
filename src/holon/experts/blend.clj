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
  (:refer-clojure :exclude [update])
  (:require [jolt.native :refer [native]]))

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

(defn- weights-region ^doubles [^long n ^doubles lw]
  (native ^{:specialize [n]} [^long n ^doubles lw]
    (let [mx (loop [i 0 m (- 1.7976931348623157E308)]
               (if (< i n)
                 (let [v (aget lw i)]
                   (recur (inc i)
                          (if (not= v v) v (if (> v m) v m))))
                 m))
          s (loop [i 0 s 0.0]
              (if (< i n)
                (recur (inc i) (+ s (Math/exp (- (aget lw i) mx))))
                s))
          log-z (+ mx (Math/log (if (not= s s)
                                  s
                                  (if (> s 1e-300) s 1e-300))))
          w (double-array n)]
      (dotimes [i n] (aset w i (Math/exp (- (aget lw i) log-z))))
      w)))

(defn weights
  "Current expert weights (probability vector summing to one)."
  ^doubles [{:keys [^long n ^doubles log-weights]}]
  (weights-region (long n) log-weights))

(defn- pool-region ^doubles
  [^long n ^long k ^doubles lw ^doubles stack
   ^double discount ^double temper ^long outcome ^boolean learn]
  (native ^{:specialize [n k] :max-variants 16}
          [^long n ^long k ^doubles lw ^doubles stack
           ^double discount ^double temper ^long outcome ^boolean learn]
    (let [mx (loop [i 0 m (- 1.7976931348623157E308)]
               (if (< i n)
                 (let [v (aget lw i)]
                   (recur (inc i)
                          (if (not= v v) v (if (> v m) v m))))
                 m))
          s (loop [i 0 s 0.0]
              (if (< i n)
                (recur (inc i) (+ s (Math/exp (- (aget lw i) mx))))
                s))
          log-z (+ mx (Math/log (if (not= s s)
                                  s
                                  (if (> s 1e-300) s 1e-300))))
          out (double-array k)]
      (dotimes [i n]
        (let [norm (- (aget lw i) log-z)
              wi (Math/exp norm)]
          (if (> wi 0.0)
            (let [base (* i k)]
              (dotimes [c k]
                (aset out c (+ (aget out c)
                               (* wi (aget stack (+ base c)))))))
            nil)
          (if learn
            (let [pi (aget stack (+ (* i k) outcome))
                  clamped (if (not= pi pi)
                            pi
                            (if (> pi 1e-300) pi 1e-300))]
              (aset lw i (+ (* discount norm)
                            (* temper (Math/log clamped)))))
            nil)))
      (if learn
        (let [mx2 (loop [i 0 m (- 1.7976931348623157E308)]
                    (if (< i n)
                      (let [v (aget lw i)]
                        (recur (inc i)
                               (if (not= v v) v (if (> v m) v m))))
                      m))
              s2 (loop [i 0 s 0.0]
                   (if (< i n)
                     (recur (inc i) (+ s (Math/exp (- (aget lw i) mx2))))
                     s))
              log-z2 (+ mx2 (Math/log (if (not= s2 s2)
                                        s2
                                        (if (> s2 1e-300) s2 1e-300))))]
          (dotimes [i n] (aset lw i (- (aget lw i) log-z2))))
        nil)
      out)))

(defn- pack-expert-probs ^doubles [^long n ^long k expert-probs]
  (let [stack (double-array (* n k))]
    (dotimes [i n]
      (System/arraycopy ^doubles (nth expert-probs i) 0 stack (* i k) k))
    stack))

(defn pool-probs
  "Mixture forecast: sum_i weights[i] * expert-probs[i]. `expert-probs` is a
  vector of equal-length double-arrays (one per expert)."
  ^doubles [{:keys [^long n ^doubles log-weights]} expert-probs]
  (let [n (long n)
        k (alength ^doubles (nth expert-probs 0))
        stack (pack-expert-probs n k expert-probs)]
    (pool-region n k log-weights stack 1.0 1.0 -1 false)))

(defn observe!
  "Update the pool after seeing `outcome` (class index) with the experts'
  pre-outcome probabilities `expert-probs`. Returns the mixture probabilities
  that were issued before the update. Mutates log-weights in place. Throws
  when `outcome` is outside [0, k), where k is the expert probability
  length, before touching log-weights."
  [{:keys [^long n ^doubles log-weights ^double discount ^double temper]}
   expert-probs ^long outcome]
  (let [n (long n)
        k (alength ^doubles (nth expert-probs 0))
        outcome (long outcome)]
    (when-not (and (>= outcome 0) (< outcome (long k)))
      (throw (ex-info "blend outcome out of range"
                      {:outcome outcome :k k})))
    (let [stack (pack-expert-probs n k expert-probs)]
      (pool-region n k log-weights stack (double discount) (double temper)
                   outcome true))))

(defn log-score
  "Log probability of `outcome` under a probability vector."
  ^double [^doubles probs ^long outcome]
  (Math/log (Math/max eps (aget probs outcome))))
