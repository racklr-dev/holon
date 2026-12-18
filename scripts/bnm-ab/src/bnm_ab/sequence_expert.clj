(ns bnm-ab.sequence-expert
  "B1 sequence expert and lattice-escalation blend helpers.

  Symbols are five quantized count buckets defined by four edges derived only
  from pre-eval history. Escalation labels and probability mapping use the
  exact holon.lattice.eval/escalated? predicate with the bnm adapter
  eval-options (ratio 1.5, floor 0.04*horizon), never a summed threshold
  approximation. The sequence expert is a small online Holon hybrid
  (TM + delta experts) over the period-total symbol stream."
  (:require [bnm-ab.lattice-adapter :as la]
            [holon.experts.blend :as blend]
            [holon.lattice.eval :as heval]
            [holon.model.hybrid :as hybrid]))

(def expert-eval-options
  "Shared adapter options including the exact default escalation parameters."
  (merge heval/default-options la/eval-options))

(def blend-params
  "Pre-registered B1 blend pool parameters (expert order [lattice sequence])."
  {:initial-log-weights [0.0 0.0]
   :discount 0.99
   :temper 1.0})

(def sequence-expert-params
  "Pre-registered small online sequence expert (hybrid TM+delta over
  quantized period-total symbols)."
  {:vocab 5 :column-count 64 :sym-width 8 :cells-per-column 4
   :seed 61 :temp 4.0 :readout-lr 0.15 :delta-beta 0.8})

(defn quantile-edges
  "Four bucket edges [p50 p75 p90 p97] from `history` (pre-eval only).
  Deterministic nearest-rank quantiles; edges are non-decreasing and >=0."
  [history]
  (let [xs (vec (sort (map #(max 0.0 (double %)) history)))
        n (count xs)]
    (vec (for [p [0.5 0.75 0.9 0.97]]
           (if (pos? n)
             (nth xs (max 0 (min (dec n) (long (Math/floor (* p (dec n)))))))
             0.0)))))

(defn pre-eval-edges
  "Bucket edges computed strictly from the first `edge-hist-end` entries of
  `totals` (complete pre-eval periods; no future outcome can affect them)."
  [totals edge-hist-end]
  (let [n (count totals)
        cut (max 0 (min n (long edge-hist-end)))]
    (quantile-edges (subvec (vec totals) 0 cut))))

(defn symbolize
  "Objective count value -> bucket index 0..4 given four edges."
  [edges x]
  (let [[e0 e1 e2 e3] edges
        x (double x)]
    (cond
      (<= x (double e0)) 0
      (<= x (double e1)) 1
      (<= x (double e2)) 2
      (<= x (double e3)) 3
      :else 4)))

(defn bucket-reps
  "Deterministic representative value for each of the five symbols:
  bucket 0 midpoint [0,e0], buckets 1-3 midpoints of adjacent edges, top
  bucket one half-width above e3 (at least 1.0)."
  [edges]
  (let [[e0 e1 e2 e3] (mapv double edges)
        top-step (max 1.0 (* 0.5 (Math/abs (- e3 e2))))]
    [(/ e0 2.0)
     (/ (+ e0 e1) 2.0)
     (/ (+ e1 e2) 2.0)
     (/ (+ e2 e3) 2.0)
     (+ e3 top-step)]))

(defn escalated?
  "Exact escalation predicate with adapter options."
  [value last horizon]
  (heval/escalated? (double value) (double last) (long horizon)
                    expert-eval-options))

(defn expert-escalation-prob
  "P(escalation) from a next-symbol distribution: sum probabilities of
  buckets whose representative value satisfies `escalated?` against `last`
  and `horizon`."
  [probs edges last horizon]
  (let [reps (bucket-reps edges)]
    (loop [s 0 acc 0.0]
      (if (< s 5)
        (recur (inc s)
               (+ acc (if (escalated? (nth reps s) last horizon)
                        (double (aget ^doubles probs s))
                        0.0)))
        (double acc)))))

(defn make-sequence-expert
  "Fresh online hybrid sequence expert for one series."
  []
  (hybrid/make-hybrid sequence-expert-params))

(defn make-blend-pool
  "Two-expert blend pool [lattice sequence] with pinned params."
  []
  (blend/make-pool 2 {:initial-log-weights
                      (double-array (:initial-log-weights blend-params))
                      :discount (:discount blend-params)
                      :temper (:temper blend-params)}))

(defn categorical
  "Binary categorical probabilities over [not-escalated, escalated]."
  [^double p]
  (let [p (max 0.0 (min 1.0 (double p)))]
    (double-array [(- 1.0 p) p])))

(defn blend-escalation-prob
  "Current mixture P(escalation) for lattice p and sequence p without update."
  [pool p-lattice p-sequence]
  (let [mix (blend/pool-probs pool [(categorical p-lattice)
                                    (categorical p-sequence)])]
    (aget ^doubles mix 1)))

(defn blend-observe!
  "Issue-and-learn for one row: returns pre-update mixture P(escalation) and
  updates pool using the realized binary escalation outcome."
  [pool p-lattice p-sequence escalated]
  (let [expert-probs [(categorical p-lattice) (categorical p-sequence)]
        mix (blend/observe! pool expert-probs (if escalated 1 0))]
    (aget ^doubles mix 1)))
