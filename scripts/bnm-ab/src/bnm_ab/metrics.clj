(ns bnm-ab.metrics
  "Frozen common scoring metrics for the bnm/holon A/B (Stage 0 contract).
  All functions are pure and shared by both models."
  (:require [augur.math :as m]))

(def channels 6)

(defn poisson-log-score
  "Negative log Poisson pmf of count y at mean lam (clamped >= 1e-12)."
  ^double [^double y ^double lam]
  (let [l (Math/max 1e-12 (double lam))
        yy (double y)]
    (- (+ (* yy (Math/log l)) (- l) (- (m/log-gamma (+ 1.0 yy)))))))

(defn brier-exceedance
  "Brier score for the event y > 0 given predicted probability p."
  ^double [^double p ^double y]
  (let [o (if (> (double y) 0.0) 1.0 0.0)
        d (- (double p) o)]
    (* d d)))

(def ^:private q-lo-idx 0)
(def ^:private q-hi-idx 1)

(defn interval-bounds
  "10/90 empirical quantile bounds from a double array of samples, using the
  same nearest-rank indices as holon.lattice.model/forecast: sorted index
  (quot n 10) for lo and (quot (* 9 n) 10) for hi."
  [^doubles samples]
  (let [n (alength samples)
        a (aclone samples)]
    (java.util.Arrays/sort a)
    [(aget a (min (dec n) (quot n 10)))
     (aget a (min (dec n) (quot (* 9 n) 10)))]))

(defn coverage
  "1.0 when y is inside [lo, hi], else 0.0."
  ^double [^double lo ^double hi ^double y]
  (if (and (>= (double y) (double lo)) (<= (double y) (double hi))) 1.0 0.0))

(defn p-any-samples
  "Empirical P(count > 0) from a sample array."
  ^double [^doubles samples]
  (let [n (alength samples)]
    (if (zero? n)
      0.0
      (loop [i 0 k 0]
        (if (< i n)
          (recur (inc i) (if (> (aget samples i) 0.0) (inc k) k))
          (/ (double k) (double n)))))))

(defn sample-mean
  ^double [^doubles samples]
  (let [n (alength samples)]
    (if (zero? n)
      0.0
      (/ (loop [i 0 s 0.0]
           (if (< i n) (recur (inc i) (+ s (aget samples i))) s))
         (double n)))))

(defn crps-samples
  "Empirical CRPS of samples at outcome y (sorted formula):
  mean_i |x_i - y| - (1/n^2) * sum over i of (2i - n + 1) * x_(i)."
  ^double [^doubles samples ^double y]
  (let [n (alength samples)]
    (if (zero? n)
      0.0
      (let [a (aclone samples)]
        (java.util.Arrays/sort a)
        (let [term1 (loop [i 0 s 0.0]
                      (if (< i n)
                        (recur (inc i) (+ s (Math/abs (- (aget a i) (double y)))))
                        (/ s (double n))))
              term2 (loop [i 0 s 0.0]
                      (if (< i n)
                        (let [coeff (double (+ (* 2 i) (- 1 n)))]
                          (recur (inc i) (+ s (* coeff (aget a i)))))
                        (/ s (* (double n) (double n)))))]
          (- term1 term2))))))

;; --- link metrics -------------------------------------------------------------

(defn auroc
  "AUROC of binary labels (:label true/false) ranked by :score; ties count
  one half. Returns 0.5 when either class is empty."
  [scored]
  (let [pos (filter :label scored)
        neg (remove :label scored)]
    (if (or (empty? pos) (empty? neg))
      0.5
      (let [wins (loop [ps pos acc 0.0]
                   (if (seq ps)
                     (let [sp (double (:score (first ps)))]
                       (recur (rest ps)
                              (+ acc (reduce (fn [a n]
                                               (let [sn (double (:score n))]
                                                 (+ a (cond (> sp sn) 1.0 (= sp sn) 0.5 :else 0.0))))
                                            0.0 neg))))
                     acc))]
        (/ wins (* (double (count pos)) (double (count neg))))))))

(defn average-precision
  "Tie-aware average precision: sum over score groups descending of
  precision at the end of the group times the increase in recall."
  [scored]
  (let [pos (count (filter :label scored))
        ordered (sort-by (comp - :score) scored)]
    (if (zero? pos)
      0.0
      (loop [xs ordered tp 0.0 fp 0.0 prev-r 0.0 ap 0.0]
        (if (seq xs)
          (let [s (double (:score (first xs)))
                grp (take-while #(= s (double (:score %))) xs)
                rest (drop (count grp) xs)
                tp' (+ tp (double (count (filter :label grp))))
                fp' (+ fp (double (count (remove :label grp))))
                r (/ tp' (double pos))
                p (if (pos? (+ tp' fp')) (/ tp' (+ tp' fp')) 0.0)]
            (recur rest tp' fp' r (+ ap (* (- r prev-r) p))))
          ap)))))

(defn precision-recall-at
  "Precision, recall and selected count for links with score >= threshold."
  [scored ^double threshold]
  (let [sel (filter #(>= (double (:score %)) threshold) scored)
        tp (count (filter :label sel))
        fp (- (count sel) tp)
        pos (count (filter :label scored))]
    {:precision (if (pos? (count sel)) (/ (double tp) (double (count sel))) 0.0)
     :recall (if (pos? pos) (/ (double tp) (double pos)) 0.0)
     :selected (count sel) :tp tp :fp fp}))

(defn zeroed-fraction
  "Fraction of decoy links whose learned strength is below threshold."
  [scored ^double threshold]
  (let [neg (remove :label scored)]
    (if (empty? neg)
      1.0
      (/ (double (count (filter #(< (double (:score %)) threshold) neg)))
         (double (count neg))))))

;; --- probability calibration ---------------------------------------------------

(defn reliability
  "10 equal-width reliability bins for exceedance probabilities; returns
  {:n :ece :bins [{:lo :hi :n :mean-p :empirical} ...]}."
  [pairs]
  (let [n (count pairs)
        bins (mapv (fn [i]
                     (let [lo (* 0.1 i) hi (* 0.1 (inc i))
                           in (filter (fn [[p _]]
                                        (let [pp (double p)]
                                          (if (= i 9)
                                            (and (>= pp lo) (<= pp hi))
                                            (and (>= pp lo) (< pp hi)))))
                                      pairs)
                           m (count in)]
                       {:lo lo :hi hi :n m
                        :mean-p (if (pos? m) (/ (reduce + (map (comp double first) in)) m) 0.0)
                        :empirical (if (pos? m) (/ (reduce + (map (fn [[_ y]] (double (if (> (double y) 0.0) 1.0 0.0))) in)) m) 0.0)}))
                   (range 10))
        ece (if (pos? n)
              (reduce + (map (fn [b]
                               (* (/ (double (:n b)) (double n))
                                  (Math/abs (- (double (:mean-p b)) (double (:empirical b))))))
                             bins))
              0.0)]
    {:n n :ece ece :bins bins}))

;; --- self-test ------------------------------------------------------------------

(defn self-test
  "Checks metric formulas on known values; throws on mismatch."
  []
  ;; Poisson log score: y=0, lam=2 -> -log(e^-2)=2; y=1, lam=2 -> -log(2e^-2)=2-log2
  (assert (< (Math/abs (- (poisson-log-score 0.0 2.0) 2.0)) 1e-12))
  (assert (< (Math/abs (- (poisson-log-score 1.0 2.0) (- 2.0 (Math/log 2.0)))) 1e-12))
  ;; pmf sums to one over y=0..80 for lam=3
  (let [tot (reduce + (for [y (range 81)] (Math/exp (- (poisson-log-score (double y) 3.0)))))]
    (assert (< (Math/abs (- 1.0 tot)) 1e-9)))
  ;; Brier exceedance
  (assert (< (Math/abs (- (brier-exceedance 0.8 1.0) 0.04)) 1e-12))
  (assert (< (Math/abs (- (brier-exceedance 0.8 0.0) 0.64)) 1e-12))
  ;; interval bounds on known 0..10 array: n=11, lo idx 1 ->1, hi idx 9 ->9
  (let [[lo hi] (interval-bounds (double-array (range 11)))]
    (assert (= 1.0 lo)) (assert (= 9.0 hi))
    (assert (= 1.0 (coverage lo hi 5.0)))
    (assert (= 0.0 (coverage lo hi 0.0))))
  ;; p-any and mean
  (assert (= 0.5 (p-any-samples (double-array [0.0 1.0 0.0 2.0]))))
  (assert (= 1.25 (sample-mean (double-array [0.0 1.0 2.0 2.0]))))
  ;; empirical CRPS known cases: degenerate, two-point, symmetric
  (assert (< (Math/abs (crps-samples (double-array [5.0]) 5.0)) 1e-12))
  (assert (< (Math/abs (- (crps-samples (double-array [0.0 1.0]) 0.5) 0.25)) 1e-12))
  (assert (< (Math/abs (- (crps-samples (double-array [0.0 2.0]) 1.0) 0.5)) 1e-12))
  (assert (< (Math/abs (- (crps-samples (double-array [1.0 1.0 1.0]) 2.0) 1.0)) 1e-12))
  ;; AUROC/AP
  (let [perfect [{:score 0.9 :label true} {:score 0.8 :label true}
                 {:score 0.1 :label false} {:score 0.05 :label false}]
        tied [{:score 0.5 :label true} {:score 0.5 :label false}
              {:score 0.5 :label true} {:score 0.5 :label false}]]
    (assert (= 1.0 (auroc perfect)))
    (assert (= 1.0 (average-precision perfect)))
    (assert (= 0.875 (auroc [{:score 1.0 :label true} {:score 0.5 :label false}
                             {:score 0.5 :label true} {:score 0.1 :label false}])))
    (assert (= 0.5 (average-precision tied)))
    (assert (= {:precision 1.0 :recall 1.0 :selected 2 :tp 2 :fp 0}
               (select-keys (precision-recall-at perfect 0.5) [:precision :recall :selected :tp :fp])))
    (assert (= 1.0 (zeroed-fraction perfect 0.2)))
    (assert (= 0.0 (zeroed-fraction perfect 0.0))))
  ;; reliability
  (let [{:keys [ece bins]} (reliability [[1.0 1.0] [1.0 1.0] [0.0 0.0] [0.0 0.0]])]
    (assert (< (Math/abs (double ece)) 1e-9))
    (assert (= 4 (reduce + (map :n bins)))))
  true)
