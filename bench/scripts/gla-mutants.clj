(ns holon.gla-mutants
  "Finite-difference mutation probe for the GLA FFN/SWA native kernels.
  Run from the repo root: jolt -A:bench bench/scripts/gla-mutants.clj"
  (:require [clojure.string :as str]
            [holon.memory.gla :as gla]
            [holon.rng :as rng]))

(def repo-src "src/holon/memory/gla.clj")
(def src (slurp repo-src))
(def mut-path (str (System/getProperty "java.io.tmpdir") "/holon-gla-mutant.clj"))

(defn replace-in-fn [src fn-start fn-next from to]
  (let [i (.indexOf ^String src ^String fn-start)]
    (when (neg? i) (throw (ex-info "missing fn start" {:fn fn-start})))
    (let [j (.indexOf ^String src ^String fn-next (int i))]
      (when (neg? j) (throw (ex-info "missing fn next" {:fn fn-next})))
      (let [region (subs src i j)]
        (when-not (.contains ^String region ^String from)
          (throw (ex-info "missing mutation source" {:from from})))
        (str (subs src 0 i)
             (str/replace-first region from to)
             (subs src j))))))

(def mutants
  [{:name "drop_b_lag_backward" :scope :backward
    :from "(+ (* dotv inv) (aget P (+ oBLag lag)))" :to "(* dotv inv)"}
   {:name "flip_qk_dot_backward" :scope :backward
    :from "(+ acc (* (aget B (+ bQswa (+ qbase j)))" :to "(- acc (* (aget B (+ bQswa (+ qbase j)))"}
   {:name "drop_softmax_norm_forward" :scope :forward
    :from "(aset swa-scores lag (/ (aget swa-scores lag) total))"
    :to "(aset swa-scores lag (aget swa-scores lag))"}
   {:name "drop_window_cutoff_forward" :scope :forward
    :from "(if (>= (+ t 1) W) W (+ t 1))" :to "(if (>= (+ t 1) W) (- W 1) (+ t 1))"}
   {:name "drop_swa_de_conv_backward" :scope :backward
    :from "(let [dei (+ (aget d-e i)\n                           (if (> W 0) (aget swa-de (+ eoff i)) 0.0))]"
    :to "(let [dei (aget d-e i)]"}
   {:name "ffn_drop_silu_gate_backward" :scope :backward
    :from "du (* dh (* g sg))" :to "du (* dh g)"}
   {:name "ffn_drop_residual_backward" :scope :backward
    :from "(aset do l (+ (aget do l) (* (aget P (+ oWup off)) du)))"
    :to "(aset do l (* (aget P (+ oWup off)) du))"}])

(defn mutate-source [m]
  (let [src' (case (:scope m)
               :forward (replace-in-fn src "(defn- forward-region" "(defn- arr-slice"
                                       (:from m) (:to m))
               :backward (replace-in-fn src "(defn- backward-region" "(defn- buf-stride"
                                        (:from m) (:to m)))]
    (when (= src' src) (throw (ex-info "mutant did not change source" {:name (:name m)})))
    src'))

(def seqs [[0 1 2 3 4 0 1 2 3 4]
           [1 3 0 2 4 1 3 0 2 4]
           [4 2 1 0 3 4 2 1 0 3]])
(def toks [1 2 0 4 3 1])

(defn- loss-of [model tokens]
  (let [f (gla/forward model tokens)]
    (/ (double (:loss f)) (double (max 1 (long (:n-pred f)))))))

(defn- check-entry [model grads eps tokens k i]
  (let [^doubles p (get (:params model) k)
        ^doubles gr (get grads k)
        orig (aget p i)]
    (aset p i (+ orig eps))
    (let [lp (loss-of model tokens)]
      (aset p i (- orig eps))
      (let [lm (loss-of model tokens)]
        (aset p i orig)
        (let [num (/ (- lp lm) (* 2.0 eps))
              ana (aget gr i)
              tol (+ 1e-7 (* 1e-5 (Math/abs ana)))]
          (< (Math/abs (- num ana)) tol))))))

(defn- stats [model tokens]
  (let [grads (gla/backward model (gla/forward model tokens))
        pairs (for [k (keys (:params model))
                    i (range (alength ^doubles (get (:params model) k)))]
                [k i])
        mism (count (remove (fn [[k i]] (check-entry model grads 1e-5 tokens k i)) pairs))]
    {:mismatches mism :checked (count pairs)}))

(defn trained []
  (reduce (fn [m _] (reduce (fn [m s] (:model (gla/train-step! m s {:lr 0.05}))) m seqs))
          (gla/init-model {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :d-ff 4
                           :swa-window 4 :d-swa 3 :seed 3 :conv-kernel 4})
          (range 20)))

(try
  (load-file repo-src)
  (let [base (stats (trained) toks)]
    (println (format "%-28s %s" "unmodified" (pr-str base)))
    (doseq [m mutants]
      (spit mut-path (mutate-source m))
      (load-file mut-path)
      (let [r (stats (trained) toks)]
        (println (format "%-28s %s" (:name m) (pr-str r))))))
  (finally
    (load-file repo-src)))
