(ns holon.hyperbolic.dynamics
  "Dynamics (S7): insert + learned-psi bound, EWMA/CUSUM triggers with
  hysteresis, rebuild scope, epoch cache coherence, plasticity, compaction."
  (:require [holon.hyperbolic.geometry :as g]))

(set! *unchecked-math* true)

(defn insert-step ^doubles [^doubles x-par ^double tau ^doubles e-hat]
  (let [n (alength e-hat) step (double-array n)]
    (dotimes [i n] (aset step i (* tau (aget e-hat i))))
    (g/mobius-add x-par step)))

(defn learned-psi-distortion ^double [^double l-phi ^double eta-theta ^double b-h]
  (* l-phi eta-theta (* 2.0 (Math/sqrt 2.0) b-h)))

(defn ewma-delta-hyp ^double [^double prev ^double lambda ^double q95]
  (+ (* (- 1.0 lambda) prev) (* lambda q95)))

(defn cusum-step ^double [^double prev ^double delta ^double eps ^double varrho]
  (Math/max 0.0 (- (+ prev delta) (+ eps varrho))))

(defn rebuild? [^double miss ^double delta-hi ^double cusum ^double h]
  (or (> miss delta-hi) (> cusum h)))

(defn resume? [^double miss ^double delta-lo] (< miss delta-lo))

(defn rebuild-scope [trigger]
  (case trigger
    :miss    {:reset [:pi :cache] :refine [:vartheta]    :frozen [:psi :kappa]}
    :cusum   {:reset [:pi-k]      :refine [:psi-k]       :frozen [:psi-other]}
    :residual{:reset []           :refine [:new-block]   :frozen [:existing]}
    :hyp-down{:reset [:pi-k]      :refine [:kappa-k->0]  :frozen [:psi]}
    {:reset [] :refine [] :frozen []}))

(defn epoch-bump ^long [^long ep] (inc ep))

(defn cache-hit? [f f-ep ep-t] (and (= f f-ep) (= ep-t ep-t)))

(defn plasticity-eta ^double [^double eta0 ^double r ^double beta]
  (* eta0 (Math/pow r beta)))

(defn weight-from-recency ^double [^double r] (- 1.0 r))

(defn compaction? ^double [^double r-used ^double r-max] (> r-used (* 0.8 r-max)))

(defn compact ^doubles [^doubles a ^doubles x] (g/translate a x))
