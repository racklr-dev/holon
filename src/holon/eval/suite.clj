(ns holon.eval.suite
  "Evaluation discipline: forecasts are
  issued before each bin, resolved after it, scored by Brier and log loss in
  the ledger, and compared against a climatology baseline. A candidate input
  or link is tested nested (with vs without it) and against a placebo (the
  same kind of input with no mechanism behind it); an input whose gain its
  placebo matches is not accepted (PRINCIPLES 5, selection pressure)."
  (:require [holon.lattice.ledger :as ledger]
            [holon.lattice.model :as lat]))

(set! *unchecked-math* true)

(defn run-online
  "Feed `bins` to `model` online; before each bin forecast P(count > 0) for
  [node channel] on the ledger, resolve after seeing the bin, and track an
  expanding empirical exceedance-rate climatology baseline (the fraction of
  past bins with count > 0, matching the resolved outcome rather than the
  Poisson 1 - exp(-mean count) approximation). Returns per-bin Briers and the
  ledger."
  [model bins node ^long channel]
  (let [V (long channel)]
    (loop [t 0 m model
           led (ledger/make-ledger)
           briers []
           clim-briers []
           positives 0
           n-seen 0]
      (if (< t (count bins))
        (let [bin (bins t)
              rates (lat/predict-rates m)
              r (get rates node)
              rate (max 0.0 (aget ^doubles r V))
              p-model (- 1.0 (Math/exp (- rate)))
              p-clim (if (pos? n-seen)
                       (/ (double positives) (double n-seen))
                       0.5)
              [led id] (ledger/issue! led {:prob p-model :node node :channel V :t t})
              y (aget ^doubles (get bin node) V)
              outcome (if (pos? y) 1 0)
              led (ledger/resolve! led id outcome)
              m (lat/observe! m t bin)]
          (recur (inc t) m led
                 (conj briers (* (- p-model outcome) (- p-model outcome)))
                 (conj clim-briers (* (- p-clim outcome) (- p-clim outcome)))
                 (+ positives outcome) (inc n-seen)))
        {:model m :ledger led :brier briers :clim-brier clim-briers}))))

(defn- mean-range [xs a b]
  (let [a (min (long a) (count xs))
        b (min (long b) (count xs))
        n (max 1 (- b a))]
    (/ (reduce + (subvec (vec xs) a b)) (double n))))

(defn evaluate-structure
  "Train `structure` online on `bins` and report Brier skill after `burnin`.
  Returns {:brier :clim-brier :skill :n :model :ledger :ledger-scores}."
  [{:keys [structure cfg bins target channel burnin]
    :or {burnin 100}}]
  (let [model0 (lat/create structure cfg)
        res (run-online model0 bins target channel)
        n (count bins)
        mb (mean-range (:brier res) burnin n)
        cb (mean-range (:clim-brier res) burnin n)]
    {:brier mb
     :clim-brier cb
     :skill (- 1.0 (/ mb (max 1e-12 cb)))
     :n (- n (min burnin n))
     :model (:model res)
     :ledger (:ledger res)
     :ledger-scores (ledger/scores (:ledger res))}))

(defn nested-placebo
  "Compare a candidate model (`structure-full`) against the same model without
  the candidate input (`structure-nested`) and with a placebo input in its
  place (`structure-placebo`).

  nested-gain  = brier(nested) - brier(full)       (> 0: the input helps)
  placebo-gain = brier(nested) - brier(placebo)    (what a placebo buys)

  Passes when the nested gain exceeds :min-gain and beats the placebo gain by
  at least :min-margin."
  [{:keys [min-gain min-margin]
    :or {min-gain 1e-4 min-margin 1e-4}
    :as opts}]
  (let [full (evaluate-structure (assoc opts :structure (:structure-full opts)))
        nested (evaluate-structure (assoc opts :structure (:structure-nested opts)))
        placebo (evaluate-structure (assoc opts :structure (:structure-placebo opts)))
        ng (- (:brier nested) (:brier full))
        pg (- (:brier nested) (:brier placebo))]
    {:full full
     :nested nested
     :placebo placebo
     :nested-gain ng
     :placebo-gain pg
     :pass? (and (> ng (double min-gain))
                 (> (- ng pg) (double min-margin)))}))
