(ns holon.model.unified
  "Unified streaming loop: a hybrid token predictor (TM + readout, delta memory,
  optional GLA expert, optional controller) feeding scope discovery and a
  runtime lattice.

  Each token step:
  1. the hybrid issues a mixture over the next token; if a controller is
     configured only the selected experts contribute;
  2. on learning steps the hybrid experts and pool update;
  3. the token's SDR is passed to the scope runtime, which discovers fine and
     coarse scopes online and creates a lattice node for each new scope;
  4. the token's surprise (-log mixture probability) is observed as the
     lattice node channel for its scope (fine node and coarse parent).

  Sequence boundaries reset the TM state and token context; delta memory, pool,
  GLA expert, scope clusters and lattice nodes persist across sequences."
  (:require [holon.columns.temporal-memory :as tm]
            [holon.model.hybrid :as hybrid]
            [holon.scope.discover :as scope]
            [holon.scope.runtime :as srt]))

(defn make-unified
  "Options: :hybrid-opts (for holon.model.hybrid/make-hybrid),
  :scope-opts (for holon.scope.discover/make-scope), :lattice-cfg (for
  holon.lattice.model/create)."
  [{:keys [hybrid-opts scope-opts lattice-cfg]}]
  {:hybrid (hybrid/make-hybrid hybrid-opts)
   :runtime (srt/make-runtime scope-opts lattice-cfg)
   :prev nil
   :ctx []})

(defn reset-sequence [u]
  (-> u
      (assoc :prev nil :ctx [])
      (assoc-in [:hybrid :tm] (tm/reset (get-in u [:hybrid :tm])))))

(defn step!
  "Process one token `x` in the unified stream. Returns [unified' info]."
  [u x learn?]
  (let [h (:hybrid u)
        [h' info] (hybrid/step-token h (:prev u) (:ctx u) x learn?)
        sdr (nth (:symbols h) (long x))
        obs (double-array [(:surprise info)])
        [rt info2] (if learn?
                     (srt/observe! (:runtime u) sdr obs)
                     [(:runtime u) nil])
        u' (assoc u :hybrid h' :runtime rt :prev (long x)
                  :ctx (conj (:ctx u) (long x)))]
    [u' (assoc info :scope info2)]))

(defn run
  "Train the unified loop online for `epochs` passes over `sequences`.
  Returns {:unified :stats} with mean loss, accuracy, active experts, node and
  scope counts."
  [u sequences epochs]
  (let [[u stats]
        (reduce (fn [[u st] _]
                  (reduce (fn [[u st] seq]
                            (let [u (reset-sequence u)]
                              (reduce (fn [[u st] x]
                                        (let [[u' info] (step! u x true)]
                                          [u' (-> st
                                                  (update :loss + (:loss info))
                                                  (update :correct + (:correct info))
                                                  (update :active + (count (:selected info)))
                                                  (update :n inc))]))
                                      [u st] seq)))
                          [u st] sequences))
                [u {:loss 0.0 :correct 0 :active 0 :n 0}] (range epochs))
        n (max 1 (long (:n stats)))
        model (get-in u [:runtime :model])
        sc (get-in u [:runtime :scope])]
    {:unified u
     :stats {:loss (/ (:loss stats) (double n))
             :accuracy (/ (:correct stats) (double n))
             :mean-active (/ (:active stats) (double n))
             :nodes (count (:nodes model))
             :coarse-scopes (scope/coarse-count sc)
             :fine-scopes (scope/fine-count sc)}}))
