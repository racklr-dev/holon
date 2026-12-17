(ns holon.lattice.routing
  "Active-set routing for lattice nodes: builds controller candidates from
  each node's projected rate (importance/weight), evidence uncertainty
  (fewer total observations -> higher uncertainty, tracked separately from
  the local-level tmu so it keeps falling past the level-discount window)
  and zero cost, and selects the active nodes under the controller's budget."
  (:require [holon.controller :as ctl]
            [holon.lattice.model :as lat]))

(set! *unchecked-math* true)

(defn node-candidates
  "Controller candidates for every node of `model` (or only `ids`): :id,
  :weight (mean projected rate), :uncertainty (1/(1 + mean observation
  count)), :cost 0. In sparse descendant updates, absent children receive
  zero observations that count toward :obs, so a child's uncertainty tracks
  its parent-scope exposure."
  ([model] (node-candidates model nil))
  ([model ids]
   (let [cfg (:config model)
         C (long (:channels cfg))
         rates (if (some? ids) (lat/predict-rates model ids) (lat/predict-rates model))
         nodes (:nodes model)
         index (:index model)
         nodes (if (some? ids)
                 (let [wanted (set ids)
                       idxs (mapv (fn [id]
                                    (let [i (get index id)]
                                      (when-not (some? i)
                                        (throw (ex-info "routing requested unknown node ids"
                                                        {:requested (vec wanted)
                                                         :known (mapv :id nodes)})))
                                      (long i)))
                                  wanted)]
                   (mapv (fn [^long i] (nodes i)) (sort idxs)))
                 nodes)]
     (vec
      (for [node nodes
            :let [id (:id node)
                  ^doubles r (get rates id)
                  mean-rate (/ (loop [c 0 s 0.0]
                                 (if (< c C) (recur (inc c) (+ s (aget r c))) s))
                               (double C))
                  ^doubles obs-count (:obs node)
                  mean-obs (/ (loop [c 0 s 0.0]
                                (if (< c C) (recur (inc c) (+ s (aget obs-count c))) s))
                              (double C))
                  unc (/ 1.0 (+ 1.0 mean-obs))]]
        {:id id
         :weight mean-rate
         :uncertainty unc
         :cost 0.0})))))

(defn active-nodes
  "Controller-selected active node ids and their utilities. With `ids`,
  score only those nodes (for sparse streaming paths)."
  ([controller model] (active-nodes controller model nil))
  ([controller model ids]
   (ctl/select-experts controller (node-candidates model ids) nil)))
