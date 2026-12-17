(ns holon.lattice.routing
  "Active-set routing for lattice nodes: builds controller candidates from
  each node's projected rate (importance/weight), evidence uncertainty
  (fewer observations -> higher uncertainty) and zero cost, and selects the
  active nodes under the controller's budget."
  (:require [holon.controller :as ctl]
            [holon.lattice.model :as lat]))

(set! *unchecked-math* true)

(defn node-candidates
  "Controller candidates for every node of `model`: :id, :weight (mean
  projected rate), :uncertainty (1/(1 + mean baseline evidence)), :cost 0."
  [model]
  (let [cfg (:config model)
        C (long (:channels cfg))
        rates (lat/predict-rates model)]
    (vec
     (for [node (:nodes model)
           :let [id (:id node)
                 ^doubles r (get rates id)
                 mean-rate (/ (loop [c 0 s 0.0]
                                (if (< c C) (recur (inc c) (+ s (aget r c))) s))
                              (double C))
                 ^doubles tmu (:tmu node)
                 mean-tmu (/ (loop [c 0 s 0.0]
                               (if (< c C) (recur (inc c) (+ s (aget tmu c))) s))
                             (double C))
                 unc (/ 1.0 (+ 1.0 mean-tmu))]]
       {:id id
        :weight mean-rate
        :uncertainty unc
        :cost 0.0}))))

(defn active-nodes
  "Controller-selected active node ids and their utilities."
  [controller model]
  (ctl/select-experts controller (node-candidates model) nil))
