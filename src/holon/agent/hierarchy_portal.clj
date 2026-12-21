(ns holon.agent.hierarchy-portal
  "Build empirical transition-graph rows for top-down portal diffusion.
  Level 1 uses primitive partitioner counts over microstates; higher levels
  use child-level semi-Markov basin transition counts."
  (:require [holon.agent.graph :as graph]
            [holon.agent.hierarchy-consolidation :as consolidation]
            [holon.agent.hierarchy-planner :as planner]))

(set! *unchecked-math* true)

(defn- portal-counts [coord level-index]
  (if (= 1 (long level-index))
    (get-in coord [:consolidation :partitioner :counts] {})
    (consolidation/level-transition-counts
     (get-in coord [:levels (dec (long level-index))]))))

(defn- portal-states [coord level-index counts]
  (if (= 1 (long level-index))
    (distinct (concat (keys counts) (mapcat keys (vals counts))))
    (planner/basin-ids (get-in coord [:levels (dec (long level-index))]))))

(defn graph-rows [coord level-index]
  (let [counts (portal-counts coord level-index)
        states (vec (portal-states coord level-index counts))]
    (:rows (graph/transition-graph
            {:states states :counts counts}
            {:min-edge-count 1.0e-12}))))

(defn selection-ctx [coord level-index ctx]
  (let [steps (get-in coord [:config :top-down :portal-diffusion-steps] 0)]
    (if (pos? (long steps))
      (assoc ctx :portal-rows (graph-rows coord level-index))
      ctx)))
