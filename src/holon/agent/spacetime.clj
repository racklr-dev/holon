(ns holon.agent.spacetime
  "Shared multiscale spatial addresses and raw-tick event coordinates for
  generic learned state graphs. Duration statistics scale retrieval windows;
  they never rewrite event identity or historical addresses."
  (:require [holon.agent.hierarchy-goals :as goals]
            [holon.agent.semimarkov :as sm]
            [holon.spatial :as spatial]
            [holon.spatial.online :as online]))

(set! *unchecked-math* true)

(def default-resolutions {0 5 1 2 2 1})

(defn- level-index [level]
  (long (if (map? level) (:level level 0) level)))

(defn- resolution-for [level {:keys [resolution resolutions]}]
  (let [idx (level-index level)]
    (long (or resolution
              (get resolutions idx)
              (get default-resolutions (min 2 (max 0 idx)))))))

(defn- unit-vector [[lon lat]]
  (let [lon (Math/toRadians (double lon))
        lat (Math/toRadians (double lat))]
    [(* (Math/cos lat) (Math/cos lon))
     (* (Math/cos lat) (Math/sin lon))
     (Math/sin lat)]))

(defn- offline-address [layout id]
  (when-let [idx (get (:id->index layout) id)]
    (aget ^longs (:addresses layout) (long idx))))

(defn- project-cell [layout addr resolution]
  (let [target (long resolution)
        current (long (:L layout))]
    (cond
      (= target current) addr
      (< target current) (spatial/cell-parent addr target)
      :else (online/raw-cell target (unit-vector (spatial/cell->lon-lat addr))))))

(defn- cell-at [layout state-id resolution]
  (cond
    (nil? layout) nil
    (map? (:id->slot layout)) (online/cell-for-id layout state-id resolution)
    :else (when-let [addr (offline-address layout state-id)]
            (project-cell layout addr resolution))))

(defn- current-duration [level]
  (when (map? level)
    (let [model (:semimarkov level)
          basin (get-in level [:current :basin])
          oid (get-in level [:current :option])]
      (when (and model basin oid
                 (contains? (:options model) oid))
        (sm/duration-node model basin oid)))))

(defn level-frame
  "Return the current generic spacetime coordinate for a level and state ID.
  `:tick` is carried unchanged; `:sojourn-scale` is the current option's
  predictive duration mean and is intended only for retrieval windows."
  [{:keys [level layout state-id regime-epoch tick] :as opts}]
  (let [resolution (resolution-for level opts)
        cell (cell-at layout state-id resolution)]
    (cond-> {:level (level-index level)
             :cell-id cell
             :cell-p2 (when cell (spatial/cell-parent cell 1))
             :cell-p1 (when cell (spatial/cell-parent cell (min 2 resolution)))
             :layout-epoch (long (or (:address-epoch layout) 0))
             :regime-epoch (long (or regime-epoch 0))
             :sojourn-scale (if-let [node (current-duration level)]
                              (sm/duration-predictive-mean node)
                              1.0)}
      (some? tick) (assoc :tick (long tick)))))

(defn where-block [layout state-id]
  (cond
    (nil? layout) nil
    (map? (:id->slot layout)) (online/where-block layout [state-id]
                                                  {:parent-resolution 1 :k 0})
    :else (spatial/where-block layout [state-id]
                               {:parent-resolution 1 :k 0})))

(defn spatial-ring
  "Immediate generic A5 neighbors of a cell at the same resolution."
  [cell]
  (vec (spatial/cell-neighbors cell)))

(defn where-apical-bits
  "Project current where-block bits into the disjoint spatial apical region."
  [{:keys [level layout state-id registry max-levels apical-size]}]
  (let [registry (or registry (goals/empty-registry 64 4))]
    (if-let [block (where-block layout state-id)]
      (goals/where-apical-bits
       registry (level-index level) (long (or max-levels 0))
       (mapv first (:support block)) (long apical-size))
      [])))
