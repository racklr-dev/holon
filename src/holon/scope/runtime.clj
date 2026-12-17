(ns holon.scope.runtime
  "Online streaming glue between scope discovery and the lattice: every new
  fine or coarse scope becomes a lattice node at runtime. Coarse nodes are
  level 1 parents of fine level 0 children, and both observe the channel
  vector of the event in its scope (a parent's own counts track events in its
  scope; bottom-up blending uses its children's rates)."
  (:require [holon.lattice.model :as lat]
            [holon.scope.discover :as scope]))

(defn make-runtime
  "A runtime with an empty lattice model and a fresh two-level scope
  discoverer. `scope-opts` go to `holon.scope.discover/make-scope`; `cfg` goes
  to `holon.lattice.model/create`."
  [scope-opts cfg]
  {:scope (scope/make-scope scope-opts)
   :model (lat/create {:nodes []} cfg)})

(defn- ensure-node [model spec]
  (if (lat/node model (:id spec))
    model
    (lat/add-node model spec)))

(defn observe!
  "Observe one SDR and its channel observation (a double-array). Updates scope
  clusters, creates any new coarse/fine lattice nodes, and feeds the
  observation to both the fine node and its coarse parent. Returns [runtime'
  info] with info {:path :node :coarse-node :created [coarse? fine?]}."
  [{:keys [scope model] :as rt} sdr observation]
  (let [[scope' res] (scope/observe! scope sdr)
        [c-id f-id] (:path res)
        c-node (str "scope/c" c-id)
        f-node (str "scope/f" f-id)
        created-c? (nil? (lat/node model c-node))
        created-f? (nil? (lat/node model f-node))
        model (ensure-node model {:id c-node :level 1})
        model (ensure-node model {:id f-node :level 0 :parents [c-node]})
        bin (long (or (get-in model [:stats :bins]) 0))
        model (lat/observe! model bin {f-node observation c-node observation})]
    [(assoc rt :scope scope' :model model)
     {:path [c-id f-id]
      :node f-node
      :coarse-node c-node
      :created [created-c? created-f?]}]))
