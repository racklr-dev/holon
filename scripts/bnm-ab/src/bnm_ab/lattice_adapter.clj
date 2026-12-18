(ns bnm-ab.lattice-adapter
  "bnm-specific concrete adapter around the generic holon lattice model.

  holon.lattice.model knows nothing about bnm ids or kinds: it resolves a
  node's kind from explicit :kind, optional config :kind-fn, or :default.
  This adapter owns bnm.geo/kind classification, annotates structures with
  explicit :kind before create/restructure, and exposes the bnm-compatible
  holon construction/pooling wrappers and share defaults used by the A/B
  harness. Normalization/routing state (exposure EMA, volumes) lives with
  the live adapter; this namespace owns structure kind annotation and
  construction wrappers."
  (:require [augur.calibrate :as pcal]
            [bnm.geo :as geo]
            [holon.lattice.calibrate :as cal]
            [holon.lattice.eval :as ev]
            [holon.lattice.model :as lat]
            [holon.lattice.store :as lst]
            [holon.lattice.track :as track]
            [holon.store :as store]))

(def bnm-share
  "bnm.model's sparse hierarchical prior share map, mirrored by holon's
  bnm-like defaults (the adapter keeps the concrete reference here)."
  {:mu 0.8
   :self-same 0.6 :self-cross 0.01
   :parent-same 0.05 :parent-cross 0.002
   :neighbor-same 0.03 :neighbor-cross 0.001})

(def eval-options
  "Domain evaluation options supplied by this adapter to the generic
  holon.lattice.eval and holon.lattice.track engines: ontology channel names,
  escalation channels, scored kinds, kind order, excluded outcome levels and
  track level names/levels."
  {:channels [:verbal-coop :material-coop :verbal-conflict
              :protest :coercion :violence]
   :escalation-channels [:violence :protest :coercion :verbal-conflict]
   :scored-kinds #{:actor :province :country :subregion}
   :kind-order [:dyad :pair :rest :actor :province :country :subregion :region :world]
   :outcome-exclude-levels #{:region :world}
   :level-names {0 :leaf 1 :local 2 :country 3 :subregion 4 :region 5 :world}
   :levels #{:local :country :subregion :region :world}})

(def default-config
  "Default holon config merged by `create-holon` (bnm has six channels).
  Historical Stage 1a/1b contract arms pinned the pre-parity Holon options
  (L1 penalty, per-kind prior normalization, adaptive dispersion), so the
  adapter keeps them explicitly; the engine core defaults are bnm-equivalent."
  {:channels 6
   :alpha-l1 1.0
   :prior-normalize :kind
   :disp-update :adaptive-rate
   :disp-rate 0.2
   :forecast-mode :per-channel
   :channel-names [:verbal-coop :material-coop :verbal-conflict
                   :protest :coercion :violence]})

(defn kind-of
  "bnm node kind from the bnm.geo id syntax: :world :region :subregion
  :dyad :pair :rest :actor :province :country."
  [id]
  (geo/kind id))

(defn annotate-node
  "A structure node with explicit :kind (existing :kind wins, else bnm.geo
  kind of the id)."
  [node]
  (if (:kind node)
    node
    (assoc node :kind (kind-of (:id node)))))

(defn annotate-structure
  "Structure with every node carrying explicit :kind so core pooling sees
  bnm kinds without bnm regexes in the library."
  [structure]
  (if (:nodes structure)
    (assoc structure :nodes (mapv annotate-node (:nodes structure)))
    structure))

(defn create-holon
  "Create a holon lattice model over a bnm structure (nodes annotated with
  :kind) with adapter defaults merged with `config`."
  ([structure] (create-holon structure {}))
  ([structure config]
   (lat/create (annotate-structure structure) (merge default-config config))))

(defn restructure-holon
  "Restructure a holon model to a new bnm structure (nodes annotated with
  :kind), carrying learned state per holon.lattice.model/restructure."
  [model structure]
  (lat/restructure model (annotate-structure structure)))

(defn add-node
  "Add one annotated node to a holon model."
  [model node]
  (lat/add-node model (annotate-node node)))

(defn learn-pool
  "Empirical-Bayes pool over the model's kinds (generic core implementation)."
  [model]
  (lat/learn-pool model))

(defn pool->data [pool] (lat/pool->data pool))
(defn data->pool [data] (lat/data->pool data))


;; --- D3 evaluation/calibration state (owned by adapter, not core model) --------------------

(def bnm-spread-mode
  "Default bnm forecast spread calibration mode."
  :coverage)

(defn eval-state
  "Evaluation state owned by the bnm adapter: the holon model plus
  escalation probability calibration, period spread calibration, spread
  mode and live track state (see holon.lattice.track). holon.lattice.model
  itself carries none of these."
  ([model] (eval-state model {}))
  ([model {:keys [calibration spread spread-mode track]}]
   {:model model
    :calibration (or calibration {})
    :spread (or spread {})
    :spread-mode (or spread-mode bnm-spread-mode)
    :eval-options eval-options
    :track (or track {})}))

(defn prepare-forecast
  "Prepare a holon forecast for holon.lattice.eval scoring using the
  adapter state's calibration/spread/spread-mode."
  [state fc opts]
  (ev/prepare-forecast (:model state) fc
                       (merge {:calibration (:calibration state)
                               :spread (:spread state)
                               :spread-mode (:spread-mode state)
                               :eval-options (or (:eval-options state) eval-options)}
                              opts)))

(defn learn-period
  "Update adapter evaluation state after a scored period: augur probability
  calibration from outcomes and period spread calibration from rows under
  the state's spread mode (plus learned shock when configured)."
  [state rows outcomes]
  (let [cfg (get-in state [:model :config] {})]
    (cond-> state
      (seq outcomes)
      (assoc :calibration (pcal/learn (or (:calibration state) {}) outcomes cal/probability))
      (seq rows)
      (assoc :spread (cal/learn-by (or (:spread-mode state) bnm-spread-mode)
                                   (or (:spread state) {}) rows
                                   (cal/shock-learning cfg))))))


(def eval-part :eval-state)

(defn save-state!
  "Save the adapter evaluation state (model via holon.lattice.store plus
  calibration/spread/spread-mode/track as the :eval-state part) to a
  holon.store/ModelStore in one transaction. Returns the state."
  ([store state] (save-state! store state nil))
  ([store state extra-parts]
   (let [m (lst/save-model!
            store (:model state)
            (merge {eval-part {:calibration (or (:calibration state) {})
                               :spread (or (:spread state) {})
                               :spread-mode (:spread-mode state)
                               :track (when (seq (:track state))
                                        (track/->part (:track state)))}}
                   extra-parts))]
     (assoc state :model m))))

(defn load-state
  "The adapter evaluation state saved in `store`, or nil when empty."
  [store]
  (when-let [m (lst/load-model store)]
    (let [p (or (store/read-part store eval-part) {})
          tr (track/<-part (:track p))]
      (eval-state m {:calibration (or (:calibration p) {})
                     :spread (or (:spread p) {})
                     :spread-mode (:spread-mode p)
                     :track (or tr {})}))))
