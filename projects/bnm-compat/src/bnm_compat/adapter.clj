(ns bnm-compat.adapter
  "bnm-specific configuration and ontology translation for the compat
  facade. All domain constants and Holon option mapping live here; the
  generic Holon engine knows none of them."
  (:require [bnm.geo :as geo]
            [bnm.ontology :as ont]
            [clojure.string :as str]
            [holon.lattice.eval :as heval]
            [holon.lattice.track :as htrack]))

(def bnm-defaults
  "The reference bayesian-news-model defaults, mirrored here so the facade
  does not depend on bnm.model's inference code. Kept identical to bnm's
  defaults so config maps exposed on the wrapper match."
  {:bin-days 7
   :decays [0.6 0.97]
   :forget 0.99
   :level-discount 0.95
   :prior-weight 8.0
   :share {:mu 0.8
           :self-same 0.6 :self-cross 0.01
           :parent-same 0.05 :parent-cross 0.002
           :neighbor-same 0.03 :neighbor-cross 0.001}
   :scale-split [0.4 0.6]
   :blend-forget 0.95
   :disp-rate 0.02
   :max-growth 20.0
   :max-branching 0.95
   :param-uncertainty true
   :pooling true
   :shock {:sd 0.4 :volume 20.0}
   :level-noise 0.0
   :bottom-up #{:country}
   :spread-mode :coverage
   :scale 1000.0})

(defn merge-config
  "Merge user config over bnm defaults with the same nested-map merge bnm
  uses (:share and :shock merge their keys)."
  [config]
  (merge-with (fn [a b] (if (and (map? a) (some? b)) (merge a b) b))
              bnm-defaults (or config {})))

(def channels
  "The six event channels in bnm.ontology order."
  [:verbal-coop :material-coop :verbal-conflict :protest :coercion :violence])

(def channel-names channels)

(def level-names
  "Numeric level -> bnm.geo level name."
  {0 :leaf 1 :local 2 :country 3 :subregion 4 :region 5 :world})

(def eval-options
  "Domain options supplied to the generic holon lattice evaluation/track
  engine: channel names, escalation channels, scored kinds, kind order,
  excluded outcome levels and track level names/levels."
  {:channels channels
   :escalation-channels [:violence :protest :coercion :verbal-conflict]
   :scored-kinds #{:actor :province :country :subregion}
   :kind-order [:dyad :pair :rest :actor :province :country :subregion :region :world]
   :outcome-exclude-levels #{:region :world}
   :level-names level-names
   :levels #{:local :country :subregion :region :world}})

(defn kind-of [id] (geo/kind id))

(defn annotate-node
  "A structure node with explicit :kind so the generic Holon core needs no
  bnm id regexes (existing explicit :kind wins)."
  [node]
  (if (:kind node) node (assoc node :kind (kind-of (:id node)))))

(defn annotate-structure
  [structure]
  (if (:nodes structure)
    (assoc structure :nodes (mapv annotate-node (:nodes structure)))
    structure))

(defn holon-config
  "Translate the merged bnm config into Holon lattice options. The reference
  semantics are pinned explicitly (no L1, total prior normalization,
  constant-rate dispersion, reference posterior-nb forecast sampler, no
  CUSUM, bnm channels) and overlapping model parameters are copied."
  [cfg]
  (merge {:channels 6
          :alpha-l1 0.0
          :prior-normalize :total
          :disp-update :constant-rate
          :cusum-enabled false
          :forecast-mode :posterior-nb
          :channel-names channels
          ;; Explicit node kinds are annotated into structures; kind-fn is
          ;; the fallback for ids whose node was dropped after a restructure
          ;; (live registered forecasts still score the id's bnm kind).
          :kind-fn kind-of}
         (select-keys cfg [:decays :forget :level-discount :prior-weight
                           :share :scale-split :max-growth :max-branching
                           :blend-forget :disp-rate :pooling :level-noise
                           :param-uncertainty :shock :bottom-up :period-bins
                           :workers])))

(defn channel-index [ch] (ont/channel-index ch))

(defn level-name [level] (get level-names level))

(defn label
  "A readable name for node `id` (same rules as bnm.core/label)."
  [id]
  (cond (geo/country? id) (geo/country-name id)
        (geo/actor? id) (str (geo/country-name (geo/country-of id)) ": "
                             (first (str/split (geo/sectors (subs id 4)) #":")))
        (geo/province? id) (str (geo/country-name (geo/country-of id)) ": "
                                (or (geo/province-name id) (subs id 4)))
        :else id))

(defn eval-options-merged []
  (merge heval/default-options eval-options))

(defn eval-state
  "The generic evaluation state for a compat wrapper: Holon model view with
  the current spread attached to its config for learned shock scales, plus
  calibration/spread/track owned by the wrapper."
  [w]
  (let [lat (:lattice w)
        model (-> lat
                  (assoc :bin (:bin w))
                  (assoc-in [:config :spread] (or (:spread w) {})))]
    {:model model
     :calibration (:calibration w)
     :spread (:spread w)
     :spread-mode (get-in w [:config :spread-mode] :coverage)
     :eval-options eval-options
     :track (:track w)}))

(defn structure-index [structure]
  (into {} (map-indexed (fn [i n] [(:id n) i]) (:nodes structure))))

(defn bnm-level-name [node]
  (get level-names (:level node)))
