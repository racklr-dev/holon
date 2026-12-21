(ns holon.agent.hierarchy-planner
  "Relational option EFE scoring and precision-weighted top-down state-prior
  projection helpers for hierarchy DecisionLevels."
  (:require [holon.agent.goals :as goals]
            [holon.agent.graph :as graph]
            [holon.agent.grounding :as grounding]
            [holon.agent.hierarchy-model :as model]
            [holon.agent.hierarchy-option-planning :as option-planning]
            [holon.agent.semimarkov :as sm]
            [holon.canonical :as canon]))

(set! *unchecked-math* true)

(def invalid! model/invalid!)
(def basin-ids model/basin-ids)
(def basin-index-map model/basin-index-map)
(def available-option-ids model/available-option-ids)
(def option-records model/option-records)
(def outcomes-count model/outcomes-count)
(def preference-vector model/preference-vector)

(defn option-action-model
  "Return the sparse option-aware planning model rooted at `basin` with `oids`
  root options (see `hierarchy-option-planning/option-action-model`)."
  [level basin oids]
  (option-planning/option-action-model level basin oids))

(defn- check-selection! [basin oids sidx]
  (when (empty? oids)
    (invalid! "no relational options for current basin" {:basin basin}))
  (when (nil? sidx)
    (invalid! "current basin missing from level basin map" {:basin basin})))

(defn- selection-map [level oids res]
  (let [chosen (long (:chosen res))
        oid (nth oids chosen)
        opt (get-in level [:semimarkov :options oid])
        terms (get-in res [:candidate-scores chosen :terms] {})]
    {:option oid :option-index chosen :kind (:kind opt)
     :target (:target opt) :margin (double (:margin res))
     :uncertainty (double (:uncertainty res))
     :failure-risk (double (:failure-risk terms 0.0))
     :expected-damage (double (:expected-damage terms 0.0))
     :risk-penalty (double (:risk-penalty terms 0.0))
     :efe res}))

(defn select-option
  "Select next relational option for the current basin via option-aware
  duration-aware shared EFE rollout over state-dependent local options."
  [level ctx cfg]
  (let [basin (get-in level [:current :basin])
        oids (available-option-ids level basin)
        sidx (get (basin-index-map level) basin)
        _ (check-selection! basin oids sidx)
        res (option-planning/option-rollout level ctx cfg oids)]
    (selection-map level oids res)))

(defn confidence-factor [margin visits cfg]
  (let [m (max 0.0 (double margin))
        scale (double (get-in cfg [:top-down :margin-scale] 1.0))
        v (max 0 (long visits))]
    (max 0.0 (min 1.0 (* (/ m (+ m scale))
                         (/ (double v) (double (inc v))))))))

(defn attenuation
  "Apply top-down attenuation from a context map with :drive-features,
  :uncertainty, :precision-raw and optional :option-kind."
  [cfg {:keys [drive-features uncertainty precision-raw option-kind]}]
  (let [td (:top-down cfg)
        df (or drive-features {:needs {} :total-drive 0.0})]
    (goals/attenuate-top-down-precision
     (cond-> (merge td {:precision-raw (double precision-raw)
                        :drive-features df
                        :surprise (double (or uncertainty 0.0))})
       option-kind (assoc :option-kind option-kind)))))

(defn- option-portal [model u target kind]
  (if (and (= kind :reach) (some? u) (some? target))
    (sm/portal-probs model u target)
    {}))

(defn- option-context [level]
  (let [cur (:current level)
        oid (:option cur)
        model (:semimarkov level)
        opt (get-in model [:options oid])
        u (:basin cur)
        target (or (:target opt) u)
        kind (:kind opt :stay)]
    {:u u :oid oid :opt opt :target target :kind kind
     :portal (option-portal model u target kind)}))

(defn- add-portal-potential [V portal weight]
  (reduce-kv
   (fn [m exit p]
     (let [v (* (double weight) (double p))]
       (if (> v 0.0) (update m exit (fnil + 0.0) v) m)))
   V portal))

(defn- diffusion-opts [cfg]
  (let [td (:top-down cfg)]
    {:steps (long (get td :portal-diffusion-steps 0))
     :decay (double (get td :portal-diffusion-decay 0.85))}))

(defn- top-down-V [level {:keys [target kind portal]} cfg rows]
  (let [td (:top-down cfg)
        tw (double (:target-weight td 1.0))
        target-set (get-in level [:basin-map :basin->micros target] [])
        V0 (into {} (for [m target-set :when (> tw 0.0)] [m tw]))
        V (if (= kind :reach)
            (add-portal-potential V0 portal (double (:portal-weight td 0.5)))
            V0)
        d (diffusion-opts cfg)]
    (if (and rows (pos? (long (:steps d))))
      (graph/diffuse-potential rows V d)
      V)))

(defn project-top-down
  "Project current level option into sparse top-down state prior over lower
  level microstates: target basin weight plus portal exit weight, with
  confidence-scaled raw and attenuated effective precision."
  [level cfg ctx]
  (let [{:keys [oid target kind portal] :as oc} (option-context level)
        V (top-down-V level oc cfg (:portal-rows ctx))
        td-cfg (:top-down cfg)
        conf (double (get-in level [:confidence :efe-confidence] 0.0))
        raw (* (double (:base-precision td-cfg 1.0)) conf)
        att (attenuation cfg {:drive-features (:drive-features ctx)
                              :uncertainty (:uncertainty ctx)
                              :precision-raw raw
                              :option-kind kind})]
    {:source-level (long (:level level))
     :target-level (dec (long (:level level)))
     :option oid :target-basin target :kind kind
     :V V :portal portal :precision-raw raw
     :precision-effective (double (:precision att))
     :attenuation (assoc (:components att) :gate (double (:gate att)))
     :updated-tick (long (or (:tick ctx) 0))}))

(defn refresh-top-down
  "Refresh effective precision/attenuation from persisted raw precision and
  local drive features/surprise, preserving the persisted option kind so
  reach escape floors are not re-crushed."
  [top-down cfg drive-features uncertainty]
  (if (and top-down (seq (:V top-down)))
    (let [raw (double (:precision-raw top-down 0.0))
          att (attenuation cfg {:drive-features drive-features
                                :uncertainty uncertainty
                                :precision-raw raw
                                :option-kind (:kind top-down)})]
      (assoc top-down
             :precision-effective (double (:precision att))
             :attenuation (assoc (:components att)
                                 :gate (double (:gate att)))))
    top-down))

(defn- indexed-potential [V state-index-fn]
  (into {}
        (keep (fn [[micro pot]]
                (when-let [i (state-index-fn micro)]
                  [(long i) (double pot)])))
        V))

(defn- effective-precision [top-down cfg drive-features uncertainty]
  (let [raw (double (:precision-raw top-down 0.0))
        att (attenuation cfg {:drive-features drive-features
                              :uncertainty uncertainty
                              :precision-raw raw
                              :option-kind (:kind top-down)})]
    (double (:precision att))))

(defn project-for-level
  "Map a persisted top-down potential over child state IDs to dense action
  model state indices and effective precision."
  [top-down {:keys [cfg drive-features uncertainty state-index-fn]}]
  (let [idx-V (indexed-potential (:V top-down) state-index-fn)]
    (when (seq idx-V)
      {:state-prior idx-V
       :state-prior-precision
       (effective-precision top-down cfg drive-features uncertainty)})))

(defn- registry-index-fn [grounding]
  (cond
    (nil? grounding) (fn [_] nil)
    (contains? grounding :registry)
    (fn [micro] (grounding/state-index (:registry grounding) micro))
    :else (fn [micro] (grounding/state-index grounding micro))))

(defn top-down-efe-opts
  "Map persisted top-down potential to lower action-model state indices and
  effective precision for shared EFE opts."
  [coord {:keys [config grounding drive-features uncertainty]}]
  (let [td (:top-down coord)]
    (when (and td (seq (:V td)))
      (project-for-level td {:cfg config
                             :drive-features drive-features
                             :uncertainty uncertainty
                             :state-index-fn (registry-index-fn grounding)}))))
