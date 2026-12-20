(ns holon.agent.hierarchy-planner
  "Relational option EFE scoring and precision-weighted top-down state-prior
  projection helpers for hierarchy DecisionLevels."
  (:require [holon.agent.efe :as efe]
            [holon.agent.goals :as goals]
            [holon.agent.grounding :as grounding]
            [holon.agent.semimarkov :as sm]
            [holon.canonical :as canon]))

(set! *unchecked-math* true)

(defn invalid! [msg data]
  (throw (ex-info msg (merge {:error :invalid-hierarchy} data))))

(defn basin-ids [level]
  (canon/sort-canonical (keys (:basin->micros (:basin-map level)))))

(defn basin-index-map [level]
  (into {} (map-indexed (fn [i b] [b (long i)]) (basin-ids level))))

(defn available-option-ids [level basin]
  (if (some? basin)
    (sm/available-options (:semimarkov level) basin)
    []))

(defn option-records [model]
  (let [opts (:options model {})]
    (vec (sort-by (comp canon/canonical-key :id) (vals opts)))))

(defn outcomes-count [level]
  (max 1 (long (or (get-in level [:outcome-schema :size])
                   (:outcomes (:semimarkov level)) 1))))

(defn preference-vector [ctx outcomes]
  (let [p (:preferences ctx)]
    (cond
      (nil? p) (vec (repeat (long outcomes) 0.0))
      (and (sequential? p) (= (long outcomes) (count p))
           (every? canon/finite-number? p)) (mapv double p)
      :else (invalid! "hierarchy preferences must be finite vector"
                      {:preferences p :outcomes outcomes}))))

(defn- zero-row [n]
  (vec (repeat (long n) 0.0)))

(defn- self-row [s S]
  (assoc (zero-row S) (long s) 1.0))

(defn- source-counts [model {:keys [src oid bids]}]
  [(mapv #(double (get-in model [:transition-counts [src oid %]] 0.0))
         bids)
   (mapv #(double (get-in model [:outcome-counts [src oid %]] 0.0))
         (range (long (:outcomes model))))])

(defn- dense-option-counts [model spec]
  (let [{:keys [src bids]} spec
        O (long (:outcomes model))
        S (count bids)
        [trow orow] (source-counts model spec)
        t-rows (vec (mapcat (fn [s]
                              (if (= (nth bids s) src)
                                trow (self-row s S)))
                            (range S)))
        o-rows (vec (mapcat (fn [s]
                              (if (= (nth bids s) src)
                                orow (zero-row O)))
                            (range S)))]
    [t-rows o-rows]))

(defn option-action-model
  "Dense shared-belief action-model view over current basin options from
  sparse semi-Markov transition/outcome counts."
  [level basin oids]
  (let [m (:semimarkov level)
        bids (basin-ids level)
        counts (mapv #(dense-option-counts m {:src basin :oid % :bids bids})
                     oids)]
    {:schema-version 1 :type :action-model
     :actions (count oids) :states (count bids)
     :outcomes (long (:outcomes m))
     :prior (double (:prior m 1.0)) :forget (double (:forget m 0.99))
     :transition-counts (vec (mapcat first counts))
     :outcome-counts (vec (mapcat second counts))
     :observations (long (:observations m 0))}))

(defn- option-durations [level basin oids]
  (into {}
        (map-indexed (fn [i oid]
                       [(long i) (sm/duration-node (:semimarkov level)
                                                   basin oid)])
                     oids)))

(defn- option-unseen? [model basin oid]
  (let [row (get-in model [:transition-counts [basin oid]] {})]
    (zero? (reduce + 0.0 (map double (vals row))))))

(defn- option-exploration-bonuses [level basin oids cfg]
  (let [w (double (or (:option-exploration-weight cfg) 1.0))
        model (:semimarkov level)]
    (into {}
          (map-indexed
           (fn [i oid]
             [(long i)
              (if (and (= :reach (get-in model [:options oid :kind]))
                       (option-unseen? model basin oid))
                w 0.0)])
           oids))))

(defn- option-efe-opts [level ctx {:keys [cfg basin oids sidx]}]
  (let [base {:state (long sidx)
              :preferences (preference-vector ctx (outcomes-count level))
              :horizon (long (:level-horizon cfg 2))
              :gamma (double (:level-gamma cfg 0.95))
              :beam-width (long (:level-beam-width cfg 4))
              :action-durations (option-durations level basin oids)
              :duration-discount-mode (:duration-discount-mode cfg)
              :duration-cost-mode (:duration-cost-mode cfg)
              :intrinsic-bonus
              (option-exploration-bonuses level basin oids cfg)}]
    (cond-> base
      (seq (:costs ctx))
      (assoc :costs (:costs ctx))
      (seq (:state-prior ctx))
      (assoc :state-prior (:state-prior ctx)
             :state-prior-precision
             (double (or (:state-prior-precision ctx) 0.0))))))

(defn- check-selection! [basin oids sidx]
  (when (empty? oids)
    (invalid! "no relational options for current basin" {:basin basin}))
  (when (nil? sidx)
    (invalid! "current basin missing from level basin map" {:basin basin})))

(defn- selection-map [level oids res]
  (let [chosen (long (:chosen res))
        oid (nth oids chosen)
        opt (get-in level [:semimarkov :options oid])]
    {:option oid :option-index chosen :kind (:kind opt)
     :target (:target opt) :margin (double (:margin res))
     :uncertainty (double (:uncertainty res)) :efe res}))

(defn select-option
  "Select next relational option for the current basin via duration-aware
  shared EFE rollout; returns option metadata and EFE result."
  [level ctx cfg]
  (let [basin (get-in level [:current :basin])
        oids (available-option-ids level basin)
        sidx (get (basin-index-map level) basin)
        _ (check-selection! basin oids sidx)
        am (option-action-model level basin oids)
        eopts (option-efe-opts level ctx {:cfg cfg :basin basin
                                          :oids oids :sidx sidx})
        res (efe/rollout am eopts)]
    (selection-map level oids res)))

(defn confidence-factor [margin visits cfg]
  (let [m (max 0.0 (double margin))
        scale (double (get-in cfg [:top-down :margin-scale] 1.0))
        v (max 0 (long visits))]
    (max 0.0 (min 1.0 (* (/ m (+ m scale))
                         (/ (double v) (double (inc v))))))))

(defn attenuation [cfg drive-features uncertainty precision-raw]
  (let [td (:top-down cfg)
        df (or drive-features {:needs {} :total-drive 0.0})]
    (goals/attenuate-top-down-precision
     (merge td {:precision-raw (double precision-raw)
                :drive-features df
                :surprise (double (or uncertainty 0.0))}))))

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

(defn- top-down-V [level {:keys [target kind portal]} cfg]
  (let [td (:top-down cfg)
        tw (double (:target-weight td 1.0))
        target-set (get-in level [:basin-map :basin->micros target] [])
        V0 (into {} (for [m target-set :when (> tw 0.0)] [m tw]))]
    (if (= kind :reach)
      (add-portal-potential V0 portal (double (:portal-weight td 0.5)))
      V0)))

(defn project-top-down
  "Project current level option into sparse top-down state prior over lower
  level microstates: target basin weight plus portal exit weight, with
  confidence-scaled raw and attenuated effective precision."
  [level cfg ctx]
  (let [{:keys [oid target kind portal] :as oc} (option-context level)
        V (top-down-V level oc cfg)
        td-cfg (:top-down cfg)
        conf (double (get-in level [:confidence :efe-confidence] 0.0))
        raw (* (double (:base-precision td-cfg 1.0)) conf)
        att (attenuation cfg (:drive-features ctx) (:uncertainty ctx) raw)]
    {:source-level (long (:level level))
     :target-level (dec (long (:level level)))
     :option oid :target-basin target :kind kind
     :V V :portal portal :precision-raw raw
     :precision-effective (double (:precision att))
     :attenuation (assoc (:components att) :gate (double (:gate att)))
     :updated-tick (long (or (:tick ctx) 0))}))

(defn refresh-top-down
  "Refresh effective precision/attenuation from persisted raw precision and
  local drive features/surprise."
  [top-down cfg drive-features uncertainty]
  (if (and top-down (seq (:V top-down)))
    (let [raw (double (:precision-raw top-down 0.0))
          att (attenuation cfg drive-features uncertainty raw)]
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
        att (attenuation cfg drive-features uncertainty raw)]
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
