(ns holon.sensorimotor.runtime
  "Generic closed-loop sensorimotor runtime over the schema-v1 state.

  Orchestrates one explicit stage order and one owner per state transition:
  perceive/fuse (sensory pipeline + versioned observation) -> spatial pooler ->
  action-conditioned temporal memory with efference copy -> scope/lattice ->
  region/codespace and action-conditioned belief update -> EFE/habitual/arbiter
  decision -> one shared action-space action -> env step -> normalized learn/
  credit/attention -> efference copy + derived telemetry. Stage mechanics live
  in reusable collaborators; domain adapters only supply sensory mapping,
  environment callbacks, actions/rewards/needs and configuration. All stages
  are pure state transforms over the runtime map so snapshot/restore/reset are
  deterministic and whole-loop; telemetry is derived from the state snapshot."
  (:require [holon.agent.agenda :as agenda]
            [holon.agent.arbiter :as arbiter]
            [holon.agent.attention :as attention]
            [holon.agent.credit :as credit]
            [holon.agent.curiosity :as curiosity]
            [holon.agent.decision :as decision]
            [holon.agent.goals :as goals]
            [holon.agent.grounding :as grounding]
            [holon.agent.habitual :as habitual]
            [holon.agent.hierarchy-runtime :as hierarchy-runtime]
            [holon.agent.skill :as skill]
            [holon.arrays :as arrays]
            [holon.columns.spatial-pooler :as sp]
            [holon.columns.temporal-memory :as tm]
            [holon.region.decision :as region-decision]
            [holon.region.state :as rst]
            [holon.scope.runtime :as srt]
            [holon.sensorimotor :as sm]
            [holon.sensory :as sensory]))

(set! *unchecked-math* true)

(def runtime-schema-version 1)

(defn- fail! [msg data]
  (throw (ex-info msg (merge {:error :invalid-runtime} data))))

(defn- validate-state? [runtime]
  (let [cfg (or (::config runtime) {})]
    (boolean (or (:validate? cfg) (:validate-state? cfg)))))

(defn- maybe-validate-state! [runtime]
  (when (validate-state? runtime)
    (sm/validate-state (dissoc runtime ::config ::collaborators))))

(defn- env-initial [env-spec]
  (when-not (map? env-spec)
    (fail! "runtime :env must be a map with :initial :observe :step" {:env env-spec}))
  (when-not (fn? (:observe env-spec))
    (fail! "runtime :env needs :observe fn" {:env env-spec}))
  (when-not (fn? (:step env-spec))
    (fail! "runtime :env needs :step fn" {:env env-spec}))
  (when-not (contains? env-spec :initial)
    (fail! "runtime :env needs :initial state" {:env env-spec}))
  (:initial env-spec))

(defn- make-pipeline-from [opts]
  (cond
    (some? (:pipeline opts))
    (arrays/clone-value (:pipeline opts))
    (sequential? (:adapters opts))
    (sensory/make-pipeline (:adapters opts))
    :else
    (fail! "runtime needs :adapters or :pipeline" {:opts (keys opts)})))

(defn- encode-observation
  "Runtime observation encoder. `raw` always comes from sensory/pipeline-observe
  (a canonical fused observation), so the shared encoder skips re-canonicalizing
  it while still validating numeric option maps/action encodings."
  ([raw aspace prev-action needs drives attention]
   (encode-observation raw aspace prev-action needs drives attention nil))
  ([raw aspace prev-action needs drives attention drive-features]
   (sm/encode-observation raw
                          {:action-space aspace
                           :previous-action prev-action
                           :needs (or needs {})
                           :drives (or drives {})
                           :drive-features drive-features
                           :attention (or attention {:focus []})
                           :sensory-validated? true})))

;; --- standard collaborators -------------------------------------------------

(defn- default-htm-bits [htm width]
  (let [w (long width)]
    (if (and (map? htm) (pos? w))
      (vec (sort (distinct (map #(mod (long %) w) (seq (:winner-cells htm))))))
      [])))

(defn- default-region-bits [regions width]
  (let [live (or (:regions regions) regions {})
        archived (set (keys (:archived-regions regions {})))]
    (vec (for [[i rid] (map-indexed vector (sort-by pr-str (keys live)))
               :let [h (get-in live [rid :decision-head])]
               :when (and (< (long i) (long width))
                          (not (contains? archived rid))
                          (pos? (long (:visits h 0))))]
           (long i)))))

(defn- default-drive-bits [drives width]
  (vec (for [[i [k v]] (map-indexed vector (sort-by (comp pr-str key) drives))
             :when (and (< (long i) (long width))
                        (> (double v) 0.5))]
         (long i))))

(def ^:private region-modality (keyword "region"))
(def ^:private region-id-key (keyword "region-id"))

(defn- drive-lane-bits-for [lane width [k v]]
  (when (or (= lane (name k))
            (and (= lane "signed-velocity") (= k :velocity)))
    (goals/drive-lane-bits (goals/drive-lane-value lane v) width)))

(defn- drive-need-bits [nm width [id lanes]]
  (let [prefix (str "drive-" (name id) "-")]
    (when (and (>= (count nm) (count prefix))
               (= prefix (subs nm 0 (count prefix))))
      (let [lane (subs nm (count prefix))]
        (some (partial drive-lane-bits-for lane width) lanes)))))

(defn- drive-feature-block-bits [df bid width]
  (let [nm (name bid)]
    (some (partial drive-need-bits nm width) (get (or df {}) :needs {}))))

(defn standard-joint-sdr
  "Default joint SDR over the shared descriptor blocks. Supports :htm (TM
  active/winner cells), region modality (regions with decision visits), :drive
  (drives above 0.5) by block id or modality, plus optional
  :joint-block-fns config overrides keyed by block id."
  [descriptor config ctx]
  (let [block-fns (:joint-block-fns config)
        blocks (into {}
                     (for [[bid b] (:blocks descriptor)
                           :let [mod (:modality b) width (long (:width b))
                                 df-bits (drive-feature-block-bits (:drive-features ctx) bid width)]
                           :let [bits (cond
                                        (contains? block-fns bid) ((get block-fns bid) ctx)
                                        (some? df-bits) df-bits
                                        (= :htm mod) (default-htm-bits (:htm ctx) width)
                                        (or (= region-modality mod) (= :regions mod))
                                        (default-region-bits (:regions ctx) width)
                                        (= :drive mod) (default-drive-bits (:drives ctx) width)
                                        (= :sensory mod) (vec (take width (:features ctx)))
                                        (= :goal mod) (hierarchy-runtime/goal-block-bits
                                                       (:hierarchy ctx) bid width)
                                        :else [])]]
                       [bid bits]))]
    (habitual/joint-sdr descriptor blocks)))

(defn- region-entity-id [config ctx]
  (or (when-let [f (:regions-entity-fn config)] (f ctx))
      (:entity-id (:env-observation ctx))
      (when-let [fid (:scope-fine-id ctx)]
        (keyword "scope" (str "entity-" fid)))
      :scope))

(defn- default-region-event [config ctx]
  (let [event (or (:regions-event-fn config)
                  (fn [ctx]
                    (let [eo (:env-observation ctx)
                          eid (region-entity-id config ctx)]
                      {:channels (or (:channels eo) {})
                       :observations (or (:observations eo)
                                         [{:entity-id eid
                                           :features (vec (:features ctx))
                                           :value 1.0}])})))
        base (event ctx)
        _ (when-not (map? base)
            (fail! "region-event-fn must return a map" {:event base}))
        tr (:last-transition ctx)
        valid-transition? (and (map? tr)
                               (every? #(contains? tr %)
                                       [:action :state :next-state :outcome]))]
    (cond-> base
      valid-transition?
      (assoc :action-transition
             (select-keys tr [:action :state :next-state :outcome region-id-key]))
      (and (map? tr) (contains? tr :action))
      (assoc :actions {:option (:action tr) :reward (:reward tr 0.0)}))))

(defn- standard-regions [regions ctx]
  (let [ev (default-region-event (:config ctx) ctx)]
    (if (empty? ev)
      regions
      (rst/commit regions ev))))

(defn- curiosity-bonuses-for [{:keys [curiosity-state key drive uncertainty
                                      candidates]}]
  (when curiosity-state
    (into {}
          (for [a candidates]
            [a (curiosity/intrinsic-bonus curiosity-state [key a]
                                          {:drive drive :uncertainty uncertainty})]))))

(defn- resolved-need-concern? [active-id drive-features]
  (when (and active-id drive-features
             (not= active-id :curiosity)
             (contains? (:needs drive-features) active-id))
    (let [m (get-in drive-features [:needs active-id])]
      (and (<= (double (:drive m 0.0)) 0.0)
           (<= (double (:floor-proximity m 0.0)) 0.0)))))

(defn- need-concerns [drive-features]
  (when drive-features
    (into {}
          (for [[id m] (:needs drive-features)
                :when (or (pos? (double (:drive m 0.0)))
                          (> (double (:floor-proximity m 0.0)) 0.0))]
            [id {:id id :kind :need
                 :drive (double (:drive m 0.0))
                 :magnitude (+ (double (:deficit m 0.0))
                               (double (:floor-proximity m 0.0)))
                 :surprise (double (:urgency m 0.0))}]))))

(defn- curiosity-stale? [agenda-state curiosity-bonus]
  (and (not (pos? (double curiosity-bonus)))
       (or (= :curiosity (:active agenda-state))
           (contains? #{:pending :active}
                      (get-in agenda-state [:entries :curiosity :status])))))

(defn- resolve-stale-agenda [agenda-state drive-features curiosity-bonus]
  (let [active-id (:active agenda-state)
        a0 (if (resolved-need-concern? active-id drive-features)
             (agenda/resolve-concern agenda-state active-id {:healthy true})
             agenda-state)]
    (if (curiosity-stale? a0 curiosity-bonus)
      (agenda/resolve-concern a0 :curiosity {:gated true})
      a0)))

(defn- next-agenda [{:keys [agenda-state drive-features curiosity-state
                            curiosity-bonus ecfg runtime]}]
  (when agenda-state
    (let [a0 (resolve-stale-agenda agenda-state drive-features curiosity-bonus)
          concerns (need-concerns drive-features)
          concerns (cond-> concerns
                     (and curiosity-state (pos? (double curiosity-bonus)))
                     (assoc :curiosity {:id :curiosity :kind :curiosity
                                        :curiosity (double curiosity-bonus)}))
          cf (:agenda-candidates-fn ecfg)
          concerns (if cf
                     (merge concerns (cf {:drive-features drive-features
                                          :agenda a0 :runtime runtime}))
                     concerns)]
      (agenda/update-agenda a0 concerns))))

(defn- skill-cues-for [{:keys [skill-cfg features env-obs runtime step-no]}]
  (when skill-cfg
    (if-let [f (:skill-cues-fn skill-cfg)]
      (f {:features features :env-observation env-obs
          :runtime runtime :step step-no})
      (let [w (long (:width skill-cfg 8))]
        (vec (distinct (for [b features] (mod (long b) w))))))))

(defn- skill-outcome-weight [{:keys [skill-cfg drives curiosity-bonus oid]}]
  (let [wmap (:outcome-weights skill-cfg)]
    (cond
      (contains? wmap oid) (double (get wmap oid 0.0))
      (contains? drives oid) (double (get drives oid 0.0))
      (= oid :curiosity) (double curiosity-bonus)
      (= oid :reward) (double (or (:default-reward-weight skill-cfg) 1.0))
      :else (double (or (:default-outcome-weight skill-cfg) 0.0)))))

(defn- finite-nonneg? [x]
  (and (number? x)
       (let [d (double x)]
         (and (== d d) (< (Math/abs d) Double/POSITIVE_INFINITY) (>= d 0.0)))))

(defn- skill-weighted-scores [entries weights cues]
  (let [A (long (or (:actions (second (first entries))) 2))
        weights (mapv double weights)]
    (when-not (and (every? #(= A (long (:actions (second %)))) entries)
                   (every? finite-nonneg? weights))
      (throw (ex-info "Expected compatible skills and nonnegative priorities" {})))
    (let [wsum (reduce + 0.0 weights)]
      (if-not (pos? wsum)
        (vec (repeat A 0.0))
        (reduce (fn [acc [[_ table] w]]
                  (if-let [{:keys [scores spread]} (skill/predict table cues)]
                    (let [k (/ (* (double w) (double (or spread 0.0))) wsum)]
                      (mapv #(+ (double %1) (* k (double %2))) acc scores))
                    acc))
                (vec (repeat A 0.0))
                (map vector entries weights))))))

(defn- skill-table-weights [{:keys [skill-cfg drives agenda curiosity-bonus oids]}]
  (let [drives (or drives {})]
    (mapv (fn [oid]
            (double (+ (skill-outcome-weight
                        {:skill-cfg skill-cfg :drives drives
                         :curiosity-bonus curiosity-bonus :oid oid})
                       (* 0.5 (double (get-in agenda [:entries oid :score] 0.0))))))
          oids)))

(defn- skill-proposal-for [{:keys [skill-cfg skill-tables skill-cues drives
                                   agenda curiosity-bonus]}]
  (when (and skill-cfg (seq skill-tables))
    (let [entries (vec skill-tables)
          oids (mapv first entries)
          tables (mapv second entries)
          weights (skill-table-weights
                   {:skill-cfg skill-cfg :drives drives :agenda agenda
                    :curiosity-bonus curiosity-bonus :oids oids})
          eps (skill/check-epsilon (:epsilon skill-cfg 0.0))
          raw (skill-weighted-scores (mapv vector oids tables) weights skill-cues)
          scores (mapv #(* (- 1.0 eps) (double %)) raw)]
      {:scores (into {} (map-indexed (fn [a s] [a (double s)]) scores))
       :probs (decision/score-probabilities scores)
       :cues (vec skill-cues)
       :weights (into {} (map vector oids weights))})))

(defn- obs-state-id [ctx]
  (let [eo (:env-observation ctx)]
    (or (:state-id eo) (:decision-state eo))))

(defn- grounding-state-ids
  [{:keys [env-result grounding state-fn next-fn ctx]}]
  (let [sid (or (get-in env-result [:transition :state-id])
                (when state-fn (state-fn ctx))
                (obs-state-id ctx)
                (when-not state-fn (:scope-fine-id ctx))
                (:current-id grounding))
        nsid (or (get-in env-result [:transition :next-state-id])
                 (when next-fn (next-fn ctx))
                 sid)]
    [sid nsid]))

(defn- grounding-record [{:keys [si nsii sid nsid outcome deltas]}]
  {:state si :next-state nsii :state-id sid
   :next-state-id nsid :outcome outcome :need-deltas deltas})

(defn- ensure-ground-registry [grounding sid nsid]
  (let [reg (:registry grounding)
        [reg1 si] (if (some? sid) (grounding/ensure-state reg sid) [reg nil])
        [reg2 nsii] (if (some? nsid) (grounding/ensure-state reg1 nsid) [reg1 nil])]
    [reg2 si nsii]))

(defn- grounding-update-state [opts]
  (let [{:keys [grounding config deltas events ctx terminal?]} opts
        outcome (grounding/encode-outcome (:outcome-schema grounding)
                                          deltas events)
        ctx-for-state (assoc ctx :env-result (:env-result opts)
                             :action (:action-id opts)
                             :observation (:observation opts)
                             :needs (:needs opts))
        [sid nsid] (grounding-state-ids
                    {:env-result (:env-result opts) :grounding grounding
                     :state-fn (:state-fn config)
                     :next-fn (:next-state-fn config)
                     :ctx ctx-for-state})
        [reg2 si nsii] (ensure-ground-registry grounding sid nsid)]
    {:registry reg2
     :current-id (when-not terminal? nsid)
     :last-grounded (grounding-record
                     {:si si :nsii nsii :sid sid :nsid nsid
                      :outcome outcome :deltas deltas})}))

(defn- update-grounding [opts]
  (when (and (:grounding opts) (:config opts))
    (merge (:grounding opts) (grounding-update-state opts))))

(defn- pre-step-grounding-id [grounding-cfg ctx]
  (let [state-fn (:state-fn grounding-cfg)
        eo (:env-observation ctx)]
    (or (when state-fn (state-fn ctx))
        (:state-id eo)
        (:decision-state eo)
        (:scope-fine-id ctx)
        (get-in ctx [:grounding :current-id]))))

(defn- deferred-grounding-step? [config env-result]
  (and (some? config)
       (not (boolean (:terminal? env-result)))
       (nil? (get-in env-result [:transition :next-state-id]))
       (nil? (:next-state-fn config))))

(defn- closed-transition-map [pending si nsii]
  (cond-> {:action (:action pending)
           :outcome (:outcome pending)
           :state si :next-state nsii
           :reward (:reward pending)
           :state-id (:state-id pending)
           :next-state-id (:next-state-id pending)}
    (some? (region-id-key pending))
    (assoc region-id-key (region-id-key pending))))

(defn- close-grounding-pending [ctx pending]
  (let [grounding (:grounding ctx)
        grounding-cfg (get-in ctx [:config :grounding])
        state-id (:state-id pending)
        next-id (or (pre-step-grounding-id grounding-cfg ctx) state-id)
        [reg1 si] (grounding/ensure-state (:registry grounding) state-id)
        [reg2 nsii] (grounding/ensure-state reg1 next-id)
        closed (assoc pending :next-state-id next-id
                      :next-state-index (long nsii))
        g (assoc grounding
                 :registry reg2 :current-id next-id
                 :last-grounded {:state si :next-state nsii
                                 :state-id state-id
                                 :next-state-id next-id
                                 :outcome (:outcome pending)
                                 :need-deltas (:deltas pending)})]
    {:grounding g
     :transition (closed-transition-map closed si nsii)
     :pending closed}))

(defn- pending-env-result [pending]
  {:reward (:reward pending)
   :need-deltas (:deltas pending)
   :events (:events pending)
   :damage (:damage pending)
   :terminal? (:terminal? pending)
   :prev-state-id (:state-id pending)
   :next-state-id (:next-state-id pending)
   :transition {:action (:action pending)
                :outcome (:outcome pending)
                :reward (:reward pending)
                :state-id (:state-id pending)
                :next-state-id (:next-state-id pending)}})

(defn- pending-hierarchy-ctx [ctx pending]
  (-> ctx
      (assoc :env-result (pending-env-result pending)
             :reward (:reward pending)
             :action (:action pending)
             :need-deltas (:deltas pending)
             :terminal? (:terminal? pending)
             :drive-features (:drive-features pending)
             :need-values (:need-values pending)
             :next-need-values (:next-need-values pending)
             :prev-state-id (:state-id pending)
             :next-state-id (:next-state-id pending))
      (assoc-in [:env-observation :uncertainty] (:uncertainty pending))))

(defn- observe-curiosity-visit [curiosity-state key action-id]
  (when curiosity-state
    (curiosity/observe-count curiosity-state [key action-id])))

(defn- observe-curiosity-error [curiosity-state key action-id prediction-error]
  (if (and curiosity-state (some? key) (some? action-id)
           (number? prediction-error))
    (curiosity/observe-prediction-error curiosity-state [key action-id]
                                       (double prediction-error))
    curiosity-state))

(defn- skill-signal [{:keys [skill-cfg env-result drive-features needs-spec
                              next-values need-values oid]}]
  (if-let [f (:skill-signal-fn skill-cfg)]
    (double (f oid))
    (cond
      (contains? (:outcome-signals env-result) oid)
      (double (get (:outcome-signals env-result) oid))
      (and drive-features
           (some #(= (:id %) oid) needs-spec))
      (let [before (double (get-in drive-features [:drives oid] 0.0))
            nv (double (get next-values oid (get need-values oid 0.0)))
            need (some #(when (= (:id %) oid) %) needs-spec)]
        (if need (- before (goals/drive need nv)) 0.0))
      :else (double (or (:reward env-result) 0.0)))))

(defn- observe-skills [{:keys [skill-tables skill-cfg skill-cues action-id
                               env-result terminal? drive-features needs-spec
                               next-values need-values]}]
  (when (and skill-tables (seq skill-tables))
    (into {}
          (for [[oid table] skill-tables
                :let [sig (skill-signal {:skill-cfg skill-cfg
                                         :env-result env-result
                                         :drive-features drive-features
                                         :needs-spec needs-spec
                                         :next-values next-values
                                         :need-values need-values :oid oid})
                      t1 (skill/observe! table skill-cues action-id sig)]]
            [oid (if terminal? (skill/end-episode! t1) t1)]))))

(defn- grounded-preferences [config ctx]
  (when-let [ground-cfg (:grounding config)]
    (let [needs (:needs config)
          need-values (:need-values ctx)
          schema (:outcome-schema ctx)]
      (when (and needs schema (seq need-values))
        (let [opts (assoc (select-keys ground-cfg
                                      [:event-utilities :event-preferences
                                       :sojourn-cost-weight])
                          :beta (double (or (:beta ground-cfg) 1.0)))
              p (grounding/preferences-from-needs
                 schema (vec needs) need-values opts)]
          (mapv #(Math/log (max 1.0e-12 (double %))) p))))))

(defn- grounded-curiosity-id [config ctx]
  (when-let [f (get-in config [:grounding :state-fn])]
    (f (cond-> ctx
         (nil? (:grounding ctx))
         (assoc :grounding (:grounding (:runtime ctx)))))))

(defn- explicit-curiosity-key [config env-obs]
  (or (:curiosity-key env-obs)
      (when-let [f (:curiosity-key-fn config)] (f env-obs))
      (:curiosity-key config)
      (:default-curiosity-key config)))

(defn- scoped-fallback-key [scope-id obs-key prev]
  (cond
    (nil? scope-id) obs-key
    (and (map? prev) (= scope-id (:scope-id prev)))
    (if (= obs-key (:obs-key prev)) (:key prev) obs-key)
    :else scope-id))

(defn- fallback-curiosity-key [config ctx]
  (let [env-obs (:env-observation ctx)
        runtime (:runtime ctx)
        raw (:sensory-observation ctx)
        curiosity? (some? (:curiosity runtime))
        obs-key (when curiosity? (curiosity/observation-key raw))
        scope-id (:scope-fine-id ctx)]
    (or (when curiosity? (grounded-curiosity-id config ctx))
        (:state-id env-obs)
        (:decision-state env-obs)
        (when (some? scope-id)
          (scoped-fallback-key scope-id obs-key
                               (:curiosity-context runtime)))
        (get-in runtime [:grounding :current-id])
        obs-key)))

(defn- stable-curiosity-key [config ctx]
  (or (explicit-curiosity-key config (:env-observation ctx))
      (fallback-curiosity-key config ctx)
      :default))

(defn- tm-burst-fraction [htm]
  (if (and (map? htm) (some? (:active-cells htm)))
    (let [p (:params htm)
          cpc (max 1 (long (:cells-per-column p 1)))
          ^longs active (:active-cells htm)
          ^longs pred (tm/get-predicted-cells htm)
          acols (into #{} (for [i (range (alength active))]
                           (quot (long (aget active i)) cpc)))
          pcols (into #{} (for [i (range (alength pred))]
                           (quot (long (aget pred i)) cpc)))
          burst (count (remove pcols acols))]
      (if (seq acols) (/ (double burst) (double (count acols))) 0.0))
    0.0))

(defn- focus-direct-block-match? [focus-set bid]
  (let [ns-kw (when-let [n (namespace bid)] (keyword n))]
    (or (contains? focus-set bid)
        (and ns-kw (contains? focus-set ns-kw))
        (and (contains? focus-set :hierarchy/goal)
             (= "goal" (namespace bid))))))

(defn- bit-in-block? [b blk]
  (let [lo (long (:offset blk))]
    (and (>= (long b) lo)
         (< (long b) (+ lo (long (:width blk)))))))

(defn- focused-block-features [space features focus]
  (let [fs (set focus)
        direct (filter #(focus-direct-block-match? fs (:id %))
                       (vals (:blocks space)))]
    ;; Focus gating is opt-in and only explicit block/namespace focus keys
    ;; perform subset gating; agenda need ids never filter unrelated sensory
    ;; modalities/tiles (they still bias drive blocks via
    ;; the shared descriptor/drive-features path).
    (if (empty? direct)
      features
      (let [filtered (filter (fn [bit] (some #(bit-in-block? bit %) direct))
                             features)]
        (if (and (contains? fs :hierarchy/goal) (empty? filtered))
          features
          filtered)))))

(defn- gate-features [space features focus config]
  (let [raw (cond
              (:focus-gate-fn config)
              ((:focus-gate-fn config) {:features (vec features) :focus (vec focus)
                                        :space space :config config})
              (:precision-gain? config) features
              (or (not (:focus-gating? config)) (empty? focus))
              features
              :else (focused-block-features space features focus))
        xs (mapv long raw)
        n (long (or (:n space) 0))]
    (when-not (every? #(and (>= (long %) 0) (< (long %) n)) xs)
      (fail! "focus-gated features out of range" {:space-n n}))
    (sm/sorted-sdr xs)))

(defn- grounding-default-id [ctx state-fn]
  (or (when state-fn (state-fn ctx))
      (when-not state-fn (get (:env-observation ctx) :state-id))
      (when-not state-fn (get (:env-observation ctx) :decision-state))
      (when-not state-fn (:scope-fine-id ctx))))

(defn- resolve-current-ground-state
  "Resolve the current grounded state index before planning from the current
  observation/ctx via grounding :state-fn (with env-observation :state-id and
  prior :current-id fallbacks). Returns {:grounding .. :state-index idx} or
  nil when grounding is disabled."
  [config ctx]
  (when-let [g (:grounding ctx)]
    (let [gcfg (:grounding config)
          state-fn (:state-fn gcfg)
          ext-id (or (grounding-default-id ctx state-fn)
                     (:current-id g))
          [reg idx] (if (some? ext-id)
                      (grounding/ensure-state (:registry g) ext-id)
                      [(:registry g) nil])]
      {:grounding (if (some? ext-id)
                    (assoc g :registry reg :current-id ext-id)
                    g)
       :state-index (when (some? idx) (long idx))})))

(defn- centroid-similarities [level bits]
  (let [n (long (:n level)) cap (long (:cap level)) cnt (long (:count level))
        ^doubles flat (:flat level)
        bs (vec (distinct (filter #(and (integer? %)
                                        (<= 0 (long %) (dec n)))
                                  (vec bits))))
        w (count bs)]
    (if (or (zero? w) (zero? cnt))
      []
      (vec (for [i (range cnt)]
             {:id i
              :similarity (/ (reduce + 0.0
                                     (map (fn [b] (aget flat (+ (* (long b) cap) i))) bs))
                             (double w))})))))

(defn- top-k-similarities [scope bits k]
  (let [fine (:fine scope)
        cs (if fine
             (sort (fn [a b]
                     (let [d (compare (double (:similarity b))
                                      (double (:similarity a)))]
                       (if (zero? d) (compare (:id a) (:id b)) d)))
                   (centroid-similarities fine bits))
             [])]
    (vec (take (max 0 (long k)) cs))))

(defn- candidate-state-index [cand ^long states registry]
  (let [id (:id cand)
        mapped (when (and registry (some? id))
                 (grounding/state-index registry id))
        idx (cond
              (some? mapped) (long mapped)
              (and (integer? id) (<= 0 (long id)) (< (long id) states)) (long id)
              :else nil)]
    (when (and (some? idx) (<= 0 (long idx)) (< (long idx) states))
      (long idx))))

(defn- scope-soft-belief [cands ^long states registry]
  (if (or (<= states 1) (empty? cands))
    nil
    (let [S (long states)
          sums (reduce (fn [v c]
                         (if-let [i (candidate-state-index c S registry)]
                           (let [w (max 0.0 (double (or (:similarity c) 0.0)))]
                             (update v i + w))
                           v))
                       (vec (repeat S 0.0))
                       (take S cands))
          total (reduce + 0.0 sums)]
      (when (pos? total)
        (mapv #(/ (double %) total) sums)))))

(defn- decision-state-belief [config ctx model registry]
  (cond
    (:state-belief-fn config) ((:state-belief-fn config) ctx)
    (= :scope-soft (:state-belief-mode config))
    (scope-soft-belief (:scope-candidates ctx) (long (or (:states model) 2))
                       registry)
    :else nil))

(defn- decision-efe-opts
  [{:keys [state belief prefs action-space bonus]}]
  (cond-> {:preferences prefs :action-space action-space
           :intrinsic-bonus bonus}
    (some? belief) (assoc :state-belief belief)
    (nil? belief) (assoc :state state)))

(defn- arbiter-bootstrap? [config]
  (if (contains? config :arbiter-bootstrap?)
    (boolean (:arbiter-bootstrap? config))
    (if (contains? config :arbiter-td-bootstrap?)
      (boolean (:arbiter-td-bootstrap? config))
      true)))

(defn- arbiter-gamma [config]
  (double (or (:arbiter-gamma config)
              (get-in config [:arbiter :gamma])
              0.95)))

(defn- arbiter-features-for [config ctx phi action]
  (if-let [f (:arbiter-features-fn config)]
    (vec (f {:ctx ctx :action (long action)
             :phi (vec phi) :features (vec phi)}))
    (vec phi)))

(defn- arbiter-feature-map [config ctx arb phi]
  (if (seq (:active arb))
    (into {} (for [a (arbiter/active-candidates arb)]
               [a (arbiter-features-for config ctx phi a)]))
    {}))

(defn- arbiter-observe
  ([arb action features target]
   (arbiter/observe arb action features target))
  ([arb action features target eta-scale]
   (if (and eta-scale (not (== 1.0 (double eta-scale))))
     (arbiter/observe arb action features target {:eta-scale eta-scale})
     (arbiter/observe arb action features target))))

(defn- arbiter-update-pending
  [{:keys [arb config ctx phi pending eta-scale]}]
  (if (and arb (arbiter-bootstrap? config) (:arbiter-features pending))
    (let [next-fm (arbiter-feature-map config ctx arb phi)
          target (arbiter/td-target arb (:reward pending)
                                    (arbiter-gamma config)
                                    {:next-features-by-id next-fm})]
      (arbiter-observe arb (:action pending)
                       (:arbiter-features pending) target eta-scale))
    arb))

(defn- arbiter-update-current
  [{:keys [arb config ctx phi action credited done? supplied? next-phi eta-scale]}]
  (if-not arb
    nil
    (let [fs (arbiter-features-for config ctx phi action)]
      (cond
        done? (arbiter-observe arb action fs credited eta-scale)
        supplied?
        (let [next-fm (arbiter-feature-map config ctx arb next-phi)
              target (arbiter/td-target arb credited (arbiter-gamma config)
                                        {:next-features-by-id next-fm})]
          (arbiter-observe arb action fs target eta-scale))
        (arbiter-bootstrap? config) arb
        :else (arbiter-observe arb action fs credited eta-scale)))))

(defn- sample-combine-mode? [combine-cfg]
  (or (= :sample (:selection-mode combine-cfg))
      (= :sample (:action-selection-mode combine-cfg))
      (true? (:sample-action? combine-cfg))))

(defn- decision-combine-config [config ctx]
  (let [combine-cfg (:combine config)]
    (if (sample-combine-mode? combine-cfg)
      (assoc combine-cfg :rng-state
             (long (or (get-in ctx [:decision :action-rng-state])
                       (:rng-state combine-cfg)
                       (:seed combine-cfg) 42)))
      combine-cfg)))

(defn- best-motor-action [scores A]
  (reduce (fn [best a]
            (if (> (double (get scores a 0.0))
                   (double (get scores best 0.0)))
              (long a) (long best)))
          0 (range 1 (long A))))

(defn- tm-motor-action-sdrs [action-space A]
  (into {}
        (for [a (range (long A))]
          [(long a)
           (vec (sm/encode-action-sdr
                 action-space
                 (sm/decode-joint-action action-space (long a))))])))

(defn- tm-motor-proposal [config ctx action-space A]
  (when (and (:tm-motor-proposal? config) (map? (:htm ctx)))
    (let [tm-state (:htm ctx)
          apical (hierarchy-runtime/efference-apical-input tm-state ctx)
          scores (tm/score-action-sdrs
                  tm-state (tm-motor-action-sdrs action-space A)
                  {:apical-input apical})
          vals (mapv #(double (get scores (long %) 0.0)) (range (long A)))]
      {:action (best-motor-action scores A)
       :scores scores
       :probs (decision/score-probabilities vals)})))

(defn- tm-combine-config [config combine]
  (let [w (double (or (:tm-motor-weight config) 0.1))
        combine (or combine {})]
    (if (= :log-linear (:combination-mode combine))
      (assoc combine :log-extra-weights
             (assoc (or (:log-extra-weights combine) {}) :tm-motor w))
      (let [hi (assoc (or (:weights-high combine)
                          {:efe 0.7 :habitual 0.2 :arbiter 0.1})
                      :tm-motor w)
            lo (assoc (or (:weights-low combine)
                          {:efe 0.2 :habitual 0.5 :arbiter 0.3})
                      :tm-motor w)]
        (assoc combine :weights-high hi :weights-low lo)))))

(defn- decision-call-opts
  [{:keys [ctx config model opts phi arb-features extra-proposals]}]
  (let [combine0 (decision-combine-config config ctx)
        combine (if (contains? (or extra-proposals {}) :tm-motor)
                  (tm-combine-config config combine0)
                  combine0)]
    (cond-> {:head (get-in ctx [:decision :head])
             :action-model model
             :efe-opts opts
             :t (:step ctx)
             :habitual (:habitual ctx)
             :phi phi
             :arbiter (:arbiter ctx)
             :arbiter-features arb-features
             :skill-proposal (:skill-proposal ctx)
             :combine combine}
      (contains? config :habitual-explore?)
      (assoc :habitual-explore? (boolean (:habitual-explore? config)))
      (seq extra-proposals)
      (assoc :extra-proposals extra-proposals))))

(defn- decision-result [{:keys [res phi ground-res model]}]
  (cond-> {:head (:head res)
           :selection (:selection res)
           :efe (:efe res)
           :action (:action res)
           :action-vector (:action-vector res)
           :action-sdr (:action-sdr res)
           :habitual-proposal (:habitual res)
           :skill-proposal (:skill-proposal res)
           :arbiter-proposal (:arbiter-proposal res)
           :phi phi
           :arbiter (:arbiter res)}
    (some? model) (assoc :action-model model)
    (some? (:habitual-state res)) (assoc :habitual-state (:habitual-state res))
    (some? (get-in res [:selection :rng-state]))
    (assoc :action-rng-state (long (get-in res [:selection :rng-state])))
    (:grounding ground-res) (assoc :grounding (:grounding ground-res))
    (get-in res [:extra-proposals :tm-motor])
    (assoc :tm-motor-proposal (get-in res [:extra-proposals :tm-motor]))))

(defn- sync-grounding-models [regions beliefs grounding]
  (let [model (or (:action-model regions) (:action-model beliefs))]
    (if (and model grounding)
      (let [synced (grounding/sync-action-model-indices
                    model (:registry grounding))]
        (if (identical? synced model)
          [regions beliefs]
          [(assoc regions :action-model synced)
           (assoc beliefs :action-model synced)]))
      [regions beliefs])))

(def ^:private precision-fns
  (delay {:attention-opts
          (requiring-resolve
           'holon.sensorimotor.precision-attention/attention-opts)
          :scale (requiring-resolve 'holon.sensorimotor.precision-attention/scale)
          :gain-factor
          (requiring-resolve 'holon.sensorimotor.precision-attention/gain-factor)
          :efe-opts
          (requiring-resolve 'holon.sensorimotor.precision-attention/efe-opts)}))

(defn- precision-efe-opts [config ctx opts]
  (if (:precision-gain? config)
    ((:efe-opts @precision-fns) config ctx opts)
    opts))

(defn- standard-decision [action-space descriptor config ctx]
  (let [model0 (or (:action-model (:regions ctx))
                   (get-in ctx [:beliefs :action-model]))]
    (when-not model0
      (fail! "standard decision needs a regions action-model" {}))
    (let [phi ((or (:joint-features config)
                   (fn [ctx] (standard-joint-sdr descriptor config ctx)))
               ctx)
          grounded-prefs (grounded-preferences config ctx)
          prefs (cond
                  (:preferences-fn config) ((:preferences-fn config) ctx)
                  grounded-prefs grounded-prefs
                  :else (:preferences config))
          ground-res (resolve-current-ground-state config ctx)
          model (if-let [registry (get-in ground-res [:grounding :registry])]
                  (grounding/sync-action-model-indices model0 registry)
                  model0)
          ground-state (:state-index ground-res)
          state (cond
                  (:decision-state-fn config) ((:decision-state-fn config) ctx)
                  (some? ground-state) (long ground-state)
                  :else (or (:decision-state (:env-observation ctx)) 0))
          curiosity-state (:curiosity ctx)
          total-drive (double (or (:total-drive ctx) 0.0))
          base-key (:curiosity-key ctx)
          unc (double (or (:uncertainty (:env-observation ctx)) 0.0))
          A (long (:actions model))
          candidates (range A)
          intrinsic-bonuses
          (or (:curiosity-bonuses ctx)
              (curiosity-bonuses-for {:curiosity-state curiosity-state :key base-key
                                      :drive total-drive :uncertainty unc
                                      :candidates candidates}))
          belief (decision-state-belief
                  config ctx model
                  (get-in ground-res [:grounding :registry]))
          opts (precision-efe-opts
                config ctx
                (hierarchy-runtime/merge-decision-opts
                 config ctx (:grounding ground-res)
                 (decision-efe-opts
                  {:state state :belief belief :prefs prefs
                   :action-space action-space :bonus intrinsic-bonuses})))
          arb-features (into {}
                             (map (fn [a] [(long a)
                                           (arbiter-features-for config ctx phi a)])
                                  candidates))
          tm-prop (tm-motor-proposal config ctx action-space A)
          extra-proposals (when tm-prop {:tm-motor tm-prop})
          res (decision/decide
               (decision-call-opts {:ctx ctx :config config :model model
                                    :opts opts :phi phi
                                    :arb-features arb-features
                                    :extra-proposals extra-proposals}))]
      (decision-result {:res res :phi phi :ground-res ground-res
                        :model model}))))

(defn- base-credit-signals [env-result reward]
  (or (:signals env-result)
      {:drive-reduction (double (or (:drive-reduction env-result) 0.0))
       :env-reward reward
       :feedback (double (or (:feedback env-result) 0.0))}))

(defn- drive-reduction-for [needs prev-values next-values]
  (if (and (seq needs) (map? prev-values) (map? next-values)
           (seq prev-values) (seq next-values))
    (double (goals/goal-reward (vec needs) prev-values next-values))
    0.0))

(defn- learn-signals [config ctx env-result reward]
  (let [curiosity-reward (double (or (:curiosity-reward ctx)
                                     (:curiosity-reward env-result) 0.0))
        drive-red (double (or (:drive-reduction ctx)
                              (:drive-reduction env-result)
                              (drive-reduction-for (:needs config)
                                                   (:need-values ctx)
                                                   (or (:next-need-values ctx)
                                                       (:need-values env-result)))))]
    (assoc (base-credit-signals env-result reward)
           :curiosity curiosity-reward
           :drive-reduction drive-red)))

(defn- outcome-goals-for [config ctx env-result]
  (let [needs (:needs config)
        prev (:need-values ctx)
        next (or (:next-need-values ctx) (:need-values env-result))]
    (cond
      (:outcome-goals-fn config) ((:outcome-goals-fn config) ctx)
      (contains? env-result :outcome-goals) (:outcome-goals env-result)
      (and (seq needs) (map? prev) (map? next)
           (seq prev) (seq next))
      (into {}
            (for [need needs
                  :let [id (:id need)]]
              [id (- (double (goals/drive need (double (get prev id 0.0))))
                     (double (goals/drive need (double (get next id 0.0)))))]))
      :else nil)))

(defn- block-activity [block]
  (let [w (max 1 (long (:width block 1)))
        n (count (:sdr block))]
    (max 0.0 (min 1.0 (/ (double n) (double w))))))

(defn- sensory-attention-maps [ctx]
  (let [raw (:sensory-observation ctx)
        block-ids (:block-order raw)
        region-ids (keys (get-in ctx [:regions :regions]))]
    {:salience (merge
                (into {} (for [bid block-ids]
                           [bid (block-activity (get-in raw [:blocks bid]))]))
                (into {} (for [rid region-ids] [rid 0.5])))
     :novelty (merge
               (into {} (for [bid block-ids] [bid 1.0]))
               (into {} (for [rid region-ids] [rid 1.0])))}))

(defn- default-attention-opts [{:keys [config ctx env-result reward credited
                                       curiosity? outcome-goals]}]
  (let [{:keys [salience novelty]} (sensory-attention-maps ctx)
        base {:salience (merge
                         salience
                         (cond-> {:reward (Math/abs reward)}
                           (number? (:prediction-error env-result))
                           (assoc :surprise
                                  (Math/abs (double (:prediction-error env-result)))))
                         (hierarchy-runtime/attention-salience (:hierarchy ctx)))
              :novelty (assoc novelty :action
                              (if curiosity?
                                (double (or (:raw-novelty ctx) 0.0))
                                1.0))
              :drives (:drives ctx {})
              :outcome-goals outcome-goals
              :reward credited}]
    (merge base (when (:precision-salience? config)
                  ((:attention-opts @precision-fns) config ctx)))))

(defn- explicit-next-phi [config ctx env-result]
  (cond
    (:next-phi-fn config)
    {:supplied? true :value (or ((:next-phi-fn config) ctx) [])}
    (contains? env-result :next-phi)
    {:supplied? true :value (or (:next-phi env-result) [])}
    :else {:supplied? false :value nil}))

(defn- strictly-suboptimal-selection? [proposal selected]
  (let [scores (:scores proposal)]
    (and (map? scores)
         (contains? scores (long selected))
         (let [chosen (double (get scores (long selected) 0.0))
               best (reduce max (map double (vals scores)))]
           (< chosen best)))))

(defn- trace-cut-opts [config]
  (cond-> {:trace-cut-mode (or (:habitual-trace-cut config) :soft)
           :trace-cut-decay (double (or (:habitual-trace-cut-decay config) 0.5))}
    (contains? config :habitual-trace-update-mode)
    (assoc :trace-update-mode (:habitual-trace-update-mode config))
    (contains? config :habitual-trace-max)
    (assoc :trace-max (:habitual-trace-max config))))

(defn- learn-update-opts [config ctx action]
  (let [prop (:habitual-proposal ctx)]
    (merge (trace-cut-opts config)
           {:selected-action (long action)
            :greedy-action (:greedy-action prop)
            :cut-traces? (boolean (strictly-suboptimal-selection? prop action))})))

(defn- pending-learn-opts [pending trace-opts]
  (merge trace-opts
         {:selected-action (:action pending)
          :greedy-action (:greedy-action pending)
          :cut-traces? (boolean (:cut-traces? pending))}))

(defn- next-habitual-pending [opts phi action reward]
  {:phi (vec phi) :action action :reward reward
   :greedy-action (:greedy-action opts)
   :cut-traces? (:cut-traces? opts)
   :trace-cut-mode (:trace-cut-mode opts)
   :trace-cut-decay (:trace-cut-decay opts)
   :arbiter-features (:arbiter-features opts)})

(defn- distill-habitual [config ctx habitual]
  (if-not (contains? config :habitual-distill-rate)
    habitual
    (habitual/distill
     habitual (:phi ctx) (:efe ctx)
     {:rate (:habitual-distill-rate config)
      :min-confidence (or (:habitual-distill-min-confidence config) 0.75)
      :min-margin (or (:habitual-distill-min-margin config) 0.1)
      :max-uncertainty (or (:habitual-distill-max-uncertainty config) 0.25)
      :max-delta (or (:habitual-distill-max-delta config) 0.1)})))

(defn- learn-arbiters
  [{:keys [config ctx phi action credited done? custom pending arb-features eta-scale]}]
  (let [af (or arb-features
               (when (and (:arbiter ctx) (arbiter-bootstrap? config))
                 (arbiter-features-for config ctx phi action)))
        arb0 (arbiter-update-pending
              {:arb (:arbiter ctx) :config config :ctx ctx :phi phi
               :pending pending :eta-scale eta-scale})
        arb' (arbiter-update-current
              {:arb arb0 :config config :ctx ctx :phi phi :action action
               :credited credited :done? done?
               :supplied? (:supplied? custom) :next-phi (:value custom)
               :eta-scale eta-scale})]
    {:arbiter arb' :arbiter-features af}))

(defn- standard-learn [config ctx]
  (let [{:keys [env-result action phi]} ctx
        reward (double (or (:reward env-result) 0.0))
        done? (boolean (:terminal? env-result))
        precision? (boolean (:precision-gain? config))
        gain (if precision?
               (double ((:gain-factor @precision-fns) config ctx))
               1.0)
        signals (learn-signals config ctx env-result reward)
        [credit' credited0] (if precision?
                              (credit/compose (:credit ctx) signals
                                              {:eta-scale gain})
                              (credit/compose (:credit ctx) signals))
        credited credited0
        outcome-goals (outcome-goals-for config ctx env-result)
        pending (:habitual-pending ctx)
        action (long action)
        custom (explicit-next-phi config ctx env-result)
        {arb' :arbiter arb-features :arbiter-features}
        (learn-arbiters {:config config :ctx ctx :phi phi :action action
                         :credited credited :done? done? :custom custom
                         :pending pending :eta-scale gain})
        habitual0 (:habitual ctx)
        trace-opts (trace-cut-opts config)
        eta-opts (if precision? {:eta-scale gain} {})
        habitual1 (if pending
                    (habitual/learn habitual0 (:phi pending) (:action pending)
                                    (:reward pending) phi false
                                    (merge (pending-learn-opts pending trace-opts)
                                           eta-opts))
                    habitual0)
        opts (cond-> (assoc (learn-update-opts config ctx action)
                            :arbiter-features arb-features)
               precision? (assoc :eta-scale gain))
        [hab' pending']
        (cond
          done?
          [(habitual/learn habitual1 phi action credited [] true opts) nil]
          (:supplied? custom)
          [(habitual/learn habitual1 phi action credited (:value custom) false opts)
           nil]
          :else
          [habitual1 (next-habitual-pending opts phi action credited)])
        attn-opts (if-let [f (:attention-input-fn config)]
                    (f (assoc ctx :credited-reward credited))
                    (default-attention-opts
                     {:config config :ctx ctx :env-result env-result :reward reward
                      :credited credited :curiosity? (some? (:curiosity ctx))
                      :outcome-goals outcome-goals}))
        [attn' _] (attention/cycle (:attention ctx)
                                   (merge {:reward-focus-mode :current}
                                          attn-opts))]
    {:habitual (distill-habitual config ctx hab')
     :habitual-pending pending'
     :arbiter arb'
     :attention attn'
     :credit credit'
     :credit-reward credited}))

(defn standard-collaborators
  "Default reusable engine stage collaborators for the standard Holon stack.
  Every stage is invoked on each step; config hooks may override behavior
  without duplicating loop mechanics in adapters."
  [{:keys [action-space descriptor config include?]}]
  (let [learn? (if (contains? config :learn?) (boolean (:learn? config)) true)
        active? (fn [k] (if (fn? include?) (include? k) true))]
    (cond-> {}
      (active? :spatial-pooler)
      (assoc :spatial-pooler
             (fn [sp-state ctx]
               (sp/step! sp-state (:features ctx) learn?)))
      (active? :temporal-memory)
      (assoc :temporal-memory
             (fn [tm-state ctx]
               (tm/activate-step
                tm-state
                {:active-columns (or (:spatial-columns ctx) (:features ctx))
                 :action-sdr (when-let [pa (:prev-action ctx)]
                               (sm/encode-action-sdr action-space pa))
                 :learn? learn?})))
      (active? :scope)
      (assoc :scope
             (fn [rt ctx]
               (let [bits (sm/sorted-sdr (or (:spatial-columns ctx) (:features ctx)))
                     y (if-let [f (:scope-observation-fn config)]
                         (f ctx)
                         (double-array [(max 0.0 (double (or (:last-reward ctx) 0.0)))]))
                     opts (when-let [pa (:prev-action ctx)]
                            (let [a (if-let [f (:scope-action-fn config)]
                                      (f pa ctx)
                                      (first pa))]
                              (when (some? a) {:action (long a)})))]
                 (srt/observe! rt bits y opts))))
      (active? :regions)
      (assoc :regions standard-regions)
      (active? :decision)
      (assoc :decision
             (fn [ctx]
               (standard-decision action-space descriptor config ctx)))
      (active? :learn)
      (assoc :learn (fn [ctx] (standard-learn config ctx)))
      (active? :efference-copy)
      (assoc :efference-copy
             (fn [tm-state ctx]
               (tm/depolarize-step
                tm-state
                {:action-sdr (when-let [av (:action-vector ctx)]
                               (sm/encode-action-sdr action-space av))
                 :apical-input (hierarchy-runtime/efference-apical-input tm-state ctx)
                 :learn? learn?}))))))

;; --- telemetry --------------------------------------------------------------

(defn derive-telemetry
  "Telemetry derived from the current runtime state snapshot (no parallel
  counters)."
  [state]
  (let [dec (:decision state)
        sel (:selection dec)
        model (or (get-in state [:beliefs :action-model])
                  (:action-model (:regions state)))
        tr (:pending-transition state)]
    (cond-> {:source :state-snapshot
     :step (long (:step state 0))
     :action (get-in dec [:action])
     :action-vector (get-in dec [:action-vector])
     :candidates (vec (sort (keys (:scores sel))))
     :selection-method (:method sel)
     :planning-mode (:planning-mode sel)
     :planning-uncertainty (:planning-uncertainty sel)
     :efe-method (get-in dec [:efe :method])
     :fallback? (boolean (get-in dec [:efe :fallback?]))
     :decision-visits (long (get-in dec [:head :visits] 0))
     :observation-step (long (get-in state [:observation :step] 0))
     :pipeline-step (long (get-in state [:pipeline :step] 0))
     :spatial-timestep (long (get-in state [:spatial-pooler :timestep] 0))
     :temporal-step (long (get-in state [:htm :lru-step] 0))
     :scope-observations (long (get-in state [:scope :scope :observations] 0))
     :belief-observations (long (:observations model 0))
     :habitual-step (long (get-in state [:habitual :step] 0))
     :attention-focus (vec (or (get-in state [:attention :prev-focus]) []))
     :credit-scale (double (get-in state [:credit :scale] 1.0))
     :last-reward (double (or (:last-reward state) 0.0))
     :last-transition (when (map? tr)
                        (select-keys tr [:action :state :next-state :outcome :reward]))
     :agenda-active (get-in state [:agenda :active])
     :agenda-focus (when (:agenda state) (agenda/focus (:agenda state) 4))
     :curiosity-bonus (double (or (:curiosity-bonus state) 0.0))
     :total-drive (double (or (get-in state [:drive-features :total-drive]) 0.0))
     :credit-channels (:credit-channels state)
     :credit-reward (double (or (:credit-reward state) 0.0))
     :skill-proposal (boolean (some? (get-in state [:decision :skill-proposal])))
     :terminal? (boolean (:terminal? state))}
      (get-in state [:stage-info :feature-providers])
      (assoc :feature-providers (get-in state [:stage-info :feature-providers])
             :feature-sources (get-in state [:stage-info :feature-sources])))))

(defn- attach-decision-telemetry [tel state]
  (let [sel (get-in state [:decision :selection])
        tm (get-in state [:decision :tm-motor-proposal])]
    (cond-> tel
      (:policy-complexity sel)
      (assoc :policy-complexity (double (:policy-complexity sel)))
      (some? tm)
      (assoc :tm-motor-proposal (select-keys tm [:action :scores :probs])))))

(defn telemetry
  "Derive telemetry fresh from the current runtime state snapshot; applies an
  optional :telemetry collaborator override (fn [state base] -> map)."
  [runtime]
  (let [collab (::collaborators runtime {})
        base (hierarchy-runtime/attach-telemetry
              (attach-decision-telemetry (derive-telemetry runtime) runtime)
              runtime)]
    (if-let [f (:telemetry collab)]
      (f runtime base)
      base)))

;; --- runtime construction / step -------------------------------------------

(defn- clone-state [x] (arrays/clone-value x))

(defn- attach-internals [runtime cfg collab]
  (assoc runtime ::config cfg ::collaborators collab))

(defn make-runtime
  "Build an initialized whole-loop runtime over the schema-v1 state.

  opts:
  :adapters sensory pipeline adapter entries (or :pipeline an open pipeline)
  :env {:initial env :observe (fn [env] {:inputs :needs :drives :attention
         :channels :decision-state :entity-id}) :step (fn [env action-ctx]
         {:env :reward :terminal? :outcome :transition :signals
          :drive-reduction :needs :drives :next-phi})}
  :action-space shared descriptor from holon.sensorimotor/action-space
  :feature-space features/make-space space for sensory observations
  :descriptor shared feature-space descriptor (HTM/region-modality/drive blocks)
  :initial map of initial stage states (:htm :spatial-pooler :scope
     :regions :beliefs :decision :habitual :attention :credit :arbiter
     :observation optional; initial observation is assigned automatically from
     adapters+env when absent)
  :config engine collaborator config (:preferences :efe-opts :combine
     :regions-event-fn :scope-observation-fn :joint-features etc), plus
     default-off unified integration blocks :needs (need specs for
     goals/drive-features and outcome schema), :agenda (agenda opts/state),
     :curiosity (curiosity opts/state), :grounding ({:state-fn :next-state-fn
     :beta :threshold :events :max-active :outcome-schema :registry}),
     and :skill ({:width :actions :outcomes ...}; :outcome-weights,
     :skill-cues-fn, :skill-signal-fn, :epsilon). These may also be passed
     top-level. Debug flag :validate? (default false; alias
     :validate-state?) enables full sm/validate-state on step/snapshot/restore
     for development and tests; production keeps the low-overhead path and
     reuses canonical pipeline observations/features.
  :collaborators optional stage collaborator overrides merged over
     standard-collaborators."
  [opts]
  (when-not (map? opts)
    (fail! "make-runtime expects an options map" {:opts opts}))
  (let [aspace (:action-space opts)
        layout (hierarchy-runtime/effective-layout
                opts (:descriptor opts) (:feature-space opts))
        space (:space layout)
        descriptor (:descriptor layout)
        env-spec (:env opts)
        env0 (clone-state (env-initial env-spec))
        initial (or (:initial opts) {})
        cfg (hierarchy-runtime/augment-config
             (merge {:validate? false}
                    (or (:config opts) {})
                    (select-keys opts [:needs :grounding :agenda :curiosity :skill
                                       :preferences :preferences-fn :efe-opts :combine
                                       :regions-event-fn :regions-entity-fn
                                       :scope-observation-fn :joint-features :needs-config
                                       :hierarchy :validate? :validate-state?
                                       :feature-providers :state-belief-mode
                                       :state-belief-fn :habitual-explore?
                                       :tm-motor-proposal? :tm-motor-weight
                                       :precision-salience? :precision-gain?
                                       :anti-dwell-weight :anti-dwell-scale
                                       :anti-dwell-drive :settle-weight
                                       :habitual-distill-rate
                                       :habitual-distill-min-confidence
                                       :habitual-distill-min-margin
                                       :habitual-distill-max-uncertainty
                                       :habitual-distill-max-delta])))
        fps ((requiring-resolve 'holon.features.providers/validate-providers)
             (:feature-providers cfg))
        cfg (cond-> cfg fps (assoc :feature-providers fps))
        pipeline0 (make-pipeline-from opts)
        [pipeline obs0 obs-spec]
        (if-let [obs (:observation initial)]
          (do
            (sm/validate-observation obs)
            [pipeline0 (clone-state obs) ((:observe env-spec) env0)])
          (let [spec ((:observe env-spec) env0)
                _ (when-not (and (map? spec) (contains? spec :inputs))
                    (fail! "env :observe must return a map with :inputs" {:spec spec}))
                [pipeline' raw] (sensory/pipeline-observe pipeline0 (:inputs spec))
                obs (encode-observation raw aspace nil (:needs spec) (:drives spec)
                                       (:attention spec))]
            [pipeline' obs spec]))
        _ (when-not (map? aspace)
            (fail! "runtime needs :action-space descriptor" {:action-space aspace}))
        _ (when-not (and (map? space) (integer? (:n space)))
            (fail! "runtime needs :feature-space" {:feature-space space}))
        _ (when-not (and (map? descriptor) (:blocks descriptor))
            (fail! "runtime needs :descriptor" {:descriptor descriptor}))
        collab0 (standard-collaborators
                 {:action-space aspace :descriptor descriptor
                  :config cfg :include? (:include-collaborators opts)})
        collab (merge (hierarchy-runtime/collab collab0 opts cfg)
                      (or (:collaborators opts) {}))
        regions-src (or (:regions initial)
                        (fail! "runtime :initial needs :regions" {}))
        regions0 (-> (grounding/reattach-action-model-caches
                      {:regions regions-src}
                      {:regions (clone-state regions-src)})
                     :regions)
        beliefs-src (or (:beliefs initial)
                        (if-let [am (:action-model regions-src)]
                          {:action-model am}
                          {}))
        beliefs0 (-> (grounding/reattach-action-model-caches
                      {:beliefs beliefs-src}
                      {:beliefs (clone-state beliefs-src)})
                     :beliefs)
        decision0 (clone-state (or (:decision initial)
                                   {:head (region-decision/make-head)
                                    :selection nil :efe nil :action nil}))
        ecfg cfg
        needs-spec (or (:needs cfg) (:needs-config cfg))
        agenda-cfg (or (:agenda opts) (:agenda ecfg))
        curiosity-cfg (or (:curiosity opts) (:curiosity ecfg))
        grounding-cfg (or (:grounding opts) (:grounding ecfg))
        skill-cfg (or (:skill opts) (:skill ecfg))
        agenda0 (when (some? agenda-cfg)
                  (if (and (map? agenda-cfg) (:schema-version agenda-cfg))
                    (clone-state agenda-cfg)
                    (agenda/make-agenda agenda-cfg)))
        curiosity0 (when (some? curiosity-cfg)
                     (if (and (map? curiosity-cfg) (= 1 (:schema-version curiosity-cfg)))
                       (clone-state curiosity-cfg)
                       (curiosity/make-curiosity curiosity-cfg)))
        grounding0 (when (some? grounding-cfg)
                     {:registry (clone-state (or (:registry grounding-cfg)
                                                 (grounding/make-state-registry
                                                  (select-keys grounding-cfg [:max-active]))))
                      :outcome-schema (or (:outcome-schema grounding-cfg)
                                          (grounding/make-outcome-schema
                                           (vec (or needs-spec []))
                                           (vec (or (:events grounding-cfg) []))
                                           {:threshold (:threshold grounding-cfg)}))
                      :current-id nil})
        hierarchy0 (hierarchy-runtime/make-coordinator
                    {:opts opts :ecfg ecfg :grounding grounding0
                     :regions regions0 :beliefs beliefs0 :aspace aspace
                     :needs needs-spec})
        skill-tables0 (when (some? skill-cfg)
                        (let [w (long (:width skill-cfg 8))
                              a (long (:actions skill-cfg 2))
                              outs (:outcomes skill-cfg)
                              pairs (if (map? outs) outs
                                        (zipmap (or outs [:reward]) (repeat {})))]
                          (into {} (for [[oid oopts] pairs]
                                     [oid (skill/make-skill
                                           w a (merge (select-keys skill-cfg
                                                                   [:mode :horizon :memory
                                                                    :prior :minimum :delay])
                                                      oopts))]))))
        state0 {:schema-version sm/state-schema-version
                :step (long (or (:step initial) 0))
                :observation obs0
                :htm (clone-state (or (:htm initial)
                                      (fail! "runtime :initial needs :htm" {})))
                :regions regions0
                :beliefs beliefs0
                :decision decision0
                :habitual (hierarchy-runtime/widen-habitual
                           (clone-state (or (:habitual initial)
                                            (fail! "runtime :initial needs :habitual" {})))
                           descriptor)
                :habitual-pending nil
                :attention (clone-state (or (:attention initial)
                                            (attention/make-attention [])))
                :credit (clone-state (or (:credit initial) (credit/make-credit {})))
                :telemetry {}
                :pipeline pipeline
                :spatial-pooler (clone-state (or (:spatial-pooler initial)
                                                 (fail! "runtime :initial needs :spatial-pooler" {})))
                :scope (clone-state (or (:scope initial)
                                        (fail! "runtime :initial needs :scope" {})))
                :arbiter (hierarchy-runtime/widen-arbiter
                          (clone-state (:arbiter initial)) descriptor)
                :env env0
                :needs (or (:needs obs-spec) {})
                :drives (or (:drives obs-spec) {})
                :prev-action nil
                :last-reward (double (or (:last-reward initial) 0.0))
                :last-outcome nil
                :pending-transition nil
                :terminal? false
                :need-values (or (:need-values obs-spec) {})
                :prev-need-values (or (:need-values obs-spec) {})
                :drive-features nil
                :curiosity nil
                :curiosity-bonus 0.0
                :agenda nil
                :grounding nil
                :skill skill-tables0
                :credit-channels nil
                :stage-info {}}
        state0 (cond-> state0
                 needs-spec (assoc :needs-config needs-spec)
                 agenda0 (assoc :agenda agenda0)
                 curiosity0 (assoc :curiosity curiosity0 :curiosity-context nil)
                 grounding0 (assoc :grounding grounding0) hierarchy0 (assoc :hierarchy hierarchy0))
        s0 (assoc state0 :telemetry (derive-telemetry state0))
        rt (attach-internals s0 (assoc opts :config cfg
                                       :descriptor descriptor
                                       :feature-space space) collab)]
    (sm/validate-state (dissoc rt ::config ::collaborators))
    (assoc rt :telemetry (telemetry rt))))

(defn- clone-runtime-state [runtime snapshot?]
  (let [state (dissoc runtime ::config ::collaborators)
        copied (cond
                 (not (validate-state? runtime)) (arrays/clone-value state)
                 snapshot? (sm/snapshot-state state)
                 :else (sm/restore-state state))
        copied (grounding/reattach-action-model-caches state copied)]
    (assoc copied
           ::config (::config runtime)
           ::collaborators (::collaborators runtime))))

(defn snapshot
  "Whole-loop deterministic snapshot: deep-copies adapters/env/HTM/SP/scope/
  region/belief/decision/habitual/arbiter/attention/credit state and RNGs;
  immutable config/callback specs are shared."
  [runtime]
  (clone-runtime-state runtime true))

(defn restore
  "Restore an independent runtime from snapshot output."
  [snapshot]
  (when-not (map? snapshot)
    (fail! "restore expects a snapshot map" {:snapshot snapshot}))
  (clone-runtime-state snapshot false))

(defn reset
  "Deterministic whole-episode reset by rebuilding from the preserved initial
  configuration (fresh adapters, env, HTM/SP/scope/region/belief/decision/
  habitual/arbiter/attention/credit state and RNGs)."
  [runtime]
  (make-runtime (::config runtime)))

(defn- require-collab [collab k]
  (let [f (get collab k)]
    (when-not (fn? f)
      (fail! "runtime collaborator missing or not a function" {:collaborator k}))
    f))

(defn- result-state [x]
  (cond
    (map? x) x
    (and (sequential? x) (= 2 (count x))) (first x)
    :else (fail! "collaborator returned invalid state result" {:result x})))

(defn- stage-result [x]
  (if (and (sequential? x) (= 2 (count x)))
    x
    [x nil]))

(defn step
  "Advance the runtime by one closed-loop step, invoking every configured
  stage in contract order and returning the validated next runtime state."
  [runtime]
  (when-not (map? runtime)
    (fail! "step expects a runtime map" {:runtime runtime}))
  (sm/validate-observation (:observation runtime))
  (maybe-validate-state! runtime)
  (let [cfg (::config runtime)
        collab (::collaborators runtime)
        aspace (:action-space cfg)
        space (:feature-space cfg)
        descriptor (:descriptor cfg)
        step-no (long (:step runtime 0))
        env0 (:env runtime)
        env-spec (:env cfg)
        env-obs ((:observe env-spec) env0)
        _ (when-not (and (map? env-obs) (contains? env-obs :inputs))
            (fail! "env :observe must return a map with :inputs" {:spec env-obs}))
        [pipe' raw] (sensory/pipeline-observe (:pipeline runtime) (:inputs env-obs))
        ecfg (:config cfg)
        needs-spec (or (:needs ecfg) (:needs cfg) (:needs-config runtime))
        need-values (or (:need-values env-obs) (:need-values runtime) {})
        drive-features (when needs-spec
                         (goals/drive-features needs-spec need-values
                                               (:prev-need-values runtime)))
        needs (if drive-features need-values
                  (or (:needs env-obs) (:needs runtime) {}))
        drives (if drive-features (:drives drive-features)
                   (or (:drives env-obs) (:drives runtime) {}))
        total-drive (double (or (:total-drive drive-features) 0.0))
        curiosity-state (:curiosity runtime)
        agenda-state (:agenda runtime)
        curiosity-key0 (stable-curiosity-key
                        ecfg {:env-observation env-obs
                              :sensory-observation raw
                              :runtime runtime :config ecfg})
        model (or (:action-model (:regions runtime))
                  (get-in runtime [:beliefs :action-model]))
        A (long (or (:actions model) (sm/joint-action-count aspace) 1))
        candidates (range A)
        curiosity-bonuses0 (curiosity-bonuses-for
                            {:curiosity-state curiosity-state
                             :key curiosity-key0 :drive total-drive
                             :uncertainty (:uncertainty env-obs)
                             :candidates candidates})
        curiosity-bonus0 (double (if curiosity-bonuses0
                                   (apply max 0.0 (vals curiosity-bonuses0))
                                   0.0))
        raw-novelty0 (when curiosity-state
                       (double (apply max 0.0
                                      (for [a candidates]
                                        (curiosity/count-novelty
                                         curiosity-state [curiosity-key0 a])))))
        agenda0 (next-agenda {:agenda-state agenda-state
                              :drive-features drive-features
                              :curiosity-state curiosity-state
                              :curiosity-bonus curiosity-bonus0
                              :ecfg ecfg :runtime runtime})
        prev-focus (vec (or (get-in runtime [:attention :prev-focus]) []))
        agenda-focus (when agenda0 (vec (take 8 (agenda/focus agenda0 8))))
        focus (if (seq agenda-focus)
                (vec (distinct (concat agenda-focus prev-focus)))
                prev-focus)
        gate-focus (if-let [f (:sensory-focus-fn ecfg)]
                     (vec (f {:focus focus :env-observation env-obs
                              :runtime runtime}))
                     (vec (distinct (concat focus
                                            (get-in env-obs [:attention :focus] [])))))
        sm-obs (encode-observation raw aspace (:prev-action runtime)
                                   needs drives {:focus focus} drive-features)
        features (gate-features space
                                (sensory/observation->features
                                 (:sensory sm-obs) space {:validated? true})
                                gate-focus ecfg)
        feature-providers (:feature-providers ecfg)
        prov-res (when (seq feature-providers)
                   ((requiring-resolve 'holon.features.providers/collect-features)
                    feature-providers
                    {:step step-no :runtime runtime :env env0
                     :env-observation env-obs :observation sm-obs
                     :sensory-observation (:sensory sm-obs)
                     :features features :needs needs :drives drives
                     :drive-features drive-features}
                    (long (:n space))))
        features (if prov-res
                   ((requiring-resolve 'holon.features.providers/merge-bits)
                    features (:bits prov-res))
                   features)
        skill-cfg (or (:skill ecfg) (:skill cfg))
        skill-tables (:skill runtime)
        skill-cues (when (and skill-cfg (seq skill-tables))
                     (skill-cues-for {:skill-cfg skill-cfg :features features
                                      :env-obs env-obs :runtime runtime
                                      :step-no step-no}))
        skill-proposal0 (skill-proposal-for {:skill-cfg skill-cfg
                                             :skill-tables skill-tables
                                             :skill-cues skill-cues
                                             :drives drives :agenda agenda0
                                             :curiosity-bonus curiosity-bonus0})
        ctx0-base {:step step-no :config ecfg :runtime runtime :env env0
              :env-observation env-obs :observation sm-obs
              :sensory-observation (:sensory sm-obs)
              :features features :needs needs :drives drives
              :need-values need-values :drive-features drive-features
              :total-drive total-drive :curiosity curiosity-state
              :curiosity-key curiosity-key0
              :curiosity-bonuses curiosity-bonuses0
              :raw-novelty raw-novelty0 :agenda agenda0
              :skill-cues skill-cues :skill-proposal skill-proposal0
              :prev-action (:prev-action runtime)
              :last-reward (double (or (:last-reward runtime) 0.0))
              :last-transition (:pending-transition runtime)
              :regions (:regions runtime)
              :beliefs (:beliefs runtime)
              :htm (:htm runtime)
              :decision (:decision runtime)
              :habitual (:habitual runtime)
              :habitual-pending (:habitual-pending runtime)
              :attention (:attention runtime)
              :credit (:credit runtime)
              :arbiter (:arbiter runtime)
              :grounding (:grounding runtime)
              :outcome-schema (get-in runtime [:grounding :outcome-schema])}
        rt-hierarchy (:hierarchy runtime)
        ctx0 (cond-> ctx0-base
               rt-hierarchy (assoc :hierarchy rt-hierarchy))
        sp-fn (require-collab collab :spatial-pooler)
        [sp' sp-info] (stage-result (sp-fn (:spatial-pooler runtime) ctx0))
        spatial-cols (or (:active-columns sp-info) features)
        ctx1 (assoc ctx0 :spatial-pooler sp'
                    :spatial-columns spatial-cols
                    :stage-info {:spatial-pooler sp-info})
        tm-fn (require-collab collab :temporal-memory)
        tm' (result-state (tm-fn (:htm runtime) ctx1))
        ;; Activation-time burst for the transition into o_t: compare the
        ;; active/winner cells with the prior prediction for o_t (stored as
        ;; :prev-predicted-cells by activate-step). Do not use the freshly
        ;; depolarized next-step prediction to credit past error.
        activation-burst (double (tm-burst-fraction tm'))
        ctx2 (assoc ctx1 :htm tm')
        scope-fn (require-collab collab :scope)
        scope-candidates (when (= :scope-soft (:state-belief-mode ecfg))
                           (let [model (or (:action-model (:regions runtime))
                                           (get-in runtime [:beliefs :action-model]))
                                 scope-bits (sm/sorted-sdr
                                             (or (:spatial-columns ctx2)
                                                 (:features ctx2)))
                                 states (long (or (:states model) 2))]
                             (top-k-similarities (get-in runtime [:scope :scope])
                                                 scope-bits states)))
        [scope' scope-info] (stage-result (scope-fn (:scope runtime) ctx2))
        scope-path (:path scope-info)
        scope-fine-id (second scope-path)
        scope-coarse-id (first scope-path)
        ctx3 (assoc ctx2 :scope scope'
                    :scope-info scope-info
                    :scope-path scope-path
                    :scope-fine-id scope-fine-id
                    :scope-coarse-id scope-coarse-id
                    :scope-node (:node scope-info)
                    :scope-coarse-node (:coarse-node scope-info)
                    :scope-fine-similarity (:fine-similarity scope-info)
                    :scope-coarse-similarity (:coarse-similarity scope-info)
                    :scope-candidates scope-candidates
                    :stage-info (assoc (:stage-info ctx2) :scope scope-info))
        curiosity-key (stable-curiosity-key ecfg ctx3)
        curiosity-bonuses (curiosity-bonuses-for
                           {:curiosity-state curiosity-state
                            :key curiosity-key :drive total-drive
                            :uncertainty (:uncertainty env-obs)
                            :candidates candidates})
        curiosity-bonus (double (if curiosity-bonuses
                                  (apply max 0.0 (vals curiosity-bonuses))
                                  0.0))
        raw-novelty (when curiosity-state
                      (double (apply max 0.0
                                     (for [a candidates]
                                       (curiosity/count-novelty curiosity-state
                                                                [curiosity-key a])))))
        agenda1 (next-agenda {:agenda-state agenda-state
                              :drive-features drive-features
                              :curiosity-state curiosity-state
                              :curiosity-bonus curiosity-bonus
                              :ecfg ecfg :runtime runtime})
        skill-proposal (when skill-cfg
                         (skill-proposal-for
                          {:skill-cfg skill-cfg :skill-tables skill-tables
                           :skill-cues skill-cues :drives drives
                           :agenda agenda1 :curiosity-bonus curiosity-bonus}))
        ctx3a (assoc ctx3
                     :curiosity-key curiosity-key
                     :curiosity-bonuses curiosity-bonuses
                     :raw-novelty raw-novelty :agenda agenda1
                     :skill-proposal skill-proposal)
        pending-prev (:grounding-pending runtime)
        close (when (and pending-prev (:grounding ctx3a))
                (close-grounding-pending ctx3a pending-prev))
        closed-pending (:pending close)
        ctx3b (if close
                (assoc ctx3a :last-transition (:transition close)
                       :grounding (:grounding close))
                ctx3a)
        regions-fn (require-collab collab :regions)
        regions' (result-state (regions-fn (:regions runtime) ctx3b))
        beliefs' (if-let [am (:action-model regions')]
                   (assoc (:beliefs runtime) :action-model am)
                   (:beliefs runtime))
        ctx4-pre (assoc ctx3b :regions regions' :beliefs beliefs')
        prepared-hierarchy (when rt-hierarchy
                             (hierarchy-runtime/prepare-episode
                              rt-hierarchy ctx4-pre))
        ctx4 (cond-> ctx4-pre
               rt-hierarchy (assoc :hierarchy
                                   (or prepared-hierarchy rt-hierarchy)))
        dec-fn (require-collab collab :decision)
        dec-res (dec-fn ctx4)
        _ (when-not (map? dec-res)
            (fail! "decision collaborator must return a map" {:result dec-res}))
        action (or (:action dec-res) (get-in dec-res [:decision :action]))
        _ (when-not (some? action)
            (fail! "decision collaborator did not return an :action"
                   {:result (dissoc dec-res :selection :efe :head)}))
        dec-model (:action-model dec-res)
        regions1 (if (some? dec-model)
                   (assoc regions' :action-model dec-model)
                   regions')
        dec-beliefs (if (contains? dec-res :beliefs)
                      (:beliefs dec-res) beliefs')
        beliefs1 (if (some? dec-model)
                   (assoc dec-beliefs :action-model dec-model)
                   dec-beliefs)
        ctx4b (assoc ctx4 :regions regions1 :beliefs beliefs1)
        raw-actions (or (:action-vector dec-res)
                        (if (map? action) action
                            (if (sequential? action) action [action])))
        action-vector (sm/action-vector aspace raw-actions)
        action-sdr (sm/encode-action-sdr aspace action-vector)
        action-id (if (integer? action) (long action)
                      (let [gs (:groups aspace)]
                        (if (= 1 (count gs)) (long (first action-vector))
                            action)))
        habitual-pre-learn (or (:habitual-state dec-res)
                               (:habitual runtime))
        decision' (merge (:decision runtime)
                         (if-let [d (:decision dec-res)] d {})
                         (select-keys dec-res
                                      [:head :selection :efe :habitual-proposal
                                       :arbiter-proposal :skill-proposal :phi
                                       :action-rng-state :tm-motor-proposal])
                         {:action action-id
                          :action-vector action-vector
                          :action-sdr action-sdr})
        arbiter' (if (contains? dec-res :arbiter) (:arbiter dec-res)
                     (:arbiter runtime))
        env-step-fn (:step env-spec)
        env-result (env-step-fn env0 {:action action-id
                                      :action-vector action-vector
                                      :action-sdr action-sdr
                                      :step step-no})
        _ (when-not (and (map? env-result) (contains? env-result :env))
            (fail! "env :step must return a map with :env" {:result env-result}))
        reward (double (or (:reward env-result) 0.0))
        terminal? (boolean (:terminal? env-result))
        env' (clone-state (:env env-result))
        next-values (or (:need-values env-result) need-values)
        deltas (or (:need-deltas env-result)
                   (when needs-spec
                     (into {} (for [n needs-spec
                                    :let [id (:id n)]]
                                [id (- (double (get next-values id 0.0))
                                       (double (get need-values id 0.0)))]))))
        drive-features' (when needs-spec
                           (goals/drive-features needs-spec next-values need-values))
        grounding0 (or (:grounding dec-res) (:grounding runtime))
        grounding-cfg (or (:grounding ecfg) (:grounding cfg))
        defer? (deferred-grounding-step? grounding-cfg env-result)
        sid-deferred (when (and defer? grounding0)
                       (pre-step-grounding-id grounding-cfg ctx4b))
        defer-active? (and defer? (some? grounding0) (some? sid-deferred))
        [reg-d si-d] (if defer-active?
                       (grounding/ensure-state (:registry grounding0) sid-deferred)
                       [nil nil])
        deferred-outcome (when defer-active?
                           (grounding/encode-outcome
                            (:outcome-schema grounding0)
                            deltas (:events env-result)))
        grounding' (if defer-active?
                     (assoc grounding0 :registry reg-d :current-id sid-deferred)
                     (update-grounding
                      {:grounding grounding0
                       :config grounding-cfg :deltas deltas
                       :events (:events env-result) :needs needs
                       :ctx ctx4b :env-result env-result
                       :action-id action-id :terminal? terminal?
                       :observation sm-obs}))
        pending-grounding' (when defer-active?
                             {:state-id sid-deferred :state-index si-d
                              :action action-id :outcome deferred-outcome
                              :reward reward :deltas deltas
                              :events (vec (or (:events env-result) []))
                              :terminal? false
                              :damage (double (or (:damage env-result) 0.0))
                              :drive-features (or drive-features' drive-features)
                              :need-values need-values
                              :next-need-values next-values
                              :uncertainty (double (or (:uncertainty env-obs) 0.0))
                              region-id-key (get-in env-result [:transition region-id-key])
                              :shock? (boolean (or (true? (:shock? env-result))
                                                   (true? (:shock env-result))))
                              :shock-residual (or (:shock-residual env-result)
                                                  (:shock-residual env-obs))
                              :drive-residual (or (:drive-residual env-result)
                                                  (:drive-residual env-obs))
                              :critic-residual (or (:critic-residual env-result)
                                                   (:critic-residual env-obs))
                              :td-residual (or (:td-residual env-result)
                                               (:td-residual env-obs))})
        [regions2 beliefs2] (if grounding'
                              (sync-grounding-models regions1 beliefs1 grounding')
                              [regions1 beliefs1])
        skill' (observe-skills {:skill-tables skill-tables :skill-cfg skill-cfg
                                :skill-cues skill-cues :action-id action-id
                                :env-result env-result :terminal? terminal?
                                :drive-features drive-features
                                :needs-spec needs-spec :next-values next-values
                                :need-values need-values})
        pending-tr (cond
                     defer-active?
                     {:action action-id :state si-d :next-state nil
                      :outcome deferred-outcome :reward reward
                      :state-id sid-deferred}
                     (and grounding' (:last-grounded grounding'))
                     (merge (or (:transition env-result) {})
                            {:action action-id
                             :state (get-in grounding' [:last-grounded :state])
                             :next-state (get-in grounding' [:last-grounded :next-state])
                             :outcome (get-in grounding' [:last-grounded :outcome])
                             :reward reward})
                     :else (:transition env-result))
        curiosity-reward (double (or (:curiosity-reward env-result)
                                     (if curiosity-bonuses
                                       (get curiosity-bonuses action-id 0.0)
                                       0.0)))
        need-for-drive (or (:needs ecfg) (:needs cfg) needs-spec)
        drive-reduction (double
                         (or (:drive-reduction env-result)
                             (:drive-reduction (:signals env-result))
                             (drive-reduction-for need-for-drive need-values next-values)))
        ctx5 (assoc ctx4b
                    :regions regions2
                    :beliefs beliefs2
                    :curiosity-reward curiosity-reward
                    :action action-id
                    :action-vector action-vector
                    :action-sdr action-sdr
                    :phi (:phi decision')
                    :habitual-proposal (:habitual-proposal decision')
                    :habitual habitual-pre-learn
                    :habitual-pending (:habitual-pending runtime)
                    :arbiter arbiter'
                    :drive-reduction drive-reduction
                    :prev-need-values need-values
                    :next-need-values next-values
                    :env-result env-result
                    :reward reward
                    :outcome (:outcome env-result)
                    :terminal? terminal?
                    :next-env env' :pipeline pipe'
                    :grounding grounding' :need-deltas deltas
                    :observation sm-obs :selection (:selection decision')
                    :efe (:efe decision'))
        learn-fn (require-collab collab :learn)
        learn-res (learn-fn ctx5)
        _ (when-not (map? learn-res)
            (fail! "learn collaborator must return a map" {:result learn-res}))
        hierarchy' (when rt-hierarchy
                     (let [base (or prepared-hierarchy rt-hierarchy)
                           defer-current? (deferred-grounding-step?
                                           grounding-cfg env-result)
                           df (or drive-features' drive-features)
                           base (if closed-pending
                                  (hierarchy-runtime/run-stage
                                   (assoc runtime :hierarchy base)
                                   (pending-hierarchy-ctx
                                    (assoc ctx5 :drive-features df)
                                    closed-pending)
                                   collab)
                                  base)]
                       (if defer-current?
                         base
                         (hierarchy-runtime/run-stage
                          (assoc runtime :hierarchy base)
                          (assoc ctx5 :drive-features df) collab))))
        ctx5' (cond-> ctx5 hierarchy' (assoc :hierarchy hierarchy'))
        eff-fn (require-collab collab :efference-copy)
        [htm'' eff-info] (stage-result (eff-fn tm' ctx5'))
        ;; Terminal soft episode boundary: clear TM activity/predictions while
        ;; keeping learned connections, clear transient attention state while
        ;; keeping learned associations. Full runtime/reset remains separate.
        htm-final (if terminal? (tm/reset htm'') htm'')
        explicit-prediction-error? (number? (:prediction-error env-result))
        resolved-prediction-error (double
                                   (if explicit-prediction-error?
                                     (:prediction-error env-result)
                                     activation-burst))
        prev-curiosity-context (:curiosity-context runtime)
        curiosity-visited (observe-curiosity-visit curiosity-state
                                                   curiosity-key action-id)
        curiosity' (cond
                     (nil? curiosity-state) nil
                     explicit-prediction-error?
                     (observe-curiosity-error curiosity-visited curiosity-key
                                              action-id resolved-prediction-error)
                     (and prev-curiosity-context
                          (some? (:key prev-curiosity-context))
                          (some? (:action prev-curiosity-context)))
                     (observe-curiosity-error curiosity-visited
                                              (:key prev-curiosity-context)
                                              (:action prev-curiosity-context)
                                              resolved-prediction-error)
                     :else curiosity-visited)
        credit-channels {:env-reward reward
                         :feedback (double (or (:feedback env-result) 0.0))
                         :drive-reduction drive-reduction
                         :curiosity curiosity-reward
                         :prediction-error resolved-prediction-error}
        habitual' (if (contains? learn-res :habitual)
                    (:habitual learn-res)
                    habitual-pre-learn)
        attention' (if (contains? learn-res :attention)
                     (:attention learn-res) (:attention runtime))
        attention-final (if (and terminal? (some? attention'))
                          (attention/reset-episode! attention')
                          attention')
        credit' (if (contains? learn-res :credit)
                  (:credit learn-res) (:credit runtime))
        needs' (if drive-features' next-values (or (:needs env-result) needs))
        drives' (if drive-features' (:drives drive-features')
                  (or (:drives env-result) drives))
        state1 (cond-> (assoc runtime
                             :step (inc step-no)
                             :need-values next-values
                             :prev-need-values (if terminal? {} need-values)
                             :drive-features drive-features'
                             :agenda agenda1
                             :curiosity curiosity'
                             :curiosity-bonus (double (or (when curiosity-bonuses
                                                            (get curiosity-bonuses action-id))
                                                          0.0))
                      :grounding grounding'
                      :skill (if (some? skill') skill' skill-tables)
                      :credit-channels credit-channels
                      :credit-reward (double (or (:credit-reward learn-res) 0.0))
                      :observation sm-obs
                      :pipeline pipe'
                      :spatial-pooler sp'
                      :htm htm-final
                      :scope scope'
                      :regions regions2
                      :beliefs beliefs2
                      :decision decision'
                      :habitual habitual'
                      :habitual-pending (if terminal?
                                          nil
                                          (if (contains? learn-res :habitual-pending)
                                            (:habitual-pending learn-res)
                                            (:habitual-pending runtime)))
                      :attention attention-final
                      :credit credit'
                      :arbiter (if (contains? learn-res :arbiter)
                                 (:arbiter learn-res)
                                 arbiter')
                      :env env'
                      :needs needs'
                      :drives drives'
                      :prev-action (when-not terminal? action-vector)
                      :last-reward reward
                      :last-outcome (:outcome env-result)
                      :pending-transition pending-tr
                      :grounding-pending pending-grounding'
                      :terminal? terminal?
                      :stage-info (cond-> (assoc (:stage-info ctx3)
                                                 :decision (select-keys dec-res [:phi])
                                                 :learn (select-keys learn-res [:credit-reward])
                                                 :efference-copy eff-info)
                                    prov-res (assoc :feature-providers (:diagnostics prov-res)
                                                    :feature-sources (:sources prov-res))))
                      curiosity-state (assoc :curiosity-context
                                             (when-not terminal?
                                               {:key curiosity-key
                                                :action action-id
                                                :scope-id scope-fine-id
                                                :obs-key (when curiosity-state
                                                           (curiosity/observation-key raw))}))
                      hierarchy' (assoc :hierarchy hierarchy'))]
    (maybe-validate-state! state1)
    (let [state1 (assoc state1 :telemetry {})
          tel (telemetry state1)
          state2 (assoc state1 :telemetry tel)]
      (maybe-validate-state! state2)
      state2)))

(defn advance
  "Advance the runtime by `n` closed-loop steps."
  [runtime n]
  (when-not (and (integer? n) (not (neg? (long n))))
    (fail! "advance n must be a non-negative integer" {:n n}))
  (loop [rt runtime i (long n)]
    (if (zero? i) rt (recur (step rt) (dec i)))))
