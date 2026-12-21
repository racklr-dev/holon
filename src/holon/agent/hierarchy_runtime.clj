(ns holon.agent.hierarchy-runtime
  "Runtime integration helpers for the opt-in hierarchy stage: config block
  creation, EFE top-down merge opts, hierarchy step-data projection and
  derived telemetry attachment."
  (:require [clojure.string :as str]
            [holon.agent.efe-extensions :as ext]
            [holon.agent.grounding :as grounding]
            [holon.agent.hierarchical-inference :as hinf]
            [holon.agent.hierarchical-inference-model :as hmodel]
            [holon.agent.hierarchy :as h]
            [holon.agent.hierarchy-goals :as goals]
            [holon.agent.hierarchy-telemetry :as htelemetry]
            [holon.agent.hierarchy-validation :as hv]
            [holon.agent.inference-policy :as inference-policy]
            [holon.sensorimotor :as sm]))

(set! *unchecked-math* true)

(defn enabled-block [opts ecfg]
  (let [h (or (:hierarchy opts) (:hierarchy ecfg))]
    (hv/hierarchy-block h)))

(defn make-coordinator
  [{:keys [opts ecfg grounding regions beliefs aspace needs]}]
  (when-let [hcfg (enabled-block opts ecfg)]
    (let [am (or (:action-model regions)
                 (get-in beliefs [:action-model]))]
      (h/make-coordinator
       {:config hcfg
        :outcome-schema (get-in grounding [:outcome-schema])
        :registry (:registry grounding)
        :actions (:actions am)
        :action-model am
        :action-space aspace
        :needs needs}))))

(defn decision-opts [ctx _config grounding]
  (when-let [state (:hierarchy ctx)]
    (h/top-down-efe-opts
     state
     {:config (:config state)
      :grounding grounding
      :drive-features (:drive-features ctx)
      :uncertainty (double (or (get-in ctx [:env-observation :uncertainty])
                               0.0))})))

(defn anti-dwell-opts
  "Anti-dwell/settle options from hierarchy/router config and current drive."
  [config ctx]
  (let [drive (or (:anti-dwell-drive config)
                  (:total-drive ctx)
                  (get-in ctx [:drive-features :total-drive])
                  0.0)]
    (ext/anti-dwell-config-opts config drive)))

(defn merge-decision-opts [config ctx grounding base-opts]
  (let [opts (merge base-opts (decision-opts ctx config grounding))
        ad (anti-dwell-opts config ctx)]
    (if ad (merge opts ad) opts)))

(defn- outcome-schema-of [state ctx]
  (or (get-in ctx [:grounding :outcome-schema])
      (get-in state [:levels 0 :outcome-schema])))

(defn- prefs-for [state ctx]
  (let [cfg (:config ctx)
        gcfg (:grounding cfg)
        schema (outcome-schema-of state ctx)
        needs (or (:needs cfg) (:needs-config cfg))
        nv (:next-need-values ctx)]
    (cond
      (:preferences-fn cfg) ((:preferences-fn cfg) ctx)
      (:preferences cfg) (:preferences cfg)
      (and needs schema (seq nv))
      (let [opts (assoc (select-keys gcfg
                                     [:event-utilities :event-preferences
                                      :sojourn-cost-weight])
                        :beta (double (:beta gcfg 1.0)))
            p (grounding/preferences-from-needs
               schema (vec needs) nv opts)]
        (mapv #(Math/log (max 1.0e-12 (double %))) p))
      :else nil)))

(defn- prev-external-id [ctx]
  (let [runtime (:runtime ctx)
        eo (:env-observation ctx)
        state-fn (get-in ctx [:config :grounding :state-fn])]
    (or (:prev-state-id ctx)
        (get-in (:env-result ctx) [:prev-state-id])
        (get-in (:env-result ctx) [:transition :state-id])
        (when state-fn (state-fn ctx))
        (get-in (:env-result ctx) [:transition :state])
        (:state-id eo) (:decision-state eo)
        (:scope-fine-id ctx)
        (:current-id (:grounding runtime)))))

(defn- next-external-id [ctx]
  (let [grounding' (:grounding ctx)
        next-fn (get-in ctx [:config :grounding :next-state-fn])]
    (or (:next-state-id ctx)
        (get-in (:env-result ctx) [:next-state-id])
        (get-in (:env-result ctx) [:transition :next-state-id])
        (when next-fn (next-fn ctx))
        (get-in (:env-result ctx) [:transition :next-state])
        (:current-id grounding')
        (get-in grounding' [:last-grounded :next-state-id])
        (get-in grounding' [:last-grounded :state-id])
        (prev-external-id ctx))))

(defn- step-deltas [ctx]
  (or (:need-deltas (:env-result ctx))
      (:need-deltas ctx)
      {}))

(defn- region-shock-now? [ctx]
  (let [now (:channel-calibration (:regions ctx) {})
        prev (get-in ctx [:runtime :regions :channel-calibration] {})]
    (boolean (some (fn [[k cal]]
                     (and (= :shock (:regime cal))
                          (not= cal (get prev k))))
                   now))))

(defn- shock-flags [ctx]
  (let [er (:env-result ctx)
        eo (:env-observation ctx)]
    {:shock? (boolean (or (true? (:shock? er)) (true? (:shock er))
                          (true? (:shock? eo)) (region-shock-now? ctx)))
     :shock-residual (or (:shock-residual er) (:shock-residual ctx)
                         (:shock-residual eo))
     :drive-residual (or (:drive-residual er) (:drive-residual ctx))
     :critic-residual (or (:critic-residual er) (:critic-residual ctx))
     :td-residual (or (:td-residual er) (:td-residual ctx))}))

(defn- step-signals [ctx]
  (merge
   (select-keys ctx [:drive-residual :critic-residual :td-residual])
   (shock-flags ctx)))

(defn- fresh-observation-id [ctx]
  (or (hmodel/observation-state-id ctx)
      (prev-external-id ctx)))

(defn prepare-episode
  "Prepare a freshly reset hierarchy coordinator for step 0 of a new episode
  before the runtime decision so the first decision sees a top-down prior."
  [state ctx]
  (when state
    (let [fresh (fresh-observation-id ctx)]
      (if (and (get-in state [:episode :just-reset?]) (some? fresh))
        (h/prepare-episode
         state
         {:prev-state-id fresh :next-state-id fresh
          :tick (inc (long (get-in state [:clock :tick] 0)))
          :drive-features (:drive-features ctx)
          :uncertainty
          (double (or (get-in ctx [:env-observation :uncertainty]) 0.0))
          :preferences (prefs-for state
                                  (assoc ctx :next-need-values
                                         (:need-values ctx)))
          :grounding (:grounding ctx)
          :outcome-schema (outcome-schema-of state ctx)})
        state))))

(defn- inference-free-energy [ctx]
  (when (get-in ctx [:config :hierarchical-inference
                     :ablate :free-energy-growth?] true)
    (let [f (get-in ctx [:inference :last-metrics :tree-free-energy])]
      (when (number? f) f))))

(defn step-coordinator [state ctx]
  (let [fe (inference-free-energy ctx)
        sd (merge
            {:prev-state-id (prev-external-id ctx)
             :next-state-id (next-external-id ctx)
             :reward (double (:reward ctx 0.0))
             :need-deltas (step-deltas ctx)
             :events (:events (:env-result ctx))
             :action (:action ctx)
             :drive-features (:drive-features ctx)
             :uncertainty
             (double (or (get-in ctx [:env-observation :uncertainty]) 0.0))
             :damage (double (or (:damage (:env-result ctx)) 0.0))
             :terminal? (boolean (:terminal? ctx))
             :preferences (prefs-for state ctx)
             :grounding (:grounding ctx)
             :outcome-schema (outcome-schema-of state ctx)}
            (step-signals ctx)
            (when (some? fe) {:tree-free-energy fe}))]
    (h/step state sd)))

(defn collab [collab0 opts ecfg]
  (if (enabled-block opts ecfg)
    (assoc collab0
           :hierarchy (fn [state ctx] (step-coordinator state ctx)))
    collab0))

(defn- result-state [x]
  (cond
    (map? x) x
    (and (sequential? x) (= 2 (count x))) (first x)
    :else (throw (ex-info "hierarchy collaborator returned invalid state"
                          {:error :invalid-runtime :result x}))))

(defn run-stage [runtime ctx collab]
  (when-let [state (:hierarchy runtime)]
    (let [h-fn (:hierarchy collab)]
      (when-not (fn? h-fn)
        (throw (ex-info "runtime collaborator missing or not a function"
                        {:error :invalid-runtime :collaborator :hierarchy})))
      (result-state (h-fn state ctx)))))

(defn goal-block-id [level]
  (keyword "goal" (str "level-" (long level))))

(defn goal-block-descriptors [hcfg]
  (let [cfg (hv/check-config (hv/merge-config hcfg))
        width (long (:goal-block-width cfg 64))]
    (vec (for [l (range 0 (inc (long (:max-levels cfg 4))))]
           {:id (goal-block-id l) :kind :bits :width width
            :modality :goal}))))

(defn- descriptor-block-list [descriptor]
  (vec (for [b (sort-by :offset (vals (:blocks descriptor)))]
         {:id (:id b) :kind (or (:kind b) :bits) :width (:width b)
          :modality (or (:modality b) :unspecified)})))

(defn augment-descriptor [descriptor hcfg]
  (if (nil? hcfg)
    descriptor
    (let [existing (set (keys (:blocks descriptor)))
          extra (remove #(contains? existing (:id %))
                        (goal-block-descriptors hcfg))]
      (if (empty? extra)
        descriptor
        (sm/feature-space-descriptor
         (vec (concat (descriptor-block-list descriptor) extra)))))))

(defn- space-end-offset [space]
  (long (or (:offset space)
            (reduce max 0
                    (map #(+ (long (:offset % 0)) (long (:width % 0)))
                         (vals (:blocks space {})))))))

(defn- append-space-blocks [blocks off extra]
  (loop [bs blocks o (long off) xs (seq extra)]
    (if-let [b (first xs)]
      (recur (assoc bs (:id b) (assoc b :offset o))
             (+ o (long (:width b))) (next xs))
      [bs o])))

(defn augment-space [space hcfg]
  (if (or (nil? space) (nil? hcfg))
    space
    (let [existing (:blocks space)
          extra (remove #(contains? existing (:id %))
                        (goal-block-descriptors hcfg))]
      (if (empty? extra)
        space
        (let [[blocks' off'] (append-space-blocks existing
                                                   (space-end-offset space)
                                                   extra)]
          (assoc space :blocks blocks' :offset off' :n off'))))))

(defn effective-layout [opts descriptor space]
  (if-let [hcfg (enabled-block opts (:config opts))]
    (let [cfg (hv/check-config (hv/merge-config hcfg))]
      {:descriptor (augment-descriptor descriptor cfg)
       :space (augment-space space cfg)})
    {:descriptor descriptor :space space}))

(defn widen-habitual [habitual descriptor]
  (if (and habitual descriptor
           (> (long (:n descriptor 0)) (long (:n-inputs habitual 0))))
    (assoc habitual :n-inputs (long (:n descriptor)))
    habitual))

(defn widen-arbiter [arbiter descriptor]
  (cond-> arbiter
    (and arbiter descriptor
         (> (long (:n descriptor 0)) (long (:feature-width arbiter 0))))
    (assoc :feature-width (long (:n descriptor)))))

(defn- goal-level [bid]
  (let [nm (name bid)]
    (when (str/starts-with? nm "level-")
      (parse-long (subs nm 6)))))

(defn goal-block-bits [hierarchy bid width]
  (let [lvl (goal-level bid)
        bits (if (some? lvl)
               (get (:goal-sdrs hierarchy) lvl [])
               [])
        w (long width)]
    (vec (filter #(and (>= (long %) 0) (< (long %) w))
                 (map long bits)))))

(defn active-option-info [hierarchy]
  (let [levels (:levels hierarchy [])
        idx (long (or (:top-level (:active hierarchy)) 0))
        level (get levels idx)
        option (get-in level [:current :option])]
    (when option
      {:level idx :option option
       :target (get-in level [:current :target])
       :basin (get-in level [:current :basin])
       :margin (double (get-in level [:confidence :efe-margin] 0.0))
       :confidence (double (get-in level [:confidence :efe-confidence] 0.0))
       :visits (long (get-in level [:confidence :visits] 0))})))

(defn agenda-concern [{:keys [drive-features runtime]}]
  (when-let [hierarchy (:hierarchy runtime)]
    (when-let [{:keys [level option target margin confidence]}
               (active-option-info hierarchy)]
      (let [residual (double (or (:total-drive drive-features) 0.0))]
        {:id :hierarchy/goal :kind :hierarchy
         :level level :option option :target target
         :goal-block (goal-block-id level)
         :drive (max 0.0 confidence)
         :magnitude (max 0.0 margin residual)
         :confidence confidence :margin margin :residual residual
         :surprise 0.0 :curiosity 0.0 :cost 0.0}))))

(defn- agenda-candidate-wrapper [base]
  (fn [args]
    (let [user (when base (base args))
          hc (agenda-concern args)]
      (cond-> (or user {})
        hc (assoc (:id hc) hc)))))

(defn augment-config [cfg]
  (if (enabled-block cfg (:config cfg))
    (assoc cfg :agenda-candidates-fn
           (agenda-candidate-wrapper (:agenda-candidates-fn cfg)))
    cfg))

(defn attention-salience [hierarchy]
  (if-let [{:keys [level option confidence margin]}
           (active-option-info hierarchy)]
    (let [v (max 0.05 (+ confidence margin))]
      {:hierarchy/goal v
       option v
       (goal-block-id level) v})
    {}))

(defn- apical-bits [hierarchy apical-size]
  (let [w (max 0 (long apical-size))]
    (if (pos? w)
      (let [reg (:goal-ids hierarchy {})]
        (vec (sort (distinct
                    (mapcat (fn [[lvl bits]]
                              (goals/level-apical-bits reg lvl bits w))
                            (:goal-sdrs hierarchy {}))))))
      [])))

(defn efference-apical-input [tm-state ctx]
  (long-array
   (if-let [hierarchy (:hierarchy ctx)]
     (apical-bits hierarchy
                  (get-in tm-state [:params :apical-input-size] 0))
     [])))

(defn- habitual-summary [state]
  (let [dec (:decision state)
        sel (:selection dec)
        prop (or (:habitual-proposal dec) (:habitual dec))
        confidence (double (or (get-in sel [:weights :habitual]) 0.0))]
    {:habitual-step (long (get-in state [:habitual :step] 0))
     :habitual-confidence confidence
     :habitual-proposal (when (map? prop)
                          (select-keys prop [:action :greedy-action :scores]))
     :habitual-weight confidence
     :planning-uncertainty (:planning-uncertainty sel)
     :planning-mode (:planning-mode sel)}))

(defn attach-telemetry [tel state]
  (if-let [h (:hierarchy state)]
    (let [habit (habitual-summary state)
          htel (merge (htelemetry/telemetry-summary h) habit
                      {:habitual {:confidence (:habitual-confidence habit)
                                  :proposal (:habitual-proposal habit)
                                  :step (:habitual-step habit)
                                  :weight (:habitual-weight habit)
                                  :planning-uncertainty
                                  (:planning-uncertainty habit)
                                  :planning-mode (:planning-mode habit)}})]
      (-> tel
          (assoc :hierarchy htel)
          (assoc :habitual-confidence (:habitual-confidence habit)
                 :habitual-proposal (:habitual-proposal habit))))
    tel))

(defn hierarchical?
  [config]
  (= :hierarchical (:inference-mode config)))

(def observation-state-id hmodel/observation-state-id)

(defn validate-inference-mode [config]
  (hinf/inference-mode config))

(defn make-inference-state
  [{:keys [config space grounding regions beliefs hierarchy]}]
  (when (hierarchical? config)
    (hinf/make-state
     {:runtime-config config
      :action-model (or (:action-model regions)
                        (get-in beliefs [:action-model]))
      :width (:n space) :registry (:registry grounding)
      :hierarchy hierarchy})))

(defn attach-inference
  "Run the hierarchical-inference observation update before the decision and
  attach the updated state/decision overrides to ctx."
  [ctx runtime config]
  (if-not (hierarchical? config)
    ctx
    (let [res (when (:inference runtime)
                (hinf/step (:inference runtime) ctx))]
      (cond-> (assoc ctx :inference (or (:state res) (:inference runtime)))
        res (assoc :inference-decision (:decision res))))))

(defn finalize-inference [inf env-result terminal? config]
  (when (and (hierarchical? config) inf)
    (hinf/post-step inf env-result terminal?)))

(defn- sample-combine-mode? [combine-cfg]
  (or (= :sample (:selection-mode combine-cfg))
      (= :sample (:action-selection-mode combine-cfg))
      (true? (:sample-action? combine-cfg))))

(defn decision-combine-config [config ctx]
  (let [combine-cfg (if (hierarchical? config)
                      (hinf/combine-config config (:inference ctx))
                      (:combine config))]
    (if (sample-combine-mode? combine-cfg)
      (assoc combine-cfg :rng-state
             (long (or (get-in ctx [:decision :action-rng-state])
                       (:rng-state combine-cfg) (:seed combine-cfg) 42)))
      combine-cfg)))

(defn- resolved [sym]
  (requiring-resolve sym))

(defn- precision-efe-opts [config ctx opts]
  (if (:precision-gain? config)
    ((resolved 'holon.sensorimotor.precision-attention/efe-opts)
     config ctx opts)
    opts))

(defn- hierarchical-efe-opts [config ctx base-opts]
  (let [d (:inference-decision ctx)
        sp (:state-prior d)
        ad (anti-dwell-opts config ctx)]
    (cond-> (merge base-opts ad)
      (seq sp)
      (assoc :state-prior sp
             :state-prior-precision
             (double (or (:state-prior-precision d) 0.0))))))

(defn decision-efe-opts [config ctx grounding base-opts]
  (if (hierarchical? config)
    (hierarchical-efe-opts config ctx base-opts)
    (precision-efe-opts
     config ctx
     (merge-decision-opts config ctx grounding base-opts))))

(defn- refined-policy [action-space config ctx res]
  (let [combine0 (hinf/combine-config config (:inference ctx))
        tm? (get-in res [:extra-proposals :tm-motor])
        combine (cond-> combine0
                  tm? (assoc-in [:log-extra-weights :tm-motor]
                                (double (or (:tm-motor-weight config) 0.1))))
        props {:efe (:efe res) :habitual-proposal (:habitual res)
               :arbiter (:arbiter-proposal res)
               :skill (:skill-proposal res)
               :extra-proposals (:extra-proposals res)
               :combine combine :action-space action-space
               :prior-var (double (or (get-in ctx [:arbiter :prior-var])
                                      (get-in config [:arbiter :prior-var])
                                      0.01))
               :habitual-step (long (or (get-in res [:habitual-state :step])
                                        (get-in ctx [:habitual :step]) 0))
               :planning-uncertainty
               (double (or (:uncertainty (:efe res)) 0.0))}]
    (inference-policy/policy-posterior props)))

(defn refine-decision [action-space config ctx res]
  (if-not (hierarchical? config)
    res
    (let [sel (refined-policy action-space config ctx res)]
      (assoc res :selection sel :action (:action sel)
             :action-vector (or (:action-vector sel) (:action-vector res))
             :action-sdr (or (:action-sdr sel) (:action-sdr res))))))

(defn- attention-inference-extra [config ctx]
  (cond
    (hierarchical? config)
    (when (:inference ctx)
      (hinf/attention-maps (:inference ctx) ctx))
    (:precision-salience? config)
    ((resolved 'holon.sensorimotor.precision-attention/attention-opts)
     config ctx)))

(defn- attention-base-salience
  [{:keys [config ctx env-result reward salience]}]
  (let [hier? (hierarchical? config)]
    (merge salience
           (cond-> {:reward (Math/abs reward)}
             (number? (:prediction-error env-result))
             (assoc :surprise
                    (Math/abs (double (:prediction-error env-result)))))
           (when-not hier?
             (attention-salience (:hierarchy ctx))))))

(defn attention-opts
  [{:keys [config ctx env-result reward credited curiosity? outcome-goals
           salience novelty]}]
  (let [base {:salience (attention-base-salience
                         {:config config :ctx ctx :env-result env-result
                          :reward reward :salience salience})
              :novelty (assoc novelty :action
                              (if curiosity?
                                (double (or (:raw-novelty ctx) 0.0))
                                1.0))
              :drives (:drives ctx {})
              :outcome-goals outcome-goals
              :reward credited}]
    (merge base (attention-inference-extra config ctx))))

(defn learning-gain [config ctx]
  (let [inf (:inference ctx)
        precision? (:precision-gain? config)]
    (if (hierarchical? config)
      (if (and precision? inf) (hinf/gain-factor inf) 1.0)
      (if precision?
        ((resolved 'holon.sensorimotor.precision-attention/gain-factor)
         config ctx)
        1.0))))

(defn telemetry-extras
  "Inference telemetry block and (in hierarchical mode) top-level policy
  complexity merged into runtime telemetry."
  [state]
  (let [sel (get-in state [:decision :selection])
        inf (:inference state)
        base (cond-> {}
               (and inf (:policy-complexity sel))
               (assoc :policy-complexity (double (:policy-complexity sel))))]
    (if inf
      (assoc base :inference
             (hinf/telemetry-summary inf (:policy-complexity sel)))
      base)))
