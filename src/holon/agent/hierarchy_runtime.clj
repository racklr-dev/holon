(ns holon.agent.hierarchy-runtime
  "Runtime integration helpers for the opt-in hierarchy stage: config block
  creation, EFE top-down merge opts, hierarchy step-data projection and
  derived telemetry attachment."
  (:require [holon.agent.grounding :as grounding]
            [holon.agent.hierarchy :as h]
            [holon.agent.hierarchy-telemetry :as htelemetry]
            [holon.agent.hierarchy-validation :as hv]))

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

(defn decision-opts [ctx config grounding]
  (when-let [state (:hierarchy ctx)]
    (h/top-down-efe-opts
     state
     {:config config
      :grounding grounding
      :drive-features (:drive-features ctx)
      :uncertainty (double (or (get-in ctx [:env-observation :uncertainty])
                               0.0))})))

(defn merge-decision-opts [config ctx grounding base-opts]
  (merge base-opts (decision-opts ctx config grounding)))

(defn- prefs-for [ctx]
  (let [cfg (:config ctx)
        gcfg (:grounding cfg)
        schema (get-in ctx [:grounding :outcome-schema])
        needs (or (:needs cfg) (:needs-config cfg))
        nv (:next-need-values ctx)]
    (cond
      (:preferences-fn cfg) ((:preferences-fn cfg) ctx)
      (:preferences cfg) (:preferences cfg)
      (and needs schema (seq nv))
      (let [p (grounding/preferences-from-needs
               schema (vec needs) nv
               (double (:beta gcfg 1.0)))]
        (mapv #(Math/log (max 1.0e-12 (double %))) p))
      :else nil)))

(defn- prev-external-id [ctx]
  (let [runtime (:runtime ctx)
        eo (:env-observation ctx)
        state-fn (get-in ctx [:config :grounding :state-fn])]
    (or (get-in (:env-result ctx) [:transition :state-id])
        (when state-fn (state-fn ctx))
        (get-in (:env-result ctx) [:transition :state])
        (:current-id (:grounding runtime))
        (:state-id eo) (:decision-state eo))))

(defn- next-external-id [ctx]
  (let [grounding' (:grounding ctx)
        next-fn (get-in ctx [:config :grounding :next-state-fn])]
    (or (get-in (:env-result ctx) [:transition :next-state-id])
        (when next-fn (next-fn ctx))
        (get-in (:env-result ctx) [:transition :next-state])
        (:current-id grounding')
        (prev-external-id ctx))))

(defn- step-deltas [ctx]
  (or (:need-deltas (:env-result ctx))
      (:need-deltas ctx)
      {}))

(defn- region-shock-now? [ctx]
  (let [now (set (:action-model-shock-regions (:regions ctx)))
        prev (set (get-in ctx [:runtime :regions :action-model-shock-regions]))]
    (boolean (seq (remove prev now)))))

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

(defn step-coordinator [state ctx]
  (let [sd (merge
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
             :preferences (prefs-for ctx)
             :grounding (:grounding ctx)
             :outcome-schema (get-in ctx [:grounding :outcome-schema])}
            (step-signals ctx))]
    (h/step state sd)))

(defn collab [collab0 opts ecfg]
  (if-let [hcfg (enabled-block opts ecfg)]
    (assoc collab0 :hierarchy
           (fn [state ctx] (step-coordinator state ctx)))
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

(defn attach-telemetry [tel state]
  (if-let [h (:hierarchy state)]
    (assoc tel :hierarchy (htelemetry/telemetry-summary h))
    tel))
