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
  (:require [holon.agent.attention :as attention]
            [holon.agent.credit :as credit]
            [holon.agent.decision :as decision]
            [holon.agent.habitual :as habitual]
            [holon.arrays :as arrays]
            [holon.columns.spatial-pooler :as sp]
            [holon.columns.temporal-memory :as tm]
            [holon.region.decision :as region-decision]
            [holon.region.state :as rst]
            [holon.scope.runtime :as srt]
            [holon.sdr :as sdr]
            [holon.sensorimotor :as sm]
            [holon.sensory :as sensory]))

(set! *unchecked-math* true)

(def runtime-schema-version 1)

(defn- fail! [msg data]
  (throw (ex-info msg (merge {:error :invalid-runtime} data))))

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

(defn- encode-observation [raw aspace prev-action needs drives attention]
  (-> (sm/encode-observation raw
                            {:action-space aspace
                             :previous-action prev-action
                             :needs (or needs {})
                             :drives (or drives {})
                             :attention (or attention {:focus []})})
      (sm/validate-observation)))

;; --- standard collaborators -------------------------------------------------

(defn- default-htm-bits [htm width]
  (vec (take (long width)
             (sort (distinct
                    (concat (seq (when (map? htm) (:active-cells htm)))
                            (seq (when (map? htm) (:winner-cells htm)))))))))

(defn- default-region-bits [regions width]
  (vec (for [[i rid] (map-indexed vector (sort-by pr-str (keys (:regions regions {}))))
             :let [h (get-in regions [:regions rid :decision-head])]
             :when (and (< (long i) (long width))
                        (pos? (long (:visits h 0))))]
         (long i))))

(defn- default-drive-bits [drives width]
  (vec (for [[i [k v]] (map-indexed vector (sort-by (comp pr-str key) drives))
             :when (and (< (long i) (long width))
                        (> (double v) 0.5))]
         (long i))))

(def ^:private region-modality (keyword "region"))

(defn standard-joint-sdr
  "Default joint SDR over the shared descriptor blocks. Supports :htm (TM
  active/winner cells), region modality (regions with decision visits), :drive
  (drives above 0.5) by block id or modality, plus optional
  :joint-block-fns config overrides keyed by block id."
  [descriptor config ctx]
  (let [block-fns (:joint-block-fns config)
        blocks (into {}
                     (for [[bid b] (:blocks descriptor)
                           :let [mod (:modality b) width (long (:width b))]
                           :let [bits (cond
                                        (contains? block-fns bid) ((get block-fns bid) ctx)
                                        (= :htm mod) (default-htm-bits (:htm ctx) width)
                                        (or (= region-modality mod) (= :regions mod))
                                        (default-region-bits (:regions ctx) width)
                                        (= :drive mod) (default-drive-bits (:drives ctx) width)
                                        (= :sensory mod) (vec (take width (:features ctx)))
                                        :else [])]]
                       [bid bits]))]
    (habitual/joint-sdr descriptor blocks)))

(defn- default-region-event [config ctx]
  (let [event (or (:regions-event-fn config)
                  (fn [ctx]
                    (cond-> {:channels (or (:channels (:env-observation ctx)) {})}
                      (some? (:regions-entity-fn config))
                      (assoc :observations
                             [{:entity-id ((:regions-entity-fn config) ctx)
                               :features (vec (:features ctx))
                               :value 1.0}]))))
        base (event ctx)
        _ (when-not (map? base)
            (fail! "region-event-fn must return a map" {:event base}))
        tr (:last-transition ctx)
        valid-transition? (and (map? tr)
                               (every? #(contains? tr %)
                                       [:action :state :next-state :outcome]))]
    (cond-> base
      valid-transition?
      (assoc :action-transition (select-keys tr [:action :state :next-state :outcome]))
      (and (map? tr) (contains? tr :action))
      (assoc :actions {:option (:action tr) :reward (:reward tr 0.0)}))))

(defn- standard-regions [regions ctx]
  (let [ev (default-region-event (:config ctx) ctx)]
    (if (empty? ev)
      regions
      (rst/commit regions ev))))

(defn- standard-decision [action-space descriptor config ctx]
  (let [model (or (:action-model (:regions ctx))
                  (get-in ctx [:beliefs :action-model]))]
    (when-not model
      (fail! "standard decision needs a regions action-model" {}))
    (let [phi ((or (:joint-features config)
                   (fn [ctx] (standard-joint-sdr descriptor config ctx)))
               ctx)
          prefs (if-let [f (:preferences-fn config)]
                  (f ctx)
                  (:preferences config))
          state (if-let [f (:decision-state-fn config)]
                  (f ctx)
                  (or (:decision-state (:env-observation ctx)) 0))
          opts (merge (:efe-opts config)
                      {:state state
                       :preferences prefs
                       :action-space action-space})
          A (long (:actions model))
          candidates (range A)
          arb-features (into {} (map (fn [a] [(long a) phi]) candidates))
          res (decision/decide
               {:head (get-in ctx [:decision :head])
                :action-model model
                :efe-opts opts
                :t (:step ctx)
                :habitual (:habitual ctx)
                :phi phi
                :arbiter (:arbiter ctx)
                :arbiter-features arb-features
                :combine (:combine config)})]
      {:head (:head res)
       :selection (:selection res)
       :efe (:efe res)
       :action (:action res)
       :action-vector (:action-vector res)
       :action-sdr (:action-sdr res)
       :habitual-proposal (:habitual res)
       :arbiter-proposal (:arbiter-proposal res)
       :phi phi
       :arbiter (:arbiter res)})))

(defn- standard-learn [config ctx]
  (let [{:keys [env-result action phi]} ctx
        reward (double (or (:reward env-result) 0.0))
        done? (boolean (:terminal? env-result))
        next-phi (if-let [f (:next-phi-fn config)]
                   (f ctx)
                   (or (:next-phi env-result) []))
        hab' (habitual/learn (:habitual ctx) phi action reward next-phi done?)
        signals (or (:signals env-result)
                    {:drive-reduction (double (or (:drive-reduction env-result) 0.0))
                     :env-reward reward
                     :feedback (double (or (:feedback env-result) 0.0))})
        [credit' credited] (credit/compose (:credit ctx) signals)
        attn-opts (if-let [f (:attention-input-fn config)]
                    (f (assoc ctx :credited-reward credited))
                    {:salience {:reward (Math/abs reward)}
                     :novelty {:action 1.0}
                     :drives (:drives ctx {})
                     :outcome-goals (or (:outcome-goals env-result) {})
                     :reward credited})
        [attn' _] (attention/cycle (:attention ctx) attn-opts)]
    {:habitual hab'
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
               (tm/compute-action
                tm-state
                {:active-columns (or (:spatial-columns ctx) (:features ctx))
                 :apical-input (long-array 0)
                 :action-sdr (when-let [pa (:prev-action ctx)]
                               (sm/encode-action-sdr action-space pa))
                 :learn? learn?})))
      (active? :scope)
      (assoc :scope
             (fn [rt ctx]
               (let [bits (sdr/sdr (or (:spatial-columns ctx) (:features ctx)))
                     y (if-let [f (:scope-observation-fn config)]
                         (f ctx)
                         (double-array [(double (or (:last-reward ctx) 0.0))]))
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
      (assoc :learn (fn [ctx] (standard-learn config ctx))))))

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
    {:source :state-snapshot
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
     :terminal? (boolean (:terminal? state))}))

(defn telemetry
  "Derive telemetry fresh from the current runtime state snapshot; applies an
  optional :telemetry collaborator override (fn [state base] -> map)."
  [runtime]
  (let [collab (::collaborators runtime {})
        base (derive-telemetry runtime)]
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
     :regions-event-fn :scope-observation-fn :joint-features etc)
  :collaborators optional stage collaborator overrides merged over
     standard-collaborators."
  [opts]
  (when-not (map? opts)
    (fail! "make-runtime expects an options map" {:opts opts}))
  (let [aspace (:action-space opts)
        space (:feature-space opts)
        descriptor (:descriptor opts)
        env-spec (:env opts)
        env0 (clone-state (env-initial env-spec))
        initial (or (:initial opts) {})
        cfg (or (:config opts) {})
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
        collab (merge collab0 (or (:collaborators opts) {}))
        regions0 (clone-state (or (:regions initial)
                                  (fail! "runtime :initial needs :regions" {})))
        beliefs0 (clone-state (or (:beliefs initial)
                                  (if-let [am (:action-model regions0)]
                                    {:action-model am}
                                    {})))
        decision0 (clone-state (or (:decision initial)
                                   {:head (region-decision/make-head)
                                    :selection nil :efe nil :action nil}))
        state0 {:schema-version sm/state-schema-version
                :step (long (or (:step initial) 0))
                :observation obs0
                :htm (clone-state (or (:htm initial)
                                      (fail! "runtime :initial needs :htm" {})))
                :regions regions0
                :beliefs beliefs0
                :decision decision0
                :habitual (clone-state (or (:habitual initial)
                                           (fail! "runtime :initial needs :habitual" {})))
                :attention (clone-state (or (:attention initial)
                                            (attention/make-attention [])))
                :credit (clone-state (or (:credit initial) (credit/make-credit {})))
                :telemetry {}
                :pipeline pipeline
                :spatial-pooler (clone-state (or (:spatial-pooler initial)
                                                 (fail! "runtime :initial needs :spatial-pooler" {})))
                :scope (clone-state (or (:scope initial)
                                        (fail! "runtime :initial needs :scope" {})))
                :arbiter (clone-state (:arbiter initial))
                :env env0
                :needs (or (:needs obs-spec) {})
                :drives (or (:drives obs-spec) {})
                :prev-action nil
                :last-reward (double (or (:last-reward initial) 0.0))
                :last-outcome nil
                :pending-transition nil
                :terminal? false
                :stage-info {}}
        s0 (assoc state0 :telemetry (derive-telemetry state0))
        rt (attach-internals s0 opts collab)]
    (sm/validate-state (dissoc rt ::config ::collaborators))
    (assoc rt :telemetry (telemetry rt))))

(defn snapshot
  "Whole-loop deterministic snapshot: deep-copies adapters/env/HTM/SP/scope/
  region/belief/decision/habitual/arbiter/attention/credit state and RNGs;
  immutable config/callback specs are shared."
  [runtime]
  (let [cfg (::config runtime)
        collab (::collaborators runtime)
        state (sm/snapshot-state (dissoc runtime ::config ::collaborators))]
    (assoc state ::config cfg ::collaborators collab)))

(defn restore
  "Restore an independent runtime from snapshot output."
  [snapshot]
  (let [cfg (::config snapshot)
        collab (::collaborators snapshot)
        state (sm/restore-state (dissoc snapshot ::config ::collaborators))]
    (assoc state ::config cfg ::collaborators collab)))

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
  (sm/validate-state (dissoc runtime ::config ::collaborators))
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
        needs (or (:needs env-obs) (:needs runtime) {})
        drives (or (:drives env-obs) (:drives runtime) {})
        focus (vec (or (get-in runtime [:attention :prev-focus]) []))
        sm-obs (encode-observation raw aspace (:prev-action runtime)
                                   needs drives {:focus focus})
        features (sensory/observation->features (:sensory sm-obs) space)
        ctx0 {:step step-no :config cfg :runtime runtime :env env0
              :env-observation env-obs :observation sm-obs
              :sensory-observation (:sensory sm-obs)
              :features features :needs needs :drives drives
              :prev-action (:prev-action runtime)
              :last-reward (double (or (:last-reward runtime) 0.0))
              :last-transition (:pending-transition runtime)
              :regions (:regions runtime)
              :beliefs (:beliefs runtime)
              :htm (:htm runtime)
              :decision (:decision runtime)
              :habitual (:habitual runtime)
              :attention (:attention runtime)
              :credit (:credit runtime)
              :arbiter (:arbiter runtime)}
        sp-fn (require-collab collab :spatial-pooler)
        [sp' sp-info] (stage-result (sp-fn (:spatial-pooler runtime) ctx0))
        spatial-cols (or (:active-columns sp-info) features)
        ctx1 (assoc ctx0 :spatial-pooler sp'
                    :spatial-columns spatial-cols
                    :stage-info {:spatial-pooler sp-info})
        tm-fn (require-collab collab :temporal-memory)
        tm' (result-state (tm-fn (:htm runtime) ctx1))
        ctx2 (assoc ctx1 :htm tm')
        scope-fn (require-collab collab :scope)
        [scope' scope-info] (stage-result (scope-fn (:scope runtime) ctx2))
        ctx3 (assoc ctx2 :scope scope'
                    :stage-info (assoc (:stage-info ctx2) :scope scope-info))
        regions-fn (require-collab collab :regions)
        regions' (result-state (regions-fn (:regions runtime) ctx3))
        beliefs' (if-let [am (:action-model regions')]
                   (assoc (:beliefs runtime) :action-model am)
                   (:beliefs runtime))
        ctx4 (assoc ctx3 :regions regions' :beliefs beliefs')
        dec-fn (require-collab collab :decision)
        dec-res (dec-fn ctx4)
        _ (when-not (map? dec-res)
            (fail! "decision collaborator must return a map" {:result dec-res}))
        action (or (:action dec-res) (get-in dec-res [:decision :action]))
        _ (when-not (some? action)
            (fail! "decision collaborator did not return an :action"
                   {:result (dissoc dec-res :selection :efe :head)}))
        raw-actions (or (:action-vector dec-res)
                        (if (map? action) action
                            (if (sequential? action) action [action])))
        action-vector (sm/action-vector aspace raw-actions)
        action-sdr (sm/encode-action-sdr aspace action-vector)
        action-id (if (integer? action) (long action)
                      (let [gs (:groups aspace)]
                        (if (= 1 (count gs)) (long (first action-vector))
                            action)))
        decision' (merge (:decision runtime)
                         (if-let [d (:decision dec-res)] d {})
                         (select-keys dec-res
                                      [:head :selection :efe :habitual-proposal
                                       :arbiter-proposal :phi])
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
        ctx5 (assoc ctx4
                    :action action-id
                    :action-vector action-vector
                    :action-sdr action-sdr
                    :phi (:phi decision')
                    :env-result env-result
                    :reward reward
                    :outcome (:outcome env-result)
                    :terminal? terminal?
                    :next-env env'
                    :pipeline pipe'
                    :observation sm-obs)
        learn-fn (require-collab collab :learn)
        learn-res (learn-fn ctx5)
        _ (when-not (map? learn-res)
            (fail! "learn collaborator must return a map" {:result learn-res}))
        habitual' (if (contains? learn-res :habitual)
                    (:habitual learn-res)
                    (if (contains? dec-res :habitual-state)
                      (:habitual-state dec-res)
                      (:habitual runtime)))
        attention' (if (contains? learn-res :attention)
                     (:attention learn-res) (:attention runtime))
        credit' (if (contains? learn-res :credit)
                  (:credit learn-res) (:credit runtime))
        needs' (or (:needs env-result) needs)
        drives' (or (:drives env-result) drives)
        state1 (assoc runtime
                      :step (inc step-no)
                      :observation sm-obs
                      :pipeline pipe'
                      :spatial-pooler sp'
                      :htm tm'
                      :scope scope'
                      :regions regions'
                      :beliefs (if (contains? dec-res :beliefs)
                                 (:beliefs dec-res) beliefs')
                      :decision decision'
                      :habitual habitual'
                      :attention attention'
                      :credit credit'
                      :arbiter arbiter'
                      :env env'
                      :needs needs'
                      :drives drives'
                      :prev-action action-vector
                      :last-reward reward
                      :last-outcome (:outcome env-result)
                      :pending-transition (:transition env-result)
                      :terminal? terminal?
                      :stage-info (assoc (:stage-info ctx3)
                                         :decision (select-keys dec-res [:phi])
                                         :learn (select-keys learn-res [:credit-reward])))]
    (sm/validate-state (dissoc state1 ::config ::collaborators))
    (let [state1 (assoc state1 :telemetry {})
          tel (telemetry state1)
          state2 (assoc state1 :telemetry tel)]
      (sm/validate-state (dissoc state2 ::config ::collaborators))
      state2)))

(defn advance
  "Advance the runtime by `n` closed-loop steps."
  [runtime n]
  (when-not (and (integer? n) (not (neg? (long n))))
    (fail! "advance n must be a non-negative integer" {:n n}))
  (loop [rt runtime i (long n)]
    (if (zero? i) rt (recur (step rt) (dec i)))))
