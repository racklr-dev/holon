(ns holon.agent.loop
  "Generic online experience loop wiring an Env to the agent layers:
  optional ECAN attention focus -> sparse feature vector -> per-group policy
  -> environment step -> goal drive-reduction + environment reward + teacher
  feedback through credit -> TD critic delta -> policy/critic update, with
  needs, modulators and attention state carried between steps. Agent modules
  are opt-in; defaults leave out attention and goals."
  (:require [holon.agent.attention :as attention]
            [holon.agent.credit :as credit]
            [holon.agent.env :as env]
            [holon.agent.goals :as goals]
            [holon.agent.modulators :as modulators]
            [holon.agent.policy :as policy]
            [holon.agent.q :as q]
            [holon.agent.value :as value]
            [holon.rng :as rng]
            [holon.sdr :as sdr]))

(set! *unchecked-math* true)

(defn- item-salience [obs]
  (into {} (for [[id item] (:items obs)]
             [id (double (:salience item 0.0))])))

(defn- item-novelty [obs]
  (into {} (for [[id item] (:items obs)]
             [id (double (:novelty item 1.0))])))

(defn- validate-feature-indices
  "Validate feature `indices` against the agent's feature width, then return a
  sorted, deduplicated long-array. Rejects negative, out-of-bounds and
  non-integer indices before they reach native policy/critic kernels."
  ^longs [agent indices]
  (let [n (long (or (:n-inputs agent)
                    (:n-inputs (:policy agent))
                    (:n (:critic agent))
                    (get-in agent [:q-actor :n-inputs])))]
    (when-not (pos? n)
      (throw (ex-info "agent n-inputs must be positive" {:n-inputs n})))
    (let [xs (mapv (fn [idx]
                     (when-not (integer? idx)
                       (throw (ex-info "feature index must be an integer"
                                       {:index idx :n-inputs n})))
                     (let [v (long idx)]
                       (when (or (< v 0) (>= v n))
                         (throw (ex-info "feature index out of bounds"
                                         {:index v :n-inputs n})))
                       v))
                   (vec (or indices [])))]
      (sdr/sdr xs))))

(defn- invoke-feature-fn
  "Call a custom feature-fn. Preferred signature is [agent obs focus] so
  custom encoders see the cycle focus; legacy 2-arity [agent obs] functions
  are still supported. The agent passed in also carries :focus."
  [ffn agent obs focus]
  (let [agent (assoc agent :focus focus)]
    (try
      (ffn agent obs focus)
      (catch clojure.lang.ArityException e
        (try
          (ffn agent obs)
          (catch clojure.lang.ArityException _
            (throw e)))))))

(defn encode-phi
  "Sparse feature vector for an observation. With attention enabled and a
  non-empty focus, only focused item codes are encoded; without attention
  all item codes (or :features) are encoded. A custom :feature-fn is called
  with [agent obs focus] (legacy [agent obs] is also accepted; agent carries
  :focus), so encoders can honor the attention focus. Indices from
  :feature-fn or :features are validated against :n-inputs and
  sorted/deduplicated before entering native policy/critic kernels."
  [agent obs focus]
  (let [raw (if-let [ffn (:feature-fn agent)]
              (invoke-feature-fn ffn agent obs focus)
              (cond
                (and (:attention agent) (seq focus))
                (mapcat (fn [id] (or (get-in obs [:items id :code]) [])) focus)

                (seq (:items obs))
                (mapcat (fn [[_ it]] (or (:code it) [])) (:items obs))

                :else
                (:features obs)))]
    (validate-feature-indices agent raw)))

(defn make-agent
  "Build an agent over `env-instance` (a holon.agent.env/Env).
  Options:
    :groups        policy groups (default one :act group with 3 actions)
    :n-inputs      feature-space width
    :policy        policy options
    :critic        critic options (:alpha :gamma; default gamma 0.95)
    :credit        credit options
    :needs         vector of need specs (default [])
    :goal-exponent m in total drive D(H) (default 2)
    :attention     attention options map or nil (opt-in)
    :advantage-baseline optional {:window 101} R1 median TD-error baseline
                   subtracted from the policy update only (opt-in; default off;
                   forwarded to policy/make-policy)
    :feature-fn    (fn [agent obs focus] bits) override feature encoding
                   (legacy 2-arity (fn [agent obs]) is also accepted; agent
                   passed to it includes :focus)
    :modulators    initial modulator overrides
    :seed          RNG seed for policy sampling
    :values        initial homeostatic values map."
  [env-instance {:keys [groups n-inputs policy critic credit needs goal-exponent
                        attention advantage-baseline advantage-scale feature-fn
                        modulators seed values]
                 :or {groups [{:id :act :actions 3}]
                      n-inputs 64
                      policy {}
                      critic {}
                      credit {}
                      needs []
                      goal-exponent 2.0
                      seed 42
                      values {}}}]
  (let [policy-opts (cond-> (merge {:eta 0.08 :lambda 0.8 :gamma 0.95 :tau 1.0}
                                   policy)
                     (some? advantage-baseline)
                     (assoc :advantage-baseline advantage-baseline)
                     (some? advantage-scale)
                     (assoc :advantage-scale advantage-scale))
        critic-opts (merge {:alpha 0.1 :gamma 0.95} critic)
        obs (env/reset-env env-instance)
        initial-values (merge values (:need-values obs {}))
        attn (when attention (attention/make-attention [] attention))
        q-opts (cond-> policy-opts
                 (and (not (contains? policy-opts :rng-seed))
                      (not (contains? policy-opts :seed)))
                 (assoc :rng-seed seed))
        q-actor (when (:q-actor policy-opts)
                  (q/make-q-actor groups n-inputs q-opts))]
    (cond-> {:env env-instance
     :obs obs
     :n-inputs (long n-inputs)
     :policy (policy/make-policy groups n-inputs policy-opts)
     :critic (value/make-critic n-inputs critic-opts)
     :credit (credit/make-credit credit)
     :needs (vec needs)
     :goal-exponent (double goal-exponent)
     :values initial-values
     :initial-values initial-values
     :mods (modulators/make-modulators (or modulators {}))
     :modulators? (some? modulators)
     :base-tau (double (:tau policy-opts))
     :base-eta (double (:eta policy-opts))
     :base-attention-budget (long (or (:budget attn) 0))
     :attention attn
     :feature-fn feature-fn
     :rng (rng/make-rng seed)
     :step 0
     :last-reward 0.0
     :last-outcome-goals {}
     :feedback 0.0
     :episode-reward 0.0
     :total-reward 0.0}
      q-actor (assoc :q-actor q-actor))))

(defn reinforce!
  "Inject teacher feedback valence for the next step (three-factor credit)."
  [agent ^double valence]
  (assoc agent :feedback valence))

(defn- effective-attention-budget [base-budget modulated? mods]
  (if (pos? base-budget)
    (let [budget-mod (if modulated?
                       (max 0.1 (- 1.0 (double (:emo_selection_threshold mods 0.0))))
                       1.0)]
      (max 1 (long (Math/round (* (double base-budget) budget-mod)))))
    base-budget))

(defn- cycle-attention
  [attn obs drives reward outcome-goals eff-budget modulated? base-budget]
  (let [a (if modulated? (assoc attn :budget eff-budget) attn)
        [a' info] (attention/cycle
                   a {:salience (item-salience obs)
                      :novelty (item-novelty obs)
                      :drives drives
                      :reward (double reward)
                      :outcome-goals outcome-goals})
        a' (if (pos? base-budget) (assoc a' :budget base-budget) a')]
    [a' (:focus info)]))

(defn step!
  "Advance the agent one environment step. Returns [agent' info] where info
  has :actions :reward :env-reward :goal-reward :feedback :done? :focus :phi
  and, with diagnostics enabled (1-arity/default), per-decision diagnostics:
  :delta (critic TD error before update), :v-s (V(s) before update), :v-s2
  (bootstrap V(s') before update; 0 when terminal), :advantage (policy
  update signal; = delta unless R1), :credit-state {:raw :ema :scale
  [:loc :dev]} and :group-stats per policy group {:trace-norm :update-norm}.
  The diagnostics are info-only: the 2-arity with `diagnostics?` false omits
  them and leaves agent state/learning bit-identical."
  ([agent] (step! agent true))
  ([agent diagnostics?]
  (let [obs (:obs agent)
        needs (:needs agent)
        values-before (merge (:values agent) (:need-values obs {}))
        drives (if (seq needs) (goals/drives needs values-before) {})
        mods-before (or (:mods agent) (modulators/make-modulators {}))
        modulated? (boolean (:modulators? agent))
        pol0 (:policy agent)
        q-state (:q-actor agent)
        base-tau (if (:tau-schedule pol0)
                   (double (policy/effective-tau pol0
                                                 (inc (long (:step pol0)))))
                   (double (or (:base-tau agent) (:tau pol0 1.0))))
        base-eta (double (or (:base-eta agent) (:eta (:policy agent) 0.08)))
        tau-mod (if modulated?
                  (max 0.25 (min 3.0
                    (* (max 0.25 (min 2.0 (double (:emo_resolution mods-before 1.0))))
                       (+ 1.0 (* 0.5 (max 0.0 (double (:emo_activation mods-before 0.0))))))))
                  1.0)
        eta-mod (if modulated?
                  (max 0.25 (min 2.0 (* 2.0 (double (:emo_competence mods-before 0.5)))))
                  1.0)
        eff-tau (* base-tau (max 0.1 tau-mod))
        eff-eta (* base-eta eta-mod)
        base-budget (long (or (:base-attention-budget agent)
                              (:budget (:attention agent) 0)))
        eff-budget (effective-attention-budget base-budget modulated? mods-before)
        [attn focus]
        (if-let [a (:attention agent)]
          (cycle-attention a obs drives (double (:last-reward agent))
                           (:last-outcome-goals agent)
                           eff-budget modulated? base-budget)
          [nil nil])
        attn-agent (assoc agent :attention attn)
        phi (encode-phi attn-agent obs focus)
        schedule (:tau-schedule pol0)
        pol-for-step (cond-> (assoc pol0 :tau eff-tau :eta eff-eta)
                       schedule (dissoc :tau-schedule))
        [pol' out q'] (if q-state
                        (let [[q-new acts] (q/act q-state phi)
                              probs (q/action-probabilities q-state phi)]
                          [pol0 {:actions acts :probs probs :logits []} q-new])
                        (let [[pol-new out] (policy/act! pol-for-step phi (:rng agent))
                              pol-new (if schedule
                                        (assoc pol-new :tau-schedule schedule)
                                        pol-new)]
                          [pol-new out nil]))
        actions (:actions out)
        res (env/step-env (:env agent) actions)
        obs2 (:observation res)
        done? (boolean (get res :done? false))
        env-reward (double (:reward res 0.0))
        values-after (merge values-before (:need-values obs2 {}))
        drives-after (if (seq needs) (goals/drives needs values-after) {})
        goal-reward (if (seq needs)
                      (goals/goal-reward needs values-before values-after
                                         (:goal-exponent agent))
                      0.0)
        feedback-total (+ (double (:feedback agent 0.0))
                          (double (:feedback res 0.0)))
        [credit' reward] (credit/compose (:credit agent)
                                         {:drive-reduction goal-reward
                                          :env-reward env-reward
                                          :feedback feedback-total})
        drive-sum (reduce + 0.0 (map double (vals drives)))
        max-drive (reduce max 0.0 (map double (vals drives)))
        active-motives (count (filter #(pos? (double %)) (vals drives)))
        mods' (modulators/step
               mods-before
               {:base_sum_importance_of_intentions drive-sum
                :base_sum_urgency_of_intentions max-drive
                :base_competence_for_intention
                (double (:emo_competence mods-before 0.5))
                :base_importance_of_intention (if (seq drives) 1.0 0.0)
                :base_urgency_of_intention (if (seq drives) 1.0 0.0)
                :base_number_of_active_motives (double active-motives)
                :base_number_of_expected_events (if (>= reward 0.0) 1.0 0.0)
                :base_number_of_unexpected_events (if (< reward 0.0) 1.0 0.0)
                :base_urge_change (- reward)
                :base_sum_of_urges drive-sum})
        ;; Per-need drive deltas (positive when drive falls) instead of a
        ;; combined scalar reward broadcast; association learning uses their
        ;; magnitude while policy/value carry valence.
        outcome-goals (if (or (seq drives) (seq drives-after))
                        (into {} (for [g (distinct (concat (keys drives)
                                                           (keys drives-after)))]
                                   [g (- (double (get drives g 0.0))
                                         (double (get drives-after g 0.0)))]))
                        {})
        ;; For non-terminal states, bootstrap with the next state's attention
        ;; cycle/focus so phi2 matches the phi the next step will encode.
        phi2 (if (and (:attention agent) (not done?))
               (let [eff-budget-next (effective-attention-budget
                                      base-budget modulated? mods')
                     [attn-preview focus-preview]
                     (cycle-attention (:attention attn-agent) obs2
                                      drives-after reward outcome-goals
                                      eff-budget-next modulated? base-budget)]
                 (encode-phi (assoc attn-agent
                                    :attention attn-preview
                                    :values values-after
                                    :obs obs2)
                             obs2 focus-preview))
               (encode-phi attn-agent obs2 focus))
        v-s (when (and diagnostics? (not q-state))
              (value/estimate (:critic agent) phi))
        v-s2 (when (and diagnostics? (not q-state))
               (if done? 0.0 (value/estimate (:critic agent) phi2)))
        [critic-updated delta critic-stats]
        (if q-state
          [(:critic agent) nil nil]
          (value/learn-with-stats! (:critic agent) phi reward phi2 done?))
        critic'' (if q-state (:critic agent)
                     (if done? (value/clear-traces critic-updated) critic-updated))
        [pol-updated update-stats q-updated]
        (if q'
          (let [q-new (q/update q' phi actions reward phi2 done? {:eta eff-eta})
                q-new (if done? (q/clear-traces q-new) q-new)]
            [(:policy agent) nil q-new])
          (if diagnostics?
            (let [[p st] (policy/update-with-stats! pol' delta)]
              [p st nil])
            [(policy/update! pol' delta) nil nil]))
        pol'' (cond-> pol-updated done? policy/clear-traces)
        advantage (when diagnostics? (double (or (:advantage update-stats) 0.0)))
        update-signal (when diagnostics? (double (or (:update-signal update-stats) 0.0)))
        advantage-scale-state (when diagnostics? (:advantage-scale-state update-stats))
        critic-trace-norm (when diagnostics? (double (:trace-norm critic-stats 0.0)))
        critic-alpha-stats (when diagnostics? (:alpha-stats critic-stats))
        credit-state (when diagnostics?
                       (cond-> {:raw (double (:last-raw credit' 0.0))
                                :ema (double (:ema credit' 0.0))
                                :scale (double (:scale credit' 0.0))}
                         (:reward-centering credit')
                         (assoc :loc (double (get-in credit' [:reward-centering :loc]))
                                :dev (double (get-in credit' [:reward-centering :last-dev])))))
        terminal-attn (when (and (:attention agent) done?)
                        (let [a (:attention attn-agent)
                              a (if (not= 0.0 reward)
                                  (attention/credit-reward!
                                   a
                                   (if (seq focus) focus (:prev-focus a))
                                   {:drives drives
                                    :outcome-goals outcome-goals
                                    :reward reward
                                    :reward-scale 1.0})
                                  a)]
                          (attention/reset-episode! a)))
        obs-next (if done? (env/reset-env (:env agent)) obs2)
        episode-reward (if done? 0.0 (+ (double (:episode-reward agent)) reward))
        values-next (if done?
                      (merge (or (:initial-values agent) (:values agent))
                             (:need-values obs-next {}))
                      values-after)]
    [(cond-> (-> attn-agent
                 (assoc :obs obs-next
                        :attention (if terminal-attn
                                     terminal-attn
                                     (:attention attn-agent))
                        :policy pol''
                        :critic critic''
                        :credit credit'
                        :values values-next
                        :mods mods'
                        :step (inc (long (:step agent)))
                        :last-reward (if done? 0.0 reward)
                        :last-outcome-goals (if done? {} outcome-goals)
                        :feedback 0.0
                        :episode-reward episode-reward
                        :total-reward (+ (double (:total-reward agent)) reward)))
       q-updated (assoc :q-actor q-updated))
     (let [base {:actions actions :reward reward :env-reward env-reward
                 :goal-reward goal-reward :feedback feedback-total
                 :done? done? :focus focus :phi phi
                 :probs (:probs out) :env-info (:info res)
                 :mods mods' :tau eff-tau :eta eff-eta
                 :attention-budget eff-budget}]
       (if diagnostics?
         (assoc base
                :delta delta :v-s v-s :v-s2 v-s2 :advantage advantage
                :update-signal update-signal
                :advantage-scale-state advantage-scale-state
                :critic-trace-norm critic-trace-norm
                :critic-alpha-stats critic-alpha-stats
                :credit-state credit-state
                :group-stats (:groups update-stats))
         base))])))
