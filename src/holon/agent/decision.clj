(ns holon.agent.decision
  "Expected Free Energy decision-head integration and EFE/habitual/arbiter
  proposal combination over one shared action-space action. Kept outside the
  frozen holon.region namespace boundary."
  (:require [holon.agent.efe :as efe]
            [holon.agent.habitual :as habitual]
            [holon.numeric :as numeric]
            [holon.sensorimotor :as sm]))

;; --- Expected Free Energy decision integration ------------------------------

(defn select-action
  "Run recursive EFE action selection over an action-conditioned belief model.
  See holon.region.efe/select-action for options/return shape."
  [action-model opts]
  (efe/select-action action-model opts))

(defn counterfactual-scores
  "Counterfactual candidate action EFE scores over an action model."
  [action-model opts]
  (efe/counterfactual-scores action-model opts))

(defn plan
  "Read-only planning helper: run EFE rollout and return {:head :selection}."
  [head action-model opts]
  {:head head
   :selection (efe/select-action action-model opts)})

(defn- selection-confidence [selection visits]
  (let [scores (vals (:scores selection))
        ordered (vec (sort > (map double scores)))
        best (double (or (first ordered) 0.0))
        second (double (or (second ordered) best))
        margin (Math/abs (- best second))
        m (/ margin (+ 1.0 margin))
        v (long visits)]
    (* m (/ (double v) (+ 1.0 (double v))))))

(defn apply-efe
  "Update a decision head with an EFE selection: stores the full rollout under
  :efe (scored candidates, traces, selected action), advances visits and
  last-event, refreshes confidence from the selected score margin, and updates
  :option-values when option count matches the candidate action count.
  Archived heads are returned unchanged; schema identity is preserved."
  [head selection t]
  (if (:archived? head)
    head
    (let [visits (inc (long (:visits head 0)))
          t (long t)
          scores (:scores selection)
          action-count (count scores)
          ov (:option-values head)
          ordered-actions (vec (sort (keys scores)))
          target-values (mapv (fn [a] (double (get scores a 0.0))) ordered-actions)
          nv (if (= (count ov) action-count)
               target-values
               ov)
          conf (selection-confidence selection visits)
          base (if (= 8 (count head))
                 {:schema-version (:schema-version head)
                  :schema (:schema head)
                  :schema-hash (:schema-hash head)
                  :option-values nv
                  :visits visits
                  :confidence (double conf)
                  :last-event t
                  :archived? (:archived? head)}
                 (assoc head :option-values nv :visits visits
                        :confidence (double conf) :last-event t))]
      (assoc base :efe selection))))

(defn- proposal-score-map [label proposal]
  (when proposal
    (let [raw (cond
                (map? (:scores proposal)) (:scores proposal)
                (map? (:means proposal)) (:means proposal)
                (map? (:values proposal)) (:values proposal)
                (map? (:probs proposal)) (:probs proposal)
                (map? proposal) proposal
                (sequential? proposal) (zipmap (range) proposal)
                :else (throw (ex-info (str "invalid " label " proposal")
                                      {:error :invalid-decision-proposal
                                       :proposal proposal})))
          entries (vec (for [[k v] raw]
                         (do
                           (when-not (and (integer? k) (>= (long k) 0)
                                          (number? v) (== (double v) (double v))
                                          (< (Math/abs (double v)) Double/POSITIVE_INFINITY))
                             (throw (ex-info "proposal scores must map non-negative action ids to finite numbers"
                                             {:error :invalid-decision-proposal
                                              :proposal label :action k :value v})))
                           [(long k) (double v)])))]
      (when (empty? entries)
        (throw (ex-info "proposal has no action scores"
                        {:error :invalid-decision-proposal :proposal label})))
      (into {} entries))))

(defn- proposal-temperature [temps label]
  (let [raw (cond
              (map? temps) (get temps label 1.0)
              (some? temps) temps
              :else 1.0)
        t (double raw)]
    (when-not (and (number? raw) (== t t) (pos? t)
                   (< (Math/abs t) Double/POSITIVE_INFINITY))
      (throw (ex-info "proposal temperature must be positive finite"
                      {:error :invalid-decision-proposal
                       :label label :temperature raw})))
    t))

(defn- temperature-distribution
  "Temperature-scaled softmax over raw proposal scores. Preserves confidence
  margins (tiny score noise stays near uniform; strong margins stay sharp);
  no min-max amplification."
  [score-map actions temperature]
  (when score-map
    (let [vals (mapv (fn [a] (double (get score-map a 0.0))) actions)
          n (count actions)
          t (double temperature)
          z (double-array n)]
      (dotimes [i n] (aset z i (/ (double (nth vals i)) t)))
      (let [probs (if (pos? n) (vec (numeric/softmax-region n z)) [])]
        (into {} (map (fn [a p] [a (double p)]) actions probs))))))

(defn- resolve-proposal-weights [{:keys [weights-high weights-low low?
                                          scores-efe scores-hab scores-arb
                                          scores-skill skill-weight]}]
  (let [weights-high (or weights-high {:efe 0.7 :habitual 0.2 :arbiter 0.1})
        weights-low (or weights-low {:efe 0.2 :habitual 0.5 :arbiter 0.3})
        weights0 (if low? weights-low weights-high)
        weights (if (and scores-skill (not (contains? weights0 :skill)))
                  (assoc weights0 :skill (double (or skill-weight 0.25)))
                  weights0)
        raw-efe (double (or (:efe weights) 0.0))
        raw-hab (double (or (:habitual weights) 0.0))
        raw-arb (double (or (:arbiter weights) 0.0))
        raw-skill (double (or (:skill weights) 0.0))
        _ (when-not (and (>= raw-efe 0.0) (>= raw-hab 0.0)
                         (>= raw-arb 0.0) (>= raw-skill 0.0))
            (throw (ex-info "proposal weights must be non-negative"
                            {:error :invalid-decision-proposal :weights weights})))
        w-efe (if scores-efe raw-efe 0.0)
        w-hab (if scores-hab raw-hab 0.0)
        w-arb (if scores-arb raw-arb 0.0)
        w-skill (if scores-skill raw-skill 0.0)
        total (+ w-efe w-hab w-arb w-skill)]
    (when-not (pos? total)
      (throw (ex-info "proposal weights must have positive total"
                      {:error :invalid-decision-proposal
                       :weights {:efe w-efe :habitual w-hab
                                 :arbiter w-arb :skill w-skill}})))
    {:efe (/ w-efe total) :habitual (/ w-hab total)
     :arbiter (/ w-arb total) :skill (/ w-skill total)}))

(defn- combine-distributions [{:keys [actions distributions weights]}]
  (let [w-efe (double (:efe weights 0.0))
        w-hab (double (:habitual weights 0.0))
        w-arb (double (:arbiter weights 0.0))
        w-skill (double (:skill weights 0.0))
        wsum (+ w-efe w-hab w-arb w-skill)
        dist-efe (:efe distributions)
        dist-hab (:habitual distributions)
        dist-arb (:arbiter distributions)
        dist-skill (:skill distributions)]
    (into {}
          (for [a actions]
            (let [s (+ (* (/ w-efe wsum) (double (get dist-efe a 0.0)))
                       (* (/ w-hab wsum) (double (get dist-hab a 0.0)))
                       (* (/ w-arb wsum) (double (get dist-arb a 0.0)))
                       (* (/ w-skill wsum) (double (get dist-skill a 0.0))))]
              [a s])))))

(defn combine-proposals
  "Combine an EFE selection with optional habitual actor-critic and Bayesian
  arbiter proposals over candidate action ids. Each proposal's sparse score
  map is normalized to a distribution over all candidate actions, then mixed
  with weights selected by planning uncertainty: when uncertainty is at or
  below :planning-uncertainty-threshold, :weights-low (fast habitual/arbiter
  emphasis) are used; otherwise :weights-high (deliberative EFE emphasis).
  Every candidate action receives a combined score; ties choose lowest action.
  With :action-space (single action group matching action count), returns the
  one shared :action-vector and efference-copy :action-sdr."
  [efe-selection {:keys [habitual arbiter skill planning-uncertainty
                         planning-uncertainty-threshold weights-high weights-low
                         action-space skill-weight]
                  :as props}]
  (let [scores-efe (when efe-selection (proposal-score-map :efe (:scores efe-selection)))
        scores-hab (proposal-score-map :habitual habitual)
        scores-arb (proposal-score-map :arbiter arbiter)
        scores-skill (proposal-score-map :skill skill)
        _ (when-not (or scores-efe scores-hab scores-arb scores-skill)
            (throw (ex-info "combine-proposals needs at least one proposal"
                            {:error :invalid-decision-proposal})))
        actions (vec (sort (distinct (concat (keys scores-efe)
                                             (keys scores-hab)
                                             (keys scores-arb)
                                             (keys scores-skill)))))
        temps (:proposal-temperature props 1.0)
        dist-efe (temperature-distribution scores-efe actions
                                          (proposal-temperature temps :efe))
        dist-hab (temperature-distribution scores-hab actions
                                          (proposal-temperature temps :habitual))
        dist-arb (temperature-distribution scores-arb actions
                                          (proposal-temperature temps :arbiter))
        dist-skill (temperature-distribution scores-skill actions
                                            (proposal-temperature temps :skill))
        pu (double (or planning-uncertainty
                        (:uncertainty efe-selection 0.0)))
        _ (when-not (and (number? pu) (== pu pu) (<= 0.0 pu 1.0))
            (throw (ex-info "planning uncertainty must be in [0,1]"
                            {:error :invalid-decision-proposal
                             :planning-uncertainty planning-uncertainty})))
        threshold (double (or planning-uncertainty-threshold 0.5))
        _ (when-not (and (number? threshold) (<= 0.0 threshold 1.0))
            (throw (ex-info "planning-uncertainty-threshold must be in [0,1]"
                            {:error :invalid-decision-proposal
                             :planning-uncertainty-threshold threshold})))
        low? (<= pu threshold)
        weights (resolve-proposal-weights
                 {:weights-high weights-high :weights-low weights-low
                  :low? low? :scores-efe scores-efe :scores-hab scores-hab
                  :scores-arb scores-arb :scores-skill scores-skill
                  :skill-weight skill-weight})
        w-efe (:efe weights)
        w-hab (:habitual weights)
        w-arb (:arbiter weights)
        w-skill (:skill weights)
        combined (combine-distributions
                  {:actions actions
                   :distributions {:efe dist-efe :habitual dist-hab
                                   :arbiter dist-arb :skill dist-skill}
                   :weights weights})
        chosen (reduce (fn [best-entry a]
                         (let [s (double (get combined a 0.0))]
                           (if (> s (double (second best-entry)))
                             [a s] best-entry)))
                       [(first actions) (double (get combined (first actions) 0.0))]
                       (rest actions))
        chosen-action (long (first chosen))
        base {:method :efe-habitual-arbiter-combination
              :action chosen-action
              :chosen chosen-action
              :scores combined
              :proposal-scores (cond-> {:efe scores-efe :habitual scores-hab :arbiter scores-arb}
                                 scores-skill (assoc :skill scores-skill))
              :proposal-distributions (cond-> {:efe dist-efe :habitual dist-hab :arbiter dist-arb}
                                        scores-skill (assoc :skill dist-skill))
              :weights (cond-> {:efe w-efe :habitual w-hab :arbiter w-arb}
                         scores-skill (assoc :skill w-skill))
              :planning-uncertainty pu
              :planning-threshold threshold
              :planning-mode (if low? :habitual-fast :deliberative)
              :proposal-temperature temps
              :candidates actions}]
    (if (nil? action-space)
      base
      (let [expected (long (sm/joint-action-count action-space))]
        (when-not (and (map? action-space)
                       (= (count actions) expected))
          (throw (ex-info "decision action-space joint action count mismatch"
                          {:error :invalid-decision-proposal
                           :actions (count actions)
                           :space-actions expected})))
        (let [acts (sm/decode-joint-action action-space chosen-action)]
          (assoc base
                 :action-vector acts
                 :action-sdr (sm/encode-action-sdr action-space acts)))))))


(defn decide
  "Closed-loop decision step over one shared action space. Runs recursive EFE
  planning on `:action-model`, optional fast habitual actor proposal over
  `:phi` (joint HTM/region/drive SDR), and optional Bayesian arbiter selection
  over `:arbiter-features`, then combines real scored candidates weighted by
  planning uncertainty (`:combine` merged with EFE :uncertainty). Returns
  {:head head' :efe selection :habitual proposal-or-nil :arbiter arb'
  :arbiter-proposal proposal-or-nil :selection combined :action chosen};
  the updated decision head stores the EFE rollout and updated option values."
  [{:keys [head action-model efe-opts habitual phi arbiter arbiter-features
           skill skill-proposal combine t] :as opts}]
  (when-not (map? opts)
    (throw (ex-info "decision/decide requires a map" {:error :invalid-decision})))
  (when-not action-model
    (throw (ex-info "decision/decide requires :action-model"
                    {:error :invalid-decision})))
  (let [t (long (or t 0))
        sel (efe/select-action action-model efe-opts)
        hab-proposal (when habitual (habitual/propose habitual phi))
        arb-result (when arbiter
                     (when-not arbiter-features
                       (throw (ex-info "decision/decide :arbiter requires :arbiter-features"
                                       {:error :invalid-decision})))
                     (habitual/arbiter-proposal arbiter arbiter-features))
        arb' (when arb-result (first arb-result))
        arb-proposal (when arb-result (second arb-result))
        sk-proposal (or skill-proposal skill)
        combine-opts (merge {:habitual hab-proposal
                             :arbiter arb-proposal
                             :skill sk-proposal
                             :planning-uncertainty (:uncertainty sel)
                             :action-space (:action-space efe-opts)}
                            combine)
        combined (combine-proposals sel combine-opts)
        head' (if (contains? opts :head)
                (apply-efe head sel t)
                head)]
    {:head head'
     :efe sel
     :habitual hab-proposal
     :skill sk-proposal
     :skill-proposal sk-proposal
     :arbiter arb'
     :arbiter-proposal arb-proposal
     :selection combined
     :action (:action combined)
     :action-vector (:action-vector combined)
     :action-sdr (:action-sdr combined)}))
