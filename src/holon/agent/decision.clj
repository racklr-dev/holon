(ns holon.agent.decision
  "Expected Free Energy decision-head integration and EFE/habitual/arbiter
  proposal combination over one shared action-space action. Kept outside the
  frozen holon.region namespace boundary."
  (:require [holon.agent.efe :as efe]
            [holon.agent.habitual :as habitual]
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

(defn- normalized-distribution [score-map actions]
  (let [vals (mapv (fn [a] (double (get score-map a 0.0))) actions)
        mn (apply min vals)
        mx (apply max vals)
        span (- mx mn)
        raw (if (> span 1.0e-12)
              (mapv #(/ (- (double %) mn) span) vals)
              (vec (repeat (count actions) (/ 1.0 (double (count actions))))))
        tot (reduce + 0.0 raw)]
    (into {} (map (fn [a v] [a (if (pos? tot) (/ (double v) tot) 0.0)])
                  actions raw))))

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
  [efe-selection {:keys [habitual arbiter planning-uncertainty
                         planning-uncertainty-threshold weights-high weights-low
                         action-space]
                  :as props}]
  (let [scores-efe (when efe-selection (proposal-score-map :efe (:scores efe-selection)))
        scores-hab (proposal-score-map :habitual habitual)
        scores-arb (proposal-score-map :arbiter arbiter)
        _ (when-not (or scores-efe scores-hab scores-arb)
            (throw (ex-info "combine-proposals needs at least one proposal"
                            {:error :invalid-decision-proposal})))
        actions (vec (sort (distinct (concat (keys scores-efe)
                                             (keys scores-hab)
                                             (keys scores-arb)))))
        dist-efe (when scores-efe (normalized-distribution scores-efe actions))
        dist-hab (when scores-hab (normalized-distribution scores-hab actions))
        dist-arb (when scores-arb (normalized-distribution scores-arb actions))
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
        weights-high (or weights-high {:efe 0.7 :habitual 0.2 :arbiter 0.1})
        weights-low (or weights-low {:efe 0.2 :habitual 0.5 :arbiter 0.3})
        ;; low uncertainty uses fast habitual/arbiter weights; high uses
        ;; deliberate EFE weights.
        weights (if low? weights-low weights-high)
        w-efe (double (or (:efe weights) 0.0))
        w-hab (double (or (:habitual weights) 0.0))
        w-arb (double (or (:arbiter weights) 0.0))
        _ (when-not (and (>= w-efe 0.0) (>= w-hab 0.0) (>= w-arb 0.0)
                         (pos? (+ w-efe w-hab w-arb)))
            (throw (ex-info "proposal weights must be non-negative with positive total"
                            {:error :invalid-decision-proposal :weights weights})))
        wsum (+ w-efe w-hab w-arb)
        combined (into {}
                       (for [a actions]
                         (let [s (+ (* (/ w-efe wsum) (double (get dist-efe a 0.0)))
                                    (* (/ w-hab wsum) (double (get dist-hab a 0.0)))
                                    (* (/ w-arb wsum) (double (get dist-arb a 0.0))))]
                           [a s])))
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
              :proposal-scores {:efe scores-efe :habitual scores-hab :arbiter scores-arb}
              :proposal-distributions {:efe dist-efe :habitual dist-hab :arbiter dist-arb}
              :weights {:efe w-efe :habitual w-hab :arbiter w-arb}
              :planning-uncertainty pu
              :planning-threshold threshold
              :planning-mode (if low? :habitual-fast :deliberative)
              :candidates actions}]
    (if (nil? action-space)
      base
      (let [gs (:groups action-space)]
        (when-not (and (map? action-space) (= 1 (count gs)))
          (throw (ex-info "decision :action-space must have one action group"
                          {:error :invalid-decision-proposal})))
        (when-not (= (count actions) (long (:actions (first gs))))
          (throw (ex-info "decision action-space action count mismatch"
                          {:error :invalid-decision-proposal
                           :actions (count actions)
                           :space-actions (:actions (first gs))})))
        (let [act-map (assoc (into {} (for [g gs] [(:id g) 0]))
                             (:id (first gs)) chosen-action)
              acts (sm/action-vector action-space act-map)]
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
           combine t] :as opts}]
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
        combine-opts (merge {:habitual hab-proposal
                             :arbiter arb-proposal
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
     :arbiter arb'
     :arbiter-proposal arb-proposal
     :selection combined
     :action (:action combined)
     :action-vector (:action-vector combined)
     :action-sdr (:action-sdr combined)}))
