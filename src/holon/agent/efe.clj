(ns holon.agent.efe
  "Recursive Expected Free Energy decision rollout over a short 2-5 step
  horizon for action-conditioned region belief models.

  Immediate EFE follows the contract risk + ambiguity decomposition:
    pragmatic-cost = -E_Q[ln P_g(o)] = -expected-utility(q_o, beta*C)
    info-gain = I(s;o) = H(Q(o)) - E_{Q(s)}[H(P(o|s))]
    EFE = risk + ambiguity = pragmatic-cost - info-gain
  with risk = KL(Q(o) || P_g(o)) and ambiguity = E_{Q(s)}[H(P(o|s))].
  Action costs are added to the policy rollout objective. Rollouts are
  recursive over the transition model P(s'|s,a) with discount gamma and
  return scored counterfactual candidate actions plus the selected action.
  Default-off opt-in namespace; all inputs/outputs are EDN-safe values."
  (:require [holon.agent.efe-extensions :as ext]
            [holon.agent.efe-math :as math]
            [holon.agent.preference :as preference]
            [holon.numeric :as numeric]
            [holon.region.belief :as belief]
            [holon.sensorimotor :as sm]))

(set! *unchecked-math* true)

(def min-horizon math/min-horizon)
(def max-horizon math/max-horizon)
(def default-horizon math/default-horizon)
(def default-gamma math/default-gamma)
(def default-beta math/default-beta)
(def default-planning-temperature math/default-planning-temperature)
(def default-beam-width math/default-beam-width)
(def default-parameter-novelty-weight math/default-parameter-novelty-weight)

(def preference-distribution math/preference-distribution)
(def dirichlet-parameter-novelty math/dirichlet-parameter-novelty)

(defn- build-prepared-model [model]
  (let [A (long (:actions model))
        S (long (:states model))
        O (long (:outcomes model))
        tms (vec (for [a (range A)] (belief/action-transition-matrix model a)))
        rows (vec (for [a (range A)] (belief/action-outcome-likelihood model a)))
        novs (vec (for [a (range A)]
                    (vec (for [s (range S)]
                           (math/dirichlet-row-novelty model a s)))))]
    {:schema-version 1
     :actions A :states S :outcomes O
     :observations (long (:observations model 0))
     :transition-matrices tms
     :outcome-likelihoods rows
     :parameter-novelty novs}))

(defn prepare-model
  "Precompute transition matrices, outcome likelihood rows and Dirichlet
  parameter-novelty rows once for an action model so rollouts do not rebuild
  them at every node. Cached on the model's prepared-cache metadata and
  refreshed incrementally by update-prepared-cache after row updates."
  [model]
  (let [holder (belief/prepared-cache-holder model)
        cached (when holder @holder)]
    (if (some? cached)
      cached
      (let [prep (build-prepared-model model)]
        (when holder (vreset! holder prep))
        prep))))

(defn update-prepared-cache
  "Incrementally refresh a cached prepared model after one action-model row
  update, sharing unaffected action matrices and state rows."
  [{:keys [model prep action state]}]
  (let [a (long action)
        s (long state)
        prep' (-> prep
                  (assoc-in [:transition-matrices a s]
                            (vec (belief/transition-probs model a s)))
                  (assoc-in [:outcome-likelihoods a s]
                            (vec (belief/outcome-probs model a s)))
                  (assoc-in [:parameter-novelty a s]
                            (math/dirichlet-row-novelty model a s))
                  (assoc :observations (long (:observations model 0))))]
    (belief/with-prepared-cache model prep')))

(defn- step-efe-prepared
  [prep action state-belief preferences opts]
  (math/step-efe-prepared prep {:action action :state-belief state-belief
                                :preferences preferences :opts opts}))

(defn step-efe
  "One-step EFE terms for `action` under current state belief. Options:
  :preferences (log-preference vector C_g), :beta, :risk-weight,
  :info-gain-weight, :parameter-novelty-weight, :cost-weight,
  :intrinsic-weight (default 1.0), :costs, :action-space. Returns {:action :terms {:expected-utility
  :pragmatic-cost :risk :ambiguity :info-gain :parameter-novelty :kl
  :entropy :cost :efe :total-efe} ...} where :efe is the latent-state
  risk+ambiguity decomposition and :total-efe includes cost minus the
  Dirichlet parameter-novelty epistemic term."
  [model action state-belief preferences opts]
  (step-efe-prepared (prepare-model model) action state-belief preferences opts))

(defn- validate-horizon ^long [h]
  (when-not (and (integer? h) (<= (long min-horizon) (long h) (long max-horizon)))
    (throw (ex-info "EFE :horizon must be an integer in [2,5]"
                    {:error :invalid-efe-input :horizon h})))
  (long h))

(defn- validate-beam-width ^long [w]
  (when-not (and (integer? w) (pos? (long w)))
    (throw (ex-info "EFE :beam-width must be a positive integer"
                    {:error :invalid-efe-input :beam-width w})))
  (long w))

(defn- best-beam-result [beam evaluated]
  (let [best (reduce (fn [bp p]
                       (if (< (double (:total p)) (double (:total bp)))
                         p bp))
                     (first beam) (rest beam))]
    {:total (double (:total best))
     :sequence (:sequence best)
     :steps (:steps best)
     :evaluated evaluated}))

(defn- ordered-beam [nodes ^long beam-width]
  (let [ordered (sort-by (fn [p]
                           [(:total p)
                            (mapv #(long (:action %)) (:steps p))])
                         nodes)]
    (vec (take beam-width ordered))))

(defn- rollout-scalars [opts]
  (let [horizon (validate-horizon (or (:horizon opts) default-horizon))
        gamma (double (or (:gamma opts) default-gamma))
        temp (double (or (:planning-temperature opts) default-planning-temperature))
        beam-width (validate-beam-width (or (:beam-width opts) default-beam-width))]
    (when-not (and (math/finite-number? gamma) (<= 0.0 gamma 1.0))
      (throw (ex-info "EFE :gamma must be in [0,1]"
                      {:error :invalid-efe-input :gamma gamma})))
    (when-not (and (math/finite-number? temp) (pos? temp))
      (throw (ex-info "EFE :planning-temperature must be positive"
                      {:error :invalid-efe-input :planning-temperature temp})))
    {:horizon horizon :gamma gamma :temp temp :beam-width beam-width}))

(defn- checked-actions [kind xs A]
  (let [acts (vec (sort (distinct (map long xs))))]
    (when (empty? acts)
      (throw (ex-info (str "EFE requires at least one " (name kind) " action")
                      {:error :invalid-efe-input :kind kind})))
    (doseq [a acts]
      (when-not (and (>= (long a) 0) (< (long a) (long A)))
        (throw (ex-info (str "EFE " (name kind) " action out of range")
                        {:error :invalid-efe-input :kind kind
                         :action a :actions A}))))
    acts))

(defn- initial-belief [opts S]
  (cond
    (contains? opts :state)
    (let [s (long (:state opts))]
      (when-not (and (>= s 0) (< s (long S)))
        (throw (ex-info "EFE :state out of range"
                        {:error :invalid-efe-input :state s :states S})))
      (mapv #(if (= (long %) s) 1.0 0.0) (range (long S))))
    (contains? opts :state-belief)
    (math/check-vector :state-belief (:state-belief opts) S)
    :else (vec (repeat (long S) (/ 1.0 (double S))))))

(defn- rollout-setup [model opts]
  (let [A (long (:actions model))
        S (long (:states model))
        O (long (:outcomes model))
        {:keys [horizon gamma temp beam-width]} (rollout-scalars opts)
        prefs (math/check-vector :preferences (:preferences opts) O)
        actions (checked-actions :candidate (or (:actions opts) (range A)) A)
        cont-actions (checked-actions :continuation
                                      (or (:continuation-actions opts) (range A)) A)
        b (initial-belief opts S)]
    {:A A :S S :O O :horizon horizon :gamma gamma :temp temp
     :beam-width beam-width :prefs prefs :actions actions
     :cont-actions cont-actions :b b}))

(defn- beam-step-result [ctx path a step]
  (let [eff (double (get-in step [:terms :total-efe]))]
    (if (:duration? ctx)
      (let [d (double (:discount path))]
        {:state (:next-state-belief step)
         :total (+ (double (:total path)) (* d eff))
         :discount (* d (double (get-in step [:terms :duration-discount])))
         :sequence (conj (:sequence path) a)
         :steps (conj (:steps path) step)})
      {:state (:next-state-belief step)
       :total (+ (double (:total path))
                 (* (double (:gamma-pow ctx)) eff))
       :sequence (conj (:sequence path) a)
       :steps (conj (:steps path) step)})))

(defn- beam-best-continuation
  "Beam search for the minimum cumulative total-EFE continuation sequence
  over `remaining` option steps. Continuation options strip the root
  :intrinsic-bonus; duration-aware mode discounts each step by the accumulated
  per-action duration-discount product."
  [ctx b remaining]
  (if (<= (long remaining) 0)
    {:total 0.0 :sequence [] :steps [] :evaluated 0}
    (loop [depth 0
           beam (if (:duration? ctx)
                  [{:state b :total 0.0 :sequence [] :steps []
                    :discount (double (:initial-discount ctx))}]
                  [{:state b :total 0.0 :sequence [] :steps []}])
           gamma-pow 1.0
           evaluated 0]
      (if (= (long depth) (long remaining))
        (best-beam-result beam evaluated)
        (let [node-ctx (assoc ctx :gamma-pow gamma-pow)
              nodes (vec
                     (for [path beam a (:cont-actions ctx)
                           :let [step (step-efe-prepared
                                       (:prep ctx) a (:state path) (:prefs ctx)
                                       (dissoc (:opts ctx) :intrinsic-bonus))]]
                       (beam-step-result node-ctx path a step)))
              beam' (ordered-beam nodes (:beam-width ctx))]
          (recur (inc (long depth)) beam' (* gamma-pow (double (:gamma ctx)))
                 (+ (long evaluated) (count nodes))))))))

(defn- step-terms-projection [st]
  (select-keys (:terms st)
               [:expected-utility :pragmatic-cost :risk :ambiguity :info-gain
                :parameter-novelty :cost :efe :total-efe
                :expected-duration :duration-discount :duration-cost
                :top-down :state-prior-scalar :anti-dwell]))

(defn- trace-entry [st dur?]
  (cond-> {:action (:action st) :terms (:terms st)
           :state-belief (:state-belief st)
           :next-state-belief (:next-state-belief st)
           :outcome-dist (:outcome-dist st)}
    dur? (assoc :duration (:duration st)
                :duration-discount (:duration-discount st))))

(defn- build-candidate [ctx a step cont]
  (let [dur? (:duration? ctx)
        gamma (double (:gamma ctx))
        stotal (double (get-in step [:terms :total-efe]))
        ctotal (double (:total cont))
        total (if dur? (+ stotal ctotal)
                  (+ stotal (* gamma ctotal)))
        all-steps (into [step] (:steps cont))
        sequence (into [a] (:sequence cont))]
    [a {:action a :efe total :score (- total)
        :terms (get-in step [:terms])
        :step-terms (mapv step-terms-projection all-steps)
        :continuation sequence
        :method (:method step)
        :fallback? (boolean (or (:fallback? step)
                                (some #(:fallback? %) (:steps cont))))
        :step-methods (mapv #(:method %) all-steps)
        :rollout-depth (count sequence)
        :evaluated-steps (inc (long (:evaluated cont)))
        :trace (mapv #(trace-entry % dur?) all-steps)}]))

(defn- chosen-candidate [ordered-scores]
  (reduce (fn [best entry]
            (if (> (double (get-in entry [1 :score]))
                   (double (get-in best [1 :score])))
              entry best))
          (first ordered-scores) (rest ordered-scores)))

(defn- rollout-softmax [total-efes temp]
  (let [n (count total-efes)
        arr (double-array (mapv #(/ (- (double %)) (double temp)) total-efes))]
    [(vec (numeric/softmax-region n arr)) n]))

(defn- rollout-final [ctx candidates]
  (let [ordered (vec (sort-by (fn [[a _]] (long a)) candidates))
        chosen-entry (chosen-candidate ordered)
        chosen (long (first chosen-entry))
        total-efes (mapv (fn [[a _]] (double (get-in candidates [a :efe]))) ordered)
        sorted-efes (vec (sort total-efes))
        margin (if (<= (count sorted-efes) 1)
                 0.0
                 (- (double (second sorted-efes)) (double (first sorted-efes))))
        [probs n] (rollout-softmax total-efes (:temp ctx))
        entropy (preference/entropy probs)
        uncertainty (if (<= n 1)
                      0.0
                      (max 0.0 (min 1.0 (/ entropy (Math/log (double n))))))]
    {:ordered ordered :chosen chosen :margin margin :entropy entropy
     :uncertainty uncertainty :probs probs}))

(defn rollout
  "Recursive/beam EFE action rollout. Options: :state or :state-belief,
  :actions, :continuation-actions, :horizon (2..5), :gamma, :preferences,
  :beta, :costs, :cost-weight, :risk-weight, :info-gain-weight,
  :parameter-novelty-weight, :intrinsic-weight, :intrinsic-bonus,
  :planning-temperature, :beam-width, optional :action-durations,
  :duration-discount-mode, :duration-cost-mode, :duration-cost-weight and
  :state-prior/:state-prior-precision. Returns scored candidates, chosen
  action, traces, entropy-based :uncertainty, score margin, :beam-width and
  :evaluated-steps."
  [model opts]
  (let [setup (rollout-setup model opts)
        ctx (assoc setup :prep (prepare-model model) :opts opts
                   :evaluated (volatile! 0)
                   :duration? (ext/duration-opts? opts))
        candidates (into {}
                         (for [a (:actions setup)
                               :let [step (step-efe-prepared
                                           (:prep ctx) a (:b ctx) (:prefs ctx) opts)
                                     cont (beam-best-continuation
                                           {:prep (:prep ctx)
                                            :cont-actions (:cont-actions ctx)
                                            :prefs (:prefs ctx) :opts opts
                                            :gamma (:gamma ctx)
                                            :beam-width (:beam-width ctx)
                                            :duration? (:duration? ctx)
                                            :initial-discount (:duration-discount step)}
                                           (:next-state-belief step)
                                           (dec (long (:horizon ctx))))
                                     _ (vswap! (:evaluated ctx) +
                                               (inc (long (:evaluated cont))))]]
                           (build-candidate ctx a step cont)))
        fin (rollout-final ctx candidates)
        ordered (:ordered fin)]
    {:method :recursive-efe-rollout
     :fallback? (boolean (some #(get-in % [1 :fallback?]) ordered))
     :step-methods (vec (sort (distinct (mapcat #(get-in % [1 :step-methods]) ordered))))
     :horizon (:horizon setup)
     :beam-width (:beam-width setup)
     :evaluated-steps @(:evaluated ctx)
     :gamma (:gamma setup)
     :preferences (:prefs setup)
     :state-belief (:b setup)
     :candidate-scores candidates
     :scores (into {} (map (fn [[a v]] [a (:score v)]) ordered))
     :efes (into {} (map (fn [[a v]] [a (:efe v)]) ordered))
     :chosen (:chosen fin)
     :action (:chosen fin)
     :margin (:margin fin)
     :entropy (:entropy fin)
     :uncertainty (:uncertainty fin)
     :action-probs (into {} (map (fn [a p] [a p]) (:actions setup) (:probs fin)))}))

(defn counterfactual-scores
  "Map candidate action -> {:efe :score :terms :continuation :trace}."
  [model opts]
  (:candidate-scores (rollout model opts)))

(defn select-action
  "Run recursive EFE rollout and return the selected action plus scored
  candidates. With :action-space (single group matching the model action
  count), also returns the shared :action-vector and efference-copy :action-sdr."
  [model opts]
  (let [res (rollout model opts)]
    (if-let [as (:action-space opts)]
      (let [A (long (:actions model))]
        (when-not (map? as)
          (throw (ex-info "EFE :action-space must be a descriptor map"
                          {:error :invalid-efe-input})))
        (when-not (= A (long (sm/joint-action-count as)))
          (throw (ex-info "EFE action-space joint action count does not match model"
                          {:error :invalid-efe-input
                           :model-actions A
                           :space-actions (sm/joint-action-count as)})))
        (let [chosen (long (:chosen res))
              acts (sm/decode-joint-action as chosen)]
          (assoc res
                 :action-vector acts
                 :action-sdr (sm/encode-action-sdr as acts))))
      res)))
