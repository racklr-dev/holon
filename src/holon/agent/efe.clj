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
            [holon.agent.preference :as preference]
            [holon.numeric :as numeric]
            [holon.region.belief :as belief]
            [holon.sensorimotor :as sm]))

(set! *unchecked-math* true)

(def min-horizon 2)
(def max-horizon 5)
(def default-horizon 3)
(def default-gamma 0.95)
(def default-beta 1.0)
(def default-planning-temperature 1.0)
(def default-beam-width 4)
(def default-parameter-novelty-weight 1.0)

(defn- finite-number? [x]
  (and (number? x)
       (let [d (double x)]
         (and (== d d) (< (Math/abs d) Double/POSITIVE_INFINITY)))))

(defn- check-vector [label v n]
  (when-not (and (sequential? v) (= (count v) (long n))
                 (every? finite-number? v))
    (throw (ex-info (str label " must be a finite numeric vector of length " n)
                    {:error :invalid-efe-input :field label
                     :value v :expected n})))
  (mapv double v))

(defn preference-distribution
  "P_g(o) = softmax(beta * log-preference C_g(o))."
  [preferences beta]
  (let [prefs (vec preferences)
        b (double beta)
        _ (when-not (and (finite-number? beta) (pos? b))
            (throw (ex-info "preference beta must be positive finite"
                            {:error :invalid-efe-input :beta beta})))
        _ (when-not (and (seq prefs) (every? finite-number? prefs))
            (throw (ex-info "preferences must be a non-empty finite numeric vector"
                            {:error :invalid-efe-input :preferences preferences})))
        n (count prefs)
        z (double-array n)]
    (dotimes [i n] (aset z i (* b (double (nth prefs i)))))
    (vec (numeric/softmax-region n z))))

(defn- cost-of-action [costs action actions]
  (let [c (cond
            (nil? costs) 0.0
            (number? costs) (double costs)
            (map? costs) (double (get costs action 0.0))
            (sequential? costs) (if (and (>= (long action) 0)
                                         (< (long action) (count costs)))
                                  (double (nth costs (long action)))
                                  0.0)
            :else (throw (ex-info "costs must be a number, map or vector"
                                  {:error :invalid-efe-input :costs costs})))
        c (double c)]
    (when-not (finite-number? c)
      (throw (ex-info "action cost must be finite"
                      {:error :invalid-efe-input :action action :cost c})))
    c))

(defn- kl-divergence
  "KL(q || p) for finite probability vectors, skipping zero q terms."
  ^double [q p]
  (loop [i 0 acc 0.0]
    (if (< i (count q))
      (let [qi (double (nth q i))
            pi (double (nth p i))]
        (cond
          (and (<= qi 0.0) (<= pi 1e-300)) (recur (inc i) acc)
          (<= qi 0.0) (recur (inc i) acc)
          (<= pi 0.0) (recur (inc i) (+ acc 1.0e12))
          :else (recur (inc i)
                       (+ acc (* qi (Math/log (/ qi pi)))))))
      acc)))

(defn- digamma ^double [^double x]
  (loop [v x acc 0.0]
    (if (< v 8.0)
      (recur (+ v 1.0) (- acc (/ 1.0 v)))
      (let [iv (/ 1.0 v)
            iv2 (* iv iv)]
        (+ acc (- (Math/log v) (* 0.5 iv) (* (/ 1.0 12.0) iv2))
           (* (/ 1.0 120.0) iv2 iv2)
           (- (* (/ 1.0 252.0) iv2 iv2 iv2)))))))

(defn- dirichlet-row-alphas [model action state]
  (belief/validate-action-model model)
  (let [S (long (:states model))
        O (long (:outcomes model))
        a (long action)
        s (long state)
        _ (when-not (and (>= a 0) (< a (long (:actions model))))
            (throw (ex-info "action model action out of range"
                            {:error :invalid-action-model :action action})))
        _ (when-not (and (>= s 0) (< s S))
            (throw (ex-info "action model state out of range"
                            {:error :invalid-action-model :state state})))
        prior (double (:prior model))
        base (* (+ (* a S) s) O)]
    (vec (for [o (range O)]
           (+ prior (double (nth (:outcome-counts model) (+ base o))))))))

(defn- dirichlet-novelty-value [alphas]
  (let [total (reduce + 0.0 alphas)
        q (mapv #(/ (double %) total) alphas)
        h (preference/entropy q)
        psi-total (digamma (+ total 1.0))
        e-term (reduce + 0.0
                       (for [o (range (count q))
                             :let [qo (double (nth q o))
                                   ao (double (nth alphas o))]]
                         (* qo (- (digamma (+ ao 1.0)) psi-total))))]
    (max 0.0 (+ h e-term))))

(defn- dirichlet-row-novelty
  "Expected parameter information gain about one outcome Dirichlet row from
  one additional outcome draw (closed-form expected entropy difference)."
  ^double [model action state]
  (dirichlet-novelty-value (dirichlet-row-alphas model action state)))

(defn dirichlet-parameter-novelty
  "Public helper: posterior Dirichlet parameter novelty for (action,state)."
  [model action state]
  (dirichlet-row-novelty model action state))

(defn prepare-model
  "Precompute transition matrices, outcome likelihood rows and Dirichlet
  parameter-novelty rows once for an action model so rollouts do not rebuild
  them at every node."
  [model]
  (let [A (long (:actions model))
        S (long (:states model))
        O (long (:outcomes model))
        tms (vec (for [a (range A)] (belief/action-transition-matrix model a)))
        rows (vec (for [a (range A)] (belief/action-outcome-likelihood model a)))
        novs (vec (for [a (range A)]
                    (vec (for [s (range S)]
                           (dirichlet-row-novelty model a s)))))]
    {:schema-version 1
     :actions A :states S :outcomes O
     :observations (long (:observations model 0))
     :transition-matrices tms
     :outcome-likelihoods rows
     :parameter-novelty novs}))

(defn- check-action! [prep action]
  (let [A (long (:actions prep))
        a (long action)]
    (when-not (and (>= a 0) (< a A))
      (throw (ex-info "EFE action out of range"
                      {:error :invalid-efe-input :action action :actions A})))
    a))

(defn- normalize-belief [prep state-belief]
  (let [S (long (:states prep))
        b (check-vector :state-belief state-belief S)]
    (when-not (every? #(>= (double %) 0.0) b)
      (throw (ex-info "state-belief must be non-negative"
                      {:error :invalid-efe-input :state-belief state-belief})))
    (let [bsum (reduce + 0.0 b)]
      (when-not (> bsum 0.0)
        (throw (ex-info "state-belief must have positive mass"
                        {:error :invalid-efe-input :state-belief state-belief})))
      (mapv #(/ (double %) bsum) b))))

(defn- term-weights [opts]
  (let [rw (double (or (:risk-weight opts) 1.0))
        iw (double (or (:info-gain-weight opts) 1.0))
        cw (double (or (:cost-weight opts) 1.0))
        intw (double (or (:intrinsic-weight opts) 1.0))
        pw (double (or (:parameter-novelty-weight opts)
                       default-parameter-novelty-weight))]
    (when-not (every? #(and (finite-number? %) (>= (double %) 0.0))
                      [rw iw cw intw pw])
      (throw (ex-info "EFE term weights must be finite non-negative"
                      {:error :invalid-efe-input})))
    {:rw rw :iw iw :cw cw :intw intw :pw pw}))

(defn- action-intrinsic [opts a]
  (let [ib (:intrinsic-bonus opts)
        intrinsic (cond
                    (nil? ib) 0.0
                    (map? ib) (double (get ib a 0.0))
                    (sequential? ib) (double (get (vec ib) a 0.0))
                    :else (throw (ex-info "EFE :intrinsic-bonus must be a map or vector"
                                          {:error :invalid-efe-input})))]
    (when-not (and (finite-number? intrinsic) (>= intrinsic 0.0))
      (throw (ex-info "EFE intrinsic bonus must be finite non-negative"
                      {:error :invalid-efe-input :action a :bonus intrinsic})))
    intrinsic))

(defn- outcome-dist [rows b]
  (let [O (count (first rows))
        S (count b)
        raw (vec (for [o (range O)]
                   (reduce + 0.0
                           (for [s (range S)]
                             (* (double (nth b s))
                                (double (nth (nth rows s) o)))))))
        total (reduce + 0.0 raw)]
    (mapv #(/ (double %) (if (pos? total) total 1.0)) raw)))

(defn- predictive-values [rows b prefs beta]
  (let [q-o (outcome-dist rows b)
        p-g (preference-distribution prefs beta)
        scaled (mapv #(* beta (double %)) prefs)
        exp-util (preference/expected-utility q-o scaled)
        risk (kl-divergence q-o p-g)
        ambiguity (reduce + 0.0
                          (for [s (range (count b))]
                            (* (double (nth b s))
                               (preference/entropy (nth rows s)))))
        entropy-q (preference/entropy q-o)]
    {:q-o q-o :exp-util exp-util :pragmatic (- (double exp-util))
     :risk risk :ambiguity ambiguity :entropy-q entropy-q}))

(defn- next-belief [tm b]
  (let [S (count b)]
    (vec (for [sp (range S)]
           (reduce + 0.0
                   (for [s (range S)]
                     (* (double (nth b s))
                        (double (nth (nth tm s) sp)))))))))

(defn- step-efe-prepared
  [prep action state-belief preferences opts]
  (let [a (check-action! prep action)
        b (normalize-belief prep state-belief)
        S (long (:states prep))
        O (long (:outcomes prep))
        A (long (:actions prep))
        prefs (check-vector :preferences preferences O)
        beta (double (or (:beta opts) default-beta))
        w (term-weights opts)
        rows (get-in prep [:outcome-likelihoods a])
        tm (get-in prep [:transition-matrices a])
        novs (get-in prep [:parameter-novelty a])
        pv (predictive-values rows b prefs beta)
        info (preference/info-gain rows b)
        b-next (next-belief tm b)
        min-obs (long (or (:min-observations opts) 1))
        fallback? (or (true? (:fallback? opts))
                      (< (long (:observations prep 0)) min-obs))
        latent-efe (if fallback?
                     (double (:pragmatic pv))
                     (- (* (double (:rw w)) (double (:pragmatic pv)))
                        (* (double (:iw w)) (double info))))
        pn (if fallback?
             0.0
             (reduce + 0.0
                     (for [s (range S)]
                       (* (double (nth b s)) (double (nth novs s))))))
        cost (cost-of-action (:costs opts) a A)
        dp (ext/duration-plan opts a (double (or (:gamma opts) default-gamma)) cost)
        td (ext/top-down-term (ext/state-prior-plan opts S) b-next)
        cost-term (if dp (double (:duration-cost dp)) cost)
        intrinsic (action-intrinsic opts a)
        total-base (+ latent-efe (* (double (:cw w)) cost-term)
                      (- (* (double (:pw w)) pn))
                      (- (* (double (:intw w)) intrinsic)))
        total-efe (if td (+ total-base (double (:top-down td))) total-base)
        method (if fallback? :posterior-payoff
                   :latent-state-risk-ambiguity-info-gain)
        base-terms {:expected-utility (double (:exp-util pv))
                    :pragmatic-cost (double (:pragmatic pv))
                    :risk (double (:risk pv))
                    :ambiguity (double (:ambiguity pv))
                    :info-gain info
                    :parameter-novelty pn
                    :kl (double (:risk pv))
                    :entropy (double (:entropy-q pv))
                    :cost cost
                    :intrinsic-bonus intrinsic
                    :efe latent-efe
                    :total-efe total-efe
                    :fallback? (boolean fallback?)
                    :method method}
        terms (cond-> base-terms
                dp (assoc :expected-duration (:expected-duration dp)
                          :duration-discount (:duration-discount dp)
                          :duration-cost (:duration-cost dp))
                td (assoc :top-down (:top-down td)
                          :state-prior-scalar (:state-prior-scalar td)))]
    (cond-> {:action a :state-belief b :outcome-dist (:q-o pv)
             :outcome-likelihood rows :next-state-belief b-next
             :fallback? (boolean fallback?) :method method :terms terms}
      dp (assoc :duration (:expected-duration dp)
                :duration-discount (:duration-discount dp)))))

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
    (when-not (and (finite-number? gamma) (<= 0.0 gamma 1.0))
      (throw (ex-info "EFE :gamma must be in [0,1]"
                      {:error :invalid-efe-input :gamma gamma})))
    (when-not (and (finite-number? temp) (pos? temp))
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
    (check-vector :state-belief (:state-belief opts) S)
    :else (vec (repeat (long S) (/ 1.0 (double S))))))

(defn- rollout-setup [model opts]
  (let [A (long (:actions model))
        S (long (:states model))
        O (long (:outcomes model))
        {:keys [horizon gamma temp beam-width]} (rollout-scalars opts)
        prefs (check-vector :preferences (:preferences opts) O)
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
                :top-down :state-prior-scalar]))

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
        margin (- (apply max total-efes) (apply min total-efes))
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
