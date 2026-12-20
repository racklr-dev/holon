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
  (:require [holon.agent.preference :as preference]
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

(defn- dirichlet-row-novelty
  "Expected parameter information gain about one outcome Dirichlet row from
  one additional outcome draw: H(Q(o)) - E_theta[H(P(o|theta))] using the
  closed-form Dirichlet expected entropy. Positive for uncertain/untried
  rows, decaying with concentration."
  ^double [model action state]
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
        base (* (+ (* a S) s) O)
        alphas (vec (for [o (range O)]
                      (+ prior (double (nth (:outcome-counts model) (+ base o))))))
        total (reduce + 0.0 alphas)
        q (mapv #(/ (double %) total) alphas)
        h (preference/entropy q)
        psi-total (digamma (+ total 1.0))
        e-term (reduce + 0.0
                       (for [o (range O)
                             :let [qo (double (nth q o))
                                   ao (double (nth alphas o))]]
                         (* qo (- (digamma (+ ao 1.0)) psi-total))))
        v (+ h e-term)]
    (max 0.0 v)))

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

(defn- step-efe-prepared
  [prep action state-belief preferences opts]
  (let [A (long (:actions prep))
        S (long (:states prep))
        O (long (:outcomes prep))
        a (long action)
        _ (when-not (and (>= a 0) (< a A))
            (throw (ex-info "EFE action out of range"
                            {:error :invalid-efe-input :action action :actions A})))
        b (check-vector :state-belief state-belief S)
        _ (when-not (every? #(>= (double %) 0.0) b)
            (throw (ex-info "state-belief must be non-negative"
                            {:error :invalid-efe-input :state-belief state-belief})))
        bsum (reduce + 0.0 b)
        _ (when-not (> bsum 0.0)
            (throw (ex-info "state-belief must have positive mass"
                            {:error :invalid-efe-input :state-belief state-belief})))
        b (mapv #(/ (double %) bsum) b)
        prefs (check-vector :preferences preferences O)
        beta (double (or (:beta opts) default-beta))
        scaled-prefs (mapv #(* beta (double %)) prefs)
        rows (get-in prep [:outcome-likelihoods a])
        tm (get-in prep [:transition-matrices a])
        novs (get-in prep [:parameter-novelty a])
        q-o (vec (for [o (range O)]
                   (reduce + 0.0
                           (for [s (range S)]
                             (* (double (nth b s))
                                (double (nth (nth rows s) o)))))))
        q-o-sum (reduce + 0.0 q-o)
        q-o (mapv #(/ (double %) (if (pos? q-o-sum) q-o-sum 1.0)) q-o)
        p-g (preference-distribution prefs beta)
        exp-util (preference/expected-utility q-o scaled-prefs)
        pragmatic-cost (- (double exp-util))
        info-gain (preference/info-gain rows b)
        risk (kl-divergence q-o p-g)
        ambiguity (reduce + 0.0
                          (for [s (range S)]
                            (* (double (nth b s))
                               (preference/entropy (nth rows s)))))
        entropy-q (preference/entropy q-o)
        rw (double (or (:risk-weight opts) 1.0))
        iw (double (or (:info-gain-weight opts) 1.0))
        cw (double (or (:cost-weight opts) 1.0))
        intw (double (or (:intrinsic-weight opts) 1.0))
        pw (double (or (:parameter-novelty-weight opts)
                       default-parameter-novelty-weight))
        _ (when-not (and (finite-number? rw) (finite-number? iw)
                         (finite-number? cw) (finite-number? intw)
                         (finite-number? pw)
                         (>= rw 0.0) (>= iw 0.0) (>= cw 0.0)
                         (>= intw 0.0) (>= pw 0.0))
            (throw (ex-info "EFE term weights must be finite non-negative"
                            {:error :invalid-efe-input})))
        cost (cost-of-action (:costs opts) a A)
        intrinsic (cond
                    (nil? (:intrinsic-bonus opts)) 0.0
                    (map? (:intrinsic-bonus opts))
                    (double (get (:intrinsic-bonus opts) a 0.0))
                    (sequential? (:intrinsic-bonus opts))
                    (double (get (vec (:intrinsic-bonus opts)) a 0.0))
                    :else (throw (ex-info "EFE :intrinsic-bonus must be a map or vector"
                                          {:error :invalid-efe-input})))
        _ (when-not (and (finite-number? intrinsic) (>= intrinsic 0.0))
            (throw (ex-info "EFE intrinsic bonus must be finite non-negative"
                            {:error :invalid-efe-input :action a :bonus intrinsic})))
        min-obs (long (or (:min-observations opts) 1))
        fallback? (or (true? (:fallback? opts))
                      (< (long (:observations prep 0)) min-obs))
        latent-efe (if fallback?
                     pragmatic-cost
                     (- (* rw pragmatic-cost) (* iw info-gain)))
        param-novelty (if fallback?
                        0.0
                        (reduce + 0.0
                                (for [s (range S)]
                                  (* (double (nth b s))
                                     (double (nth novs s))))))
        total-efe (+ latent-efe (* cw cost) (- (* pw param-novelty))
                      (- (* intw intrinsic)))
        method (if fallback? :posterior-payoff
                   :latent-state-risk-ambiguity-info-gain)
        b-next (vec (for [sp (range S)]
                      (reduce + 0.0
                              (for [s (range S)]
                                (* (double (nth b s))
                                   (double (nth (nth tm s) sp)))))))]
    {:action a
     :state-belief b
     :outcome-dist q-o
     :outcome-likelihood rows
     :next-state-belief b-next
     :fallback? (boolean fallback?)
     :method method
     :terms {:expected-utility (double exp-util)
             :pragmatic-cost pragmatic-cost
             :risk risk
             :ambiguity ambiguity
             :info-gain info-gain
             :parameter-novelty param-novelty
             :kl risk
             :entropy entropy-q
             :cost cost
             :intrinsic-bonus intrinsic
             :efe latent-efe
             :total-efe total-efe
             :fallback? (boolean fallback?)
             :method method}}))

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

(defn- beam-best-continuation
  "Beam search for the minimum cumulative total-EFE continuation sequence
  over `remaining` steps. With :beam-width >= branching width this is exact.
  Continuation steps strip the root :intrinsic-bonus so it applies only at
  depth zero; deeper steps rely on model information gain/parameter novelty."
  [prep b remaining cont-actions prefs opts gamma ^long beam-width]
  (if (<= (long remaining) 0)
    {:total 0.0 :sequence [] :steps [] :evaluated 0}
    (loop [depth 0
           beam [{:state b :total 0.0 :sequence [] :steps []}]
           gamma-pow 1.0
           evaluated 0]
      (if (= (long depth) (long remaining))
        (best-beam-result beam evaluated)
        (let [nodes (vec
                     (for [path beam
                           a cont-actions
                           :let [step (step-efe-prepared prep a (:state path) prefs
                                                         (dissoc opts :intrinsic-bonus))
                                 terms (:terms step)
                                 total (+ (double (:total path))
                                          (* gamma-pow (double (:total-efe terms))))]]
                       {:state (:next-state-belief step)
                        :total total
                        :sequence (conj (:sequence path) a)
                        :steps (conj (:steps path) step)}))
              beam' (ordered-beam nodes beam-width)]
          (recur (inc (long depth)) beam' (* gamma-pow gamma)
                 (+ (long evaluated) (count nodes))))))))

(defn rollout
  "Recursive/beam EFE action rollout. Options: :state or :state-belief,
  :actions (candidate root actions; default all), :continuation-actions
  (default all), :horizon (2..5, default 3), :gamma (default 0.95),
  :preferences (log-preference vector C_g), :beta, :costs, :cost-weight,
  :intrinsic-weight, :intrinsic-bonus,
  :risk-weight, :info-gain-weight, :parameter-novelty-weight,
  :intrinsic-weight, :intrinsic-bonus, :planning-temperature, :beam-width (default 4; larger is more exact).
  Returns scored candidates, chosen action, traces, entropy-based
  :uncertainty, score margin, :beam-width and :evaluated-steps."
  [model opts]
  (let [A (long (:actions model))
        S (long (:states model))
        O (long (:outcomes model))
        horizon (validate-horizon (or (:horizon opts) default-horizon))
        gamma (double (or (:gamma opts) default-gamma))
        temp (double (or (:planning-temperature opts) default-planning-temperature))
        beam-width (validate-beam-width (or (:beam-width opts) default-beam-width))
        _ (when-not (and (finite-number? gamma) (<= 0.0 gamma 1.0))
            (throw (ex-info "EFE :gamma must be in [0,1]"
                            {:error :invalid-efe-input :gamma gamma})))
        _ (when-not (and (finite-number? temp) (pos? temp))
            (throw (ex-info "EFE :planning-temperature must be positive"
                            {:error :invalid-efe-input :planning-temperature temp})))
        prefs (check-vector :preferences (:preferences opts) O)
        actions (vec (sort (distinct (map long
                                          (or (:actions opts) (range A))))))
        _ (when (empty? actions)
            (throw (ex-info "EFE requires at least one candidate action"
                            {:error :invalid-efe-input})))
        _ (doseq [a actions]
            (when-not (and (>= a 0) (< a A))
              (throw (ex-info "EFE candidate action out of range"
                              {:error :invalid-efe-input :action a :actions A}))))
        cont-actions (vec (sort (distinct (map long
                                                (or (:continuation-actions opts)
                                                    (range A))))))
        _ (when (empty? cont-actions)
            (throw (ex-info "EFE requires at least one continuation action"
                            {:error :invalid-efe-input})))
        _ (doseq [a cont-actions]
            (when-not (and (>= a 0) (< a A))
              (throw (ex-info "EFE continuation action out of range"
                              {:error :invalid-efe-input :action a :actions A}))))
        b (cond
            (contains? opts :state)
            (let [s (long (:state opts))]
              (when-not (and (>= s 0) (< s S))
                (throw (ex-info "EFE :state out of range"
                                {:error :invalid-efe-input :state s :states S})))
              (mapv #(if (= (long %) s) 1.0 0.0) (range S)))
            (contains? opts :state-belief)
            (check-vector :state-belief (:state-belief opts) S)
            :else (vec (repeat S (/ 1.0 (double S)))))
        prep (prepare-model model)
        evaluated (volatile! 0)
        candidates
        (into {}
              (for [a actions]
                (let [step (step-efe-prepared prep a b prefs opts)
                      cont (beam-best-continuation
                            prep (:next-state-belief step) (dec horizon)
                            cont-actions prefs opts gamma beam-width)
                      _ (vswap! evaluated + (inc (long (:evaluated cont))))
                      total (+ (double (get-in step [:terms :total-efe]))
                               (* gamma (double (:total cont))))
                      score (- total)
                      sequence (into [a] (:sequence cont))
                      all-steps (into [step] (:steps cont))]
                  [a {:action a
                      :efe total
                      :score score
                      :terms (get-in step [:terms])
                      :step-terms (mapv (fn [st] (select-keys (:terms st)
                                                             [:expected-utility
                                                              :pragmatic-cost :risk
                                                              :ambiguity :info-gain
                                                              :parameter-novelty
                                                              :cost :efe :total-efe]))
                                        all-steps)
                      :continuation sequence
                      :method (:method step)
                      :fallback? (boolean (or (:fallback? step)
                                              (some #(:fallback? %) (:steps cont))))
                      :step-methods (mapv #(:method %) all-steps)
                      :rollout-depth (count sequence)
                      :evaluated-steps (inc (long (:evaluated cont)))
                      :trace (mapv (fn [st] {:action (:action st)
                                             :terms (:terms st)
                                             :state-belief (:state-belief st)
                                             :next-state-belief (:next-state-belief st)
                                             :outcome-dist (:outcome-dist st)})
                                   all-steps)}])))
        ordered-scores (vec (sort-by (fn [[a _]] (long a)) candidates))
        chosen-entry (reduce (fn [best entry]
                               (if (> (double (get-in entry [1 :score]))
                                      (double (get-in best [1 :score])))
                                 entry best))
                             (first ordered-scores) (rest ordered-scores))
        chosen (long (first chosen-entry))
        total-efes (mapv (fn [[a _]] (double (get-in candidates [a :efe])))
                         ordered-scores)
        min-e (apply min total-efes)
        max-e (apply max total-efes)
        margin (- max-e min-e)
        score-arr (double-array (mapv #(- (double %)) total-efes))
        scaled (double-array (mapv #(/ (double %) temp) score-arr))
        n (count actions)
        probs (vec (numeric/softmax-region n scaled))
        entropy (preference/entropy probs)
        norm-entropy (if (<= n 1)
                       0.0
                       (/ entropy (Math/log (double n))))
        uncertainty (max 0.0 (min 1.0 norm-entropy))]
    {:method :recursive-efe-rollout
     :fallback? (boolean (some #(get-in % [1 :fallback?]) ordered-scores))
     :step-methods (vec (sort (distinct (mapcat #(get-in % [1 :step-methods]) ordered-scores))))
     :horizon horizon
     :beam-width beam-width
     :evaluated-steps @evaluated
     :gamma gamma
     :preferences prefs
     :state-belief b
     :candidate-scores candidates
     :scores (into {} (map (fn [[a v]] [a (:score v)]) ordered-scores))
     :efes (into {} (map (fn [[a v]] [a (:efe v)]) ordered-scores))
     :chosen chosen
     :action chosen
     :margin margin
     :entropy entropy
     :uncertainty uncertainty
     :action-probs (into {} (map (fn [a p] [a p]) actions probs))}))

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
