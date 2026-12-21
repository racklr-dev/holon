(ns holon.region.belief
  "Per-region Bayesian belief channel nodes with frozen v1 conjugate
  likelihoods/priors, O(1) updates, predictive statistics, schema-safe combine,
  transfer/archive, and forecast-ledger hooks."
  (:require [holon.canonical :as canon]
            [holon.region.schema :as schema]
            [holon.region.input :as input]
            [holon.region.calibration :as cal]
            [holon.lattice.ledger :as ledger]))

(def default-forget 0.99)
(def default-shock-discount 0.25)

(defn- valid-rho [rho]
  (let [r (double rho)]
    (when-not (and (number? rho) (== r r) (<= 0.0 r 1.0))
      (throw (ex-info "belief forgetting factor must be in [0,1]"
                      {:forget rho})))
    r))

(defn forget-node
  "Exponentially discount a channel node's sufficient statistics toward its
  prior by factor `rho` in [0,1] (1 = unchanged). Does not add an outcome."
  [node rho]
  (let [r (valid-rho rho)]
    (if (== r 1.0)
      node
      (case (:type node)
        :count
        (if (and (zero? (double (get node :sum-counts 0.0)))
                 (zero? (double (get node :exposure 0.0))))
          node
          (assoc node
                 :sum-counts (* r (double (get node :sum-counts 0.0)))
                 :exposure (* r (double (get node :exposure 0.0)))))
        :binary
        (if (and (zero? (double (get node :successes 0)))
                 (zero? (double (get node :failures 0))))
          node
          (assoc node
                 :successes (* r (double (get node :successes 0)))
                 :failures (* r (double (get node :failures 0)))))
        (:categorical :binned)
        (if (every? zero? (:counts node))
          node
          (assoc node :counts (mapv #(* r (double %)) (:counts node))))
        (throw (ex-info "cannot forget non-channel node" {:error :invalid-node}))))))

(defn shock-discount
  "Temper a channel node's accumulated posterior evidence toward the prior
  after a calibration shock; returns the discounted node."
  [node factor]
  (forget-node node factor))

(defn make-channel-node
  "Create a channel node from a channel schema map (or schema record)."
  [{:keys [channel-id type K prior support-bins bin-edges] :as ch}]
  (let [K (long (or K 1))
        sch (schema/channel-schema (assoc ch :channel-id (or channel-id (:channel-id ch))))
        sch (update sch :support-bins #(vec (or % [{:lo 0 :hi :inf}])))]
    (case type
      :count {:schema sch :type :count :channel-id (:channel-id sch) :K K
              :prior {:alpha (double (or (:alpha prior) 1.0))
                      :beta (double (or (:beta prior) 1.0))}
              :sum-counts 0.0 :exposure 0.0
              :source-weights {} :forecast-ledger-id nil :archived? false}
      :binary {:schema sch :type :binary :channel-id (:channel-id sch) :K K
               :prior {:alpha (double (or (:alpha prior) 1.0))
                       :beta (double (or (:beta prior) 1.0))}
               :successes 0 :failures 0
               :source-weights {} :forecast-ledger-id nil :archived? false}
      (:categorical :binned)
      {:schema sch :type type :channel-id (:channel-id sch) :K K
       :prior (vec (or (when (sequential? prior) prior)
                       (when (map? prior) nil)
                       (repeat K 1.0)))
       :counts (vec (repeat K 0))
       :source-weights {} :forecast-ledger-id nil :archived? false}
      (throw (ex-info "unsupported channel type" {:error :invalid-channel :type type})))))

(defn meta-node
  [region-id]
  {:type :meta :region-id region-id :schema {:schema-version 1 :kind :meta}
   :n-samples 0 :source-weights {}})

(defn update-node
  "Observe one outcome on a channel node; returns updated node. O(1).
  3-arity applies exponential forgetting factor `rho` in [0,1] to the old
  sufficient statistics before adding the new outcome; 2-arity is additive
  (rho=1) for the frozen v1 conjugate contract."
  ([node outcome] (update-node node outcome 1.0))
  ([node outcome rho]
   (let [r (valid-rho rho)
         o outcome
         base (if (== r 1.0) node (forget-node node r))]
     (case (:type node)
       :count
       (do
         (when-not (and (number? o) (>= (double o) 0.0))
           (throw (ex-info "count outcome must be non-negative" {:error :invalid-outcome :outcome o})))
         (let [c (double o)]
           (assoc base
                  :sum-counts (+ (double (get base :sum-counts 0.0)) c)
                  :exposure (+ (double (get base :exposure 0.0)) 1.0))))
       :binary
       (let [b (cond
                 (or (= o true) (= o 1) (= o 1.0)) 1
                 (or (= o false) (= o 0) (= o 0.0)) 0
                 :else nil)]
         (when (nil? b)
           (throw (ex-info "binary outcome must be 0/1" {:error :invalid-outcome :outcome o})))
         (if (= b 1)
           (assoc base :successes (inc (get base :successes 0)))
           (assoc base :failures (inc (get base :failures 0)))))
       (:categorical :binned)
       (let [k (long o)]
         (when-not (and (>= k 0) (< k (long (:K node))))
           (throw (ex-info "outcome outside declared support"
                           {:error :invalid-outcome :outcome o :K (:K node)})))
         (assoc base :counts (update (:counts base) k inc)))
       (throw (ex-info "cannot update non-channel node" {:error :invalid-node}))))))

(defn predictive
  "Posterior predictive distribution over declared outcomes/bins."
  [node]
  (case (:type node)
    :count
    (let [a (+ (double (:sum-counts node)) (double (get-in node [:prior :alpha] 1.0)))
          b (+ (double (:exposure node)) (double (get-in node [:prior :beta] 1.0)))
          mean (/ a b)
          var (+ mean (/ mean (max b 1e-12)))]
      {:type :negative-binomial :params {:alpha a :beta b}
       :support (vec (:support-bins (:schema node)))
       :mean mean :variance var})
    :binary
    (let [a (+ (double (get node :successes 0)) (double (get-in node [:prior :alpha] 1.0)))
          b (+ (double (get node :failures 0)) (double (get-in node [:prior :beta] 1.0)))
          p (/ a (+ a b))]
      {:type :beta-binomial :params {:alpha a :beta b}
       :support [{:outcome 0 :prob (- 1.0 p)} {:outcome 1 :prob p}]
       :mean p :variance (/ (* p (- 1.0 p)) (+ a b 1.0))})
    (:categorical :binned)
    (let [K (long (:K node))
          cs (mapv (fn [i] (+ (double (get-in node [:counts i] 0))
                              (double (get-in node [:prior i] 1.0)))) (range K))
          tot (reduce + 0.0 cs)
          qs (mapv #(/ (double %) tot) cs)
          mean (reduce + 0.0 (map * qs (range K)))
          ex2 (reduce + 0.0 (map (fn [i q] (* q i i)) (range K) qs))
          var (- ex2 (* mean mean))]
      {:type :dirichlet-multinomial :params {:alpha cs}
       :support (vec (or (:support-bins (:schema node))
                         (mapv (fn [i] {:outcome i}) (range K))))
       :mean mean :variance var :probs qs})
    (throw (ex-info "unknown node type" {:error :invalid-node}))))

(defn predictive-probs
  "Probability vector over declared discrete outcomes/bins for K>=2."
  [node]
  (case (:type node)
    :binary (let [p (:mean (predictive node))] [(- 1.0 p) p])
    (:categorical :binned) (:probs (predictive node))
    :count (let [{:keys [mean variance]} (predictive node)] [1.0])
    [1.0]))

(defn precision-norm [node]
  (let [K (long (:K node))]
    (if (<= K 1)
      1.0
      (cal/precision-norm (predictive-probs node) K))))

(defn uncertainty [node] (:variance (predictive node)))
(defn source-weights [node] (or (:source-weights node) {}))
(defn regime [node] (or (:regime node) {:flag :stable :probability 1.0}))
(defn schema-of [node] (:schema node))

(defn compatible?
  "Digest equality plus full canonical schema equality (collision guard)."
  [a b]
  (let [sa (:schema a) sb (:schema b)
        ha (schema/digest sa) hb (schema/digest sb)]
    (and (= ha hb) (schema/full-equal? sa sb))))

(defn combine-nodes
  "Combine two compatible nodes additively; returns [combined-node or nil, status]."
  [a b]
  (if-not (and (= (:type a) (:type b)) (= (:channel-id a) (:channel-id b))
               (compatible? a b))
    [nil :incompatible]
    (case (:type a)
      :count
      (let [n (assoc a :sum-counts (+ (double (:sum-counts a)) (double (:sum-counts b)))
                     :exposure (+ (double (:exposure a)) (double (:exposure b)))
                     :source-weights (merge-with + (or (:source-weights a) {})
                                                 (or (:source-weights b) {})))]
        [n :combined])
      :binary
      [(assoc a :successes (+ (:successes a) (:successes b))
              :failures (+ (:failures a) (:failures b))) :combined]
      (:categorical :binned)
      [(assoc a :counts (mapv + (:counts a) (:counts b))) :combined])))

(defn archive-node [node]
  (assoc node :archived? true :active? false))

(defn issue-forecast
  "Issue a forecast-ledger entry for binary prediction prob; returns [node ledger id]."
  [node ledger-prob ledger]
  (let [[ledger' id] (ledger/issue! (or ledger (ledger/make-ledger))
                                    {:prob (double ledger-prob)
                                     :node (:channel-id node)
                                     :channel (:channel-id node)
                                     :meta {:node-type (:type node)}})]
    [(assoc node :forecast-ledger-id id) ledger' id]))

(defn resolve-forecast [node ledger id outcome]
  [(assoc node :forecast-ledger-id nil) (ledger/resolve! ledger id outcome)])

(defn lazy-attach
  "Attach a fresh prior node to channels map at first observation (same epoch)."
  [channels channel-schema-map]
  (let [cid (:channel-id channel-schema-map)]
    (if (contains? channels cid)
      channels
      (assoc channels cid (make-channel-node channel-schema-map)))))

;; --- action-conditioned transition/outcome belief model ---------------------

(def action-model-schema-version 1)
(def prepared-cache-key ::prepared-cache)

(defn prepared-cache-holder [model]
  (get (meta model) prepared-cache-key))

(defn with-prepared-cache [model prep]
  (with-meta model (assoc (meta model) prepared-cache-key (volatile! prep))))

(defn reset-prepared-cache [model]
  (with-prepared-cache model nil))

(defn- validate-action-model-extras!
  [{:keys [states active-state-indices novelty-prior]}]
  (when (some? active-state-indices)
    (let [S (long states)
          idxs (vec active-state-indices)]
      (when-not (and (every? #(and (integer? %) (<= 0 (long %) (dec S))) idxs)
                     (= (count idxs) (count (distinct idxs))))
        (throw (ex-info "action model active-state-indices invalid"
                        {:error :invalid-action-model
                         :active-state-indices active-state-indices})))))
  (when (some? novelty-prior)
    (when-not (and (canon/finite-number? novelty-prior)
                   (pos? (double novelty-prior)))
      (throw (ex-info "action model novelty-prior must be positive finite"
                      {:error :invalid-action-model :novelty-prior novelty-prior}))))
  true)

(defn set-active-state-indices [model indices]
  (let [idxs (vec (sort (distinct (map long indices))))]
    (validate-action-model-extras! {:states (:states model)
                                    :active-state-indices idxs})
    (if (= idxs (:active-state-indices model))
      model
      (reset-prepared-cache (assoc model :active-state-indices idxs)))))

(defn- action-model-int [label x]
  (when-not (and (integer? x) (pos? (long x)))
    (throw (ex-info (str "action model " label " must be a positive integer")
                    {:error :invalid-action-model :field label :value x})))
  (long x))

(defn make-action-model
  "Create a generic action-conditioned discrete belief model with
  transition likelihoods P(s'|s,a) and outcome likelihoods P(o|s,a) as
  Dirichlet-Multinomial count tables (`:transition-counts` and
  `:outcome-counts`) with symmetric prior `:prior` and exponential
  `:forget`. Default-off opt-in helper; EDN-safe."
  [{:keys [actions states outcomes prior forget active-state-indices novelty-prior]
    :or {prior 1.0 forget default-forget}}]
  (let [A (action-model-int :actions actions)
        S (action-model-int :states states)
        O (action-model-int :outcomes outcomes)
        p (double prior)
        r (double forget)]
    (when-not (and (number? prior) (== p p) (> p 0.0)
                   (< (Math/abs p) Double/POSITIVE_INFINITY))
      (throw (ex-info "action model :prior must be a positive finite number"
                      {:error :invalid-action-model :prior prior})))
    (when-not (and (number? forget) (== r r) (<= 0.0 r 1.0))
      (throw (ex-info "action model :forget must be in [0,1]"
                      {:error :invalid-action-model :forget forget})))
    (validate-action-model-extras! {:states S :active-state-indices active-state-indices
                                    :novelty-prior novelty-prior})
    (-> {:schema-version action-model-schema-version
         :type :action-model
         :actions A :states S :outcomes O
         :prior p :forget r
         :transition-counts (vec (repeat (* A S S) 0.0))
         :outcome-counts (vec (repeat (* A S O) 0.0))
         :observations 0}
        (cond-> (some? active-state-indices)
          (assoc :active-state-indices
                 (vec (sort (distinct (map long active-state-indices))))))
        (cond-> (some? novelty-prior)
          (assoc :novelty-prior (double novelty-prior)))
        (with-meta {prepared-cache-key (volatile! nil)}))))

(defn- check-action-model [model]
  (when-not (and (map? model) (= :action-model (:type model)))
    (throw (ex-info "expected an action model" {:error :invalid-action-model})))
  (when-not (= action-model-schema-version (:schema-version model))
    (throw (ex-info "unsupported action model schema version"
                    {:error :invalid-action-model
                     :schema-version (:schema-version model)})))
  (validate-action-model-extras! model)
  model)

(defn validate-action-model
  "Validate and return an action model map; throws on malformed input."
  [model]
  (check-action-model model))

(defn- check-action-model-indices [model action state outcome]
  (check-action-model model)
  (let [A (long (:actions model))
        S (long (:states model))
        O (long (:outcomes model))
        a (long action) s (long state) o (long outcome)]
    (when-not (and (>= a 0) (< a A))
      (throw (ex-info "action model action out of range"
                      {:error :invalid-action-model :action action :actions A})))
    (when-not (and (>= s 0) (< s S))
      (throw (ex-info "action model state out of range"
                      {:error :invalid-action-model :state state :states S})))
    (when-not (and (>= o 0) (< o O))
      (throw (ex-info "action model outcome out of range"
                      {:error :invalid-action-model :outcome outcome :outcomes O})))
    [a s o]))

(defn- refresh-updated-cache [model old-model action state]
  (let [holder (prepared-cache-holder old-model)
        prep (when holder @holder)]
    (if (and holder prep)
      (if-let [updater (resolve 'holon.agent.efe/update-prepared-cache)]
        (updater {:model model :prep prep :action action :state state})
        (reset-prepared-cache model))
      (with-prepared-cache model nil))))

(defn- union-active-indices [model s s']
  (when (contains? model :active-state-indices)
    (vec (sort (distinct (conj (vec (:active-state-indices model)) s s'))))))

(defn action-model-update
  "Observe one action-conditioned transition and outcome:
  (s, a) -> (s', o). Existing counts decay by :forget before the new counts
  are incremented. When :active-state-indices is tracked, union state and
  next-state into the active set and reset the prepared cache on change;
  otherwise refresh the cached row incrementally."
  [model action state next-state outcome]
  (let [[a s o] (check-action-model-indices model action state outcome)
        S (long (:states model))
        O (long (:outcomes model))
        s' (long next-state)]
    (when-not (and (>= s' 0) (< s' S))
      (throw (ex-info "action model next-state out of range"
                      {:error :invalid-action-model :next-state next-state :states S})))
    (let [r (double (:forget model))
          tc (:transition-counts model)
          oc (:outcome-counts model)
          t-base (* (+ (* a S) s) S)
          o-base (* (+ (* a S) s) O)
          tidx (+ t-base s')
          oidx (+ o-base o)
          tc' (if (== r 1.0)
                tc
                (reduce (fn [v sp]
                          (let [idx (+ t-base (long sp))]
                            (assoc v idx (* r (double (nth v idx))))))
                        tc (range S)))
          oc' (if (== r 1.0)
                oc
                (reduce (fn [v k]
                          (let [idx (+ o-base (long k))]
                            (assoc v idx (* r (double (nth v idx))))))
                        oc (range O)))
          updated (assoc model
                         :transition-counts (assoc tc' tidx (inc (double (nth tc' tidx))))
                         :outcome-counts (assoc oc' oidx (inc (double (nth oc' oidx))))
                         :observations (inc (long (:observations model 0))))
          active' (union-active-indices model s s')]
      (if (and active' (not= active' (:active-state-indices model)))
        (reset-prepared-cache (assoc updated :active-state-indices active'))
        (refresh-updated-cache updated model a s)))))

(defn forget-action-model
  "Discount all action-model counts by factor in [0,1]."
  [model factor]
  (check-action-model model)
  (let [r (double factor)]
    (when-not (and (number? factor) (== r r) (<= 0.0 r 1.0))
      (throw (ex-info "action model forgetting factor must be in [0,1]"
                      {:error :invalid-action-model :factor factor})))
    (if (== r 1.0)
      model
      (reset-prepared-cache
       (assoc model
              :transition-counts (mapv #(* r (double %)) (:transition-counts model))
              :outcome-counts (mapv #(* r (double %)) (:outcome-counts model)))))))

(defn shock-discount-action-model
  "Temper all action transition/outcome counts after an explicit whole-model
  shock. Prefer shock-discount-action-model-row for scoped shocks."
  [model factor]
  (forget-action-model model factor))

(defn shock-discount-action-model-row
  "Shock-discount only the visited (action, state) transition/outcome rows,
  leaving unrelated states/actions untouched."
  [model factor action state]
  (check-action-model model)
  (let [[a s _] (check-action-model-indices model action state 0)
        r (double factor)
        _ (when-not (and (number? factor) (== r r) (<= 0.0 r 1.0))
            (throw (ex-info "action model shock factor must be in [0,1]"
                            {:error :invalid-action-model :factor factor})))
        S (long (:states model)) O (long (:outcomes model))
        t-base (* (+ (* a S) s) S)
        o-base (* (+ (* a S) s) O)]
    (if (== r 1.0)
      model
      (reset-prepared-cache
       (assoc model
              :transition-counts
              (reduce (fn [v sp] (let [idx (+ t-base (long sp))]
                                   (assoc v idx (* r (double (nth v idx))))))
                      (:transition-counts model) (range S))
              :outcome-counts
              (reduce (fn [v k] (let [idx (+ o-base (long k))]
                                  (assoc v idx (* r (double (nth v idx))))))
                      (:outcome-counts model) (range O)))))))

(defn compatible-action-models?
  [a b]
  (and (check-action-model a) (check-action-model b)
       (= (:schema-version a) (:schema-version b))
       (= (:actions a) (:actions b))
       (= (:states a) (:states b))
       (= (:outcomes a) (:outcomes b))
       (= (:prior a) (:prior b))
       (= (:forget a) (:forget b))
       (= (:active-state-indices a) (:active-state-indices b))
       (= (:novelty-prior a) (:novelty-prior b))))

(defn combine-action-models
  "Combine two compatible action models additively; returns [model status]."
  [a b]
  (if-not (compatible-action-models? a b)
    [nil :incompatible]
    [(reset-prepared-cache
      (assoc a
             :transition-counts (mapv + (:transition-counts a) (:transition-counts b))
             :outcome-counts (mapv + (:outcome-counts a) (:outcome-counts b))
             :observations (+ (long (:observations a 0))
                              (long (:observations b 0)))))
     :combined]))

(defn- dirichlet-probs [counts prior offset n]
  (canon/dirichlet-vector counts (double prior) (long offset) (long n)))

(defn- active-transition-probs [model ^long offset]
  (let [S (long (:states model)) prior (double (:prior model))
        counts (:transition-counts model) active (:active-state-indices model)
        counted (for [i (range S) :when (not (zero? (double (nth counts (+ offset i)))))]
                  i)
        active-set (into (set active) counted) na (count active-set)
        unseen (- S na)
        active-sum (reduce + 0.0
                           (for [i active-set]
                             (double (nth counts (+ offset i)))))
        novelty (double (or (:novelty-prior model) prior))
        denom (+ (* na prior) (if (pos? unseen) novelty 0.0) active-sum)
        unseen-each (if (pos? unseen)
                      (/ (/ novelty (double unseen)) denom) 0.0)]
    (vec (for [i (range S)]
           (if (contains? active-set i)
             (/ (+ prior (double (nth counts (+ offset i)))) denom)
             unseen-each)))))

(defn- transition-row-probs [model ^long offset]
  (if (some? (:active-state-indices model))
    (active-transition-probs model offset)
    (dirichlet-probs (:transition-counts model) (double (:prior model))
                     offset (long (:states model)))))

(defn- action-predictive-probs
  "Posterior predictive vector for :transition (P(s'|s,a)) or :outcome
  (P(o|s,a)) under the action model."
  [model action state kind]
  (let [[a s _] (check-action-model-indices model action state 0)
        S (long (:states model))
        O (long (:outcomes model))]
    (if (= kind :transition)
      (transition-row-probs model (* (+ (* a S) s) S))
      (dirichlet-probs (:outcome-counts model) (:prior model)
                       (* (+ (* a S) s) O) O))))

(defn transition-probs
  "Posterior predictive P(s'|s,a) vector over next states."
  [model action state]
  (action-predictive-probs model action state :transition))

(defn outcome-probs
  "Posterior predictive P(o|s,a) vector over outcomes."
  [model action state]
  (action-predictive-probs model action state :outcome))

(defn- likelihood-matrix
  "Rows over states for `kind` likelihood (:transition or :outcome)."
  [model action kind]
  (check-action-model model)
  (mapv #(action-predictive-probs model action % kind)
        (range (long (:states model)))))

(defn action-transition-matrix
  "Transition probability matrix [state][next-state] under `action`."
  [model action]
  (likelihood-matrix model action :transition))

(defn action-outcome-likelihood
  "Outcome likelihood rows [state][outcome] under `action`."
  [model action]
  (likelihood-matrix model action :outcome))
