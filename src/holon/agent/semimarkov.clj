(ns holon.agent.semimarkov
  "Generic sparse option-indexed Semi-Markov belief model.

  Stores only visited (state, option) rows keyed by external state/option IDs
  (no dense A*S*S matrices), with Dirichlet transition/outcome counts over the
  shared grounding outcome schema indices, sparse portal exit distributions,
  and per-(state, option) Gamma-Poisson sojourn duration nodes. EDN-safe,
  deterministic pure updates, opt-in/default-off."
  (:require [clojure.edn :as edn]
            [holon.agent.conjugate :as conj]))

(set! *unchecked-math* true)

(def schema-version 1)
(def defaults
  {:outcomes 1
   :max-degree 8
   :prior 1.0
   :forget 0.99
   :duration-prior {:shape 1.0 :rate 1.0}})

(defn- bad! [msg data]
  (throw (ex-info msg (merge {:error :invalid-semimarkov} data))))

(declare forget-duration)

(defn- canonical-key [x] (pr-str x))

(defn- sort-canonical [xs]
  (vec (sort-by canonical-key (distinct xs))))

(defn option-id
  "Stable EDN option id for kind :stay or :reach."
  [kind source target]
  (case kind
    :stay [:option :stay source]
    :reach [:option :reach source target]
    (bad! "unknown option kind" {:kind kind})))

(defn stay-option-id [source] (option-id :stay source source))
(defn reach-option-id [source target] (option-id :reach source target))

(defn- normalize-duration-prior [dp]
  (let [dp (merge (get defaults :duration-prior) (or dp {}))
        shape (double (:shape dp))
        rate (double (:rate dp))]
    (when-not (and (conj/finite-number? shape) (pos? shape)
                   (conj/finite-number? rate) (pos? rate))
      (bad! "duration prior requires positive finite shape/rate"
            {:duration-prior dp}))
    {:shape shape :rate rate}))

(defn make-model
  "Create a sparse Semi-Markov model. Options: :outcomes positive int,
  :states/:state-universe optional declared state ids, :max-degree positive
  int (default 8), :prior positive finite (default 1.0), :forget in [0,1]
  (default 0.99), :duration-prior {:shape :rate} (default 1/1)."
  ([] (make-model {}))
  ([{:keys [outcomes outcome-schema states state-universe max-degree prior forget duration-prior]
     :or {max-degree 8 prior 1.0 forget 0.99}}]
   (when (and outcome-schema outcomes
              (not= (long outcomes) (long (:size outcome-schema))))
     (bad! "outcomes disagrees with outcome-schema size"
           {:outcomes outcomes :schema-size (:size outcome-schema)}))
   (let [outcomes (or outcomes (some-> outcome-schema :size) 1)
         O (long outcomes)
         md (long max-degree)
         p (double prior)
         r (double forget)
         universe (or state-universe states)
         universe (when (some? universe)
                    (when-not (sequential? universe)
                      (bad! "state universe must be sequential" {:states universe}))
                    (sort-canonical (map identity universe)))
         dp (normalize-duration-prior duration-prior)]
     (when-not (and (integer? outcomes) (pos? O))
       (bad! "outcomes must be a positive integer" {:outcomes outcomes}))
     (when-not (and (integer? max-degree) (pos? md))
       (bad! "max-degree must be a positive integer" {:max-degree max-degree}))
     (when-not (and (conj/finite-number? p) (pos? p))
       (bad! "prior must be positive finite" {:prior prior}))
     (when-not (and (conj/finite-number? r) (<= 0.0 r 1.0))
       (bad! "forget must be in [0,1]" {:forget forget}))
     {:schema-version schema-version
      :type :semi-markov-model
      :max-degree md
      :prior p
      :forget r
      :outcomes O
      :state-universe universe
      :duration-prior dp
      :options {}
      :state-options {}
      :transition-counts {}
      :outcome-counts {}
      :failure-counts {}
      :damage-totals {}
      :portals {}
      :durations {}
      :observations 0})))

(defn- validate-count-map [m label]
  (when-not (map? m)
    (bad! "count row must be a map" {:row label :value m}))
  (doseq [[k v] m]
    (when-not (and (conj/finite-number? v) (>= (double v) 0.0))
      (bad! "count must be finite non-negative" {:row label :key k :value v}))))

(defn- validate-duration-node [node label prior]
  (when-not (map? node)
    (bad! "duration node must be a map" {:row label :value node}))
  (doseq [k [:shape :rate :prior-shape :prior-rate]]
    (let [v (get node k)]
      (when-not (and (conj/finite-number? v) (pos? (double v)))
        (bad! "duration node shape/rate must be positive finite"
              {:row label :key k :value v}))))
  (let [obs (get node :observations 0)]
    (when-not (and (integer? obs) (not (neg? (long obs))))
      (bad! "duration observations must be non-negative integer"
            {:row label :observations obs})))
  (when prior
    (when-not (and (== (double (:prior-shape node))
                       (double (:shape (normalize-duration-prior prior))))
                   (== (double (:prior-rate node))
                       (double (:rate (normalize-duration-prior prior)))))
      (bad! "duration node prior fields disagree with prior"
            {:row label :node node :prior prior})))
  node)

(defn validate-model
  "Validate and return model; throws deterministic :invalid-semimarkov errors."
  [model]
  (when-not (and (map? model)
                 (= schema-version (:schema-version model))
                 (= :semi-markov-model (:type model)))
    (bad! "expected semi-markov model" {:model model}))
  (let [O (long (:outcomes model))
        md (long (:max-degree model))
        p (double (:prior model))
        r (double (:forget model))
        universe (:state-universe model)
        universe-set (when universe (set universe))]
    (when-not (and (integer? (:outcomes model)) (pos? O))
      (bad! "outcomes must be positive integer" {:outcomes (:outcomes model)}))
    (when-not (and (integer? (:max-degree model)) (pos? md))
      (bad! "max-degree must be positive integer" {:max-degree (:max-degree model)}))
    (when-not (and (conj/finite-number? (:prior model)) (pos? p))
      (bad! "prior must be positive finite" {:prior (:prior model)}))
    (when-not (and (conj/finite-number? (:forget model)) (<= 0.0 r 1.0))
      (bad! "forget must be in [0,1]" {:forget (:forget model)}))
    (when (some? universe)
      (when-not (sequential? universe)
        (bad! "state universe must be sequential" {:states universe}))
      (doseq [s universe]
        (when (nil? s) (bad! "state id cannot be nil" {}))))
    (let [dp (normalize-duration-prior (:duration-prior model))]
      (when-not (map? (:duration-prior model))
        (bad! "duration prior must be a map" {:duration-prior (:duration-prior model)}))
      (doseq [[oid opt] (:options model)]
        (when-not (and (vector? oid) (map? opt))
          (bad! "option must have vector id and map record"
                {:option oid :record opt}))
        (when-not (contains? #{:stay :reach} (:kind opt))
          (bad! "option kind invalid" {:option oid :kind (:kind opt)}))
        (when-not (= oid (option-id (:kind opt) (:source opt) (:target opt)))
          (bad! "option id disagrees with record" {:option oid :record opt}))
        (when (and universe-set (not (contains? universe-set (:source opt))))
          (bad! "option source outside state universe" {:option oid}))
        (when (and universe-set (not (contains? universe-set (:target opt))))
          (bad! "option target outside state universe" {:option oid})))
      (doseq [[state opts] (:state-options model)]
        (when-not (sequential? opts)
          (bad! "state options must be a vector" {:state state :options opts}))
        (when (> (count opts) md)
          (bad! "state option count exceeds max-degree"
                {:state state :count (count opts) :max-degree md}))
        (doseq [oid opts]
          (let [opt (get-in model [:options oid])]
            (when-not opt
              (bad! "state option missing from options map"
                    {:state state :option oid}))
            (when-not (= state (:source opt))
              (bad! "state option source mismatch"
                    {:state state :option oid :source (:source opt)})))))
      (doseq [[[state oid] row] (:transition-counts model)]
        (when-not (contains? (:options model) oid)
          (bad! "transition row uses unknown option" {:state state :option oid}))
        (validate-count-map row [:transition state oid])
        (doseq [next-state (keys row)]
          (when (and universe-set (not (contains? universe-set next-state)))
            (bad! "transition target outside state universe"
                  {:state state :option oid :next-state next-state}))))
      (doseq [[[state oid] row] (:outcome-counts model)]
        (when-not (contains? (:options model) oid)
          (bad! "outcome row uses unknown option" {:state state :option oid}))
        (validate-count-map row [:outcome state oid])
        (doseq [o (keys row)]
          (when-not (and (integer? o) (<= 0 (long o) (dec O)))
            (bad! "outcome index out of range"
                  {:state state :option oid :outcome o :outcomes O}))))
      (doseq [[[state oid] v] (:failure-counts model)]
        (when-not (contains? (:options model) oid)
          (bad! "failure row uses unknown option" {:state state :option oid}))
        (when-not (and (conj/finite-number? v) (>= (double v) 0.0))
          (bad! "failure count must be finite non-negative"
                {:state state :option oid :value v})))
      (doseq [[[state oid] v] (:damage-totals model)]
        (when-not (contains? (:options model) oid)
          (bad! "damage row uses unknown option" {:state state :option oid}))
        (when-not (conj/finite-number? v)
          (bad! "damage total must be finite" {:state state :option oid :value v})))
      (doseq [[[source target] row] (:portals model)]
        (when-not (map? row)
          (bad! "portal row must be a map" {:source source :target target}))
        (validate-count-map row [:portal source target]))
      (doseq [[[state oid] node] (:durations model)]
        (when-not (contains? (:options model) oid)
          (bad! "duration row uses unknown option" {:state state :option oid}))
        (validate-duration-node node [:duration state oid] dp))
      (when-not (and (integer? (:observations model 0))
                     (not (neg? (long (:observations model 0)))))
        (bad! "observations must be non-negative integer"
              {:observations (:observations model)}))
      model)))

(defn- model-states [model]
  (let [from-opts (mapcat (fn [[_ o]] [(:source o) (:target o)]) (:options model))
        from-rows (mapcat (fn [[[s _] row]] (cons s (keys row)))
                          (:transition-counts model))
        from-portals (mapcat (fn [[[u v] _]] [u v]) (:portals model))
        all (concat (:state-universe model)
                    (keys (:state-options model))
                    from-opts from-rows from-portals)]
    (sort-canonical all)))

(defn- state-known? [model state]
  (if (some? (:state-universe model))
    (contains? (set (:state-universe model)) state)
    (or (contains? (set (keys (:state-options model))) state)
        (contains? (set (model-states model)) state))))

(defn- check-option! [model state oid]
  (let [opt (get-in model [:options oid])]
    (when-not opt
      (bad! "unknown option" {:option oid}))
    (when-not (= state (:source opt))
      (bad! "option does not belong to state" {:state state :option oid}))
    opt))

(defn available-options
  "Ordered local option ids available in `state` (stay first then reach by
  canonical target order)."
  [model state]
  (vec (get-in model [:state-options state] [])))

(defn set-local-options
  "Set the local relational option set for `state`: stay + reach to each
  distinct adjacent target (excluding state), sorted canonically and capped
  at `:max-degree`. Rows of removed options are pruned to keep sparse storage
  bounded. Returns updated model."
  [model state adjacent]
  (validate-model model)
  (when-not (sequential? adjacent)
    (bad! "adjacent targets must be sequential" {:state state :adjacent adjacent}))
  (when (some? (:state-universe model))
    (when-not (contains? (set (:state-universe model)) state)
      (bad! "unknown state" {:state state})))
  (let [md (long (:max-degree model))
        targets (vec (take (dec md)
                           (sort-canonical (remove #(= state %) adjacent))))
        stay (stay-option-id state)
        new-ids (into [stay]
                      (map #(reach-option-id state %))
                      targets)
        new-opts (into {}
                       (map-indexed
                        (fn [i oid]
                          (if (zero? (long i))
                            [oid {:id oid :kind :stay :source state
                                  :target state :local-index 0}]
                            [oid {:id oid :kind :reach :source state
                                  :target (nth targets (dec (long i)))
                                  :local-index (long i)}])))
                       new-ids)
        old-ids (vec (get-in model [:state-options state] []))
        removed (remove (set new-ids) old-ids)
        old-option-remove (into #{} (remove #(contains? (set new-ids) (first %)))
                                (for [[oid opt] (:options model)
                                      :when (and (= state (:source opt))
                                                 (not (contains? (set new-ids) oid)))]
                                  [oid opt]))
        removed-ids (set (concat removed (keys old-option-remove)))
        remove-targets (set (for [oid removed-ids
                                  :let [opt (get-in model [:options oid])]
                                  :when (= :reach (:kind opt))]
                              (:target opt)))
        keep-targets (set targets)
        drop-map-keys (fn [m]
                        (into {} (remove (fn [[[s oid] _]]
                                           (and (= s state)
                                                (contains? removed-ids oid)))
                                         m)))
        portals (into {}
                      (remove (fn [[[s t] _]]
                                (and (= s state)
                                     (contains? remove-targets t)
                                     (not (contains? keep-targets t))))
                              (:portals model)))]
    (-> model
        (update :options #(merge (apply dissoc % removed-ids) new-opts))
        (assoc-in [:state-options state] new-ids)
        (update :transition-counts drop-map-keys)
        (update :outcome-counts drop-map-keys)
        (update :failure-counts drop-map-keys)
        (update :damage-totals drop-map-keys)
        (update :durations drop-map-keys)
        (assoc :portals portals))))

(defn- row-forget-apply [model state oid ^double factor]
  (let [k [state oid]]
    (-> model
        (update :transition-counts
                (fn [m] (if (contains? m k)
                          (let [row (conj/decay-map (get m k) factor)]
                            (if (empty? row) (dissoc m k) (assoc m k row)))
                          m)))
        (update :outcome-counts
                (fn [m] (if (contains? m k)
                          (let [row (conj/decay-map (get m k) factor)]
                            (if (empty? row) (dissoc m k) (assoc m k row)))
                          m)))
        (update :failure-counts
                (fn [m] (if (contains? m k)
                          (let [v (* factor (double (get m k 0.0)))]
                            (if (> v 0.0) (assoc m k v) (dissoc m k)))
                          m)))
        (update :damage-totals
                (fn [m] (if (contains? m k)
                          (let [v (* factor (double (get m k 0.0)))]
                            (if (not= v 0.0) (assoc m k v) (dissoc m k)))
                          m)))
        (update :durations
                (fn [m] (if-let [node (get m k)]
                          (let [node' (forget-duration node factor)]
                            (assoc m k node'))
                          m))))))

(defn- check-factor [factor label]
  (try
    (conj/check-factor factor label)
    (catch Exception e
      (bad! (str label " factor must be in [0,1]") {:factor factor}))))

(defn forget-row
  "Decay one (state, option) row (transition/outcome/failure/damage and
  duration node toward its prior) by factor in [0,1]."
  [model state oid factor]
  (validate-model model)
  (check-option! model state oid)
  (row-forget-apply model state oid (check-factor factor "forget")))

(defn shock-discount-row
  "Shock-discount one (state, option) row by factor in [0,1]."
  [model state oid factor]
  (validate-model model)
  (check-option! model state oid)
  (row-forget-apply model state oid (check-factor factor "shock")))

(defn- duration-node-default [model]
  (let [{:keys [shape rate]} (:duration-prior model)]
    {:shape (double shape) :rate (double rate)
     :prior-shape (double shape) :prior-rate (double rate)
     :observations 0}))

(defn duration-node
  "Gamma-Poisson duration node for (state, option); returns the prior node
  when no observation has been recorded."
  [model state oid]
  (validate-model model)
  (check-option! model state oid)
  (or (get-in model [:durations [state oid]])
      (duration-node-default model)))

(defn rate-mean
  "Posterior mean of Gamma rate lambda for a duration node: shape/rate."
  [node]
  (when-not (map? node) (bad! "duration node must be a map" {:node node}))
  (/ (double (:shape node)) (double (:rate node))))

(defn rate-variance
  "Posterior variance of Gamma rate lambda: shape/rate^2."
  [node]
  (let [a (double (:shape node)) b (double (:rate node))]
    (/ a (* b b))))

(defn duration-predictive-mean
  "Posterior predictive mean of shifted-Poisson sojourn tau >= 1:
  1 + shape/rate."
  [node]
  (+ 1.0 (rate-mean node)))

(defn duration-predictive-variance
  "Posterior predictive variance of tau = 1 + k: a(b+1)/b^2."
  [node]
  (let [a (double (:shape node)) b (double (:rate node))]
    (/ (* a (+ b 1.0)) (* b b))))

(defn duration-mean
  ([node] (duration-predictive-mean node))
  ([model state oid] (duration-predictive-mean (duration-node model state oid))))

(defn duration-variance
  ([node] (duration-predictive-variance node))
  ([model state oid] (duration-predictive-variance (duration-node model state oid))))

(defn duration-upper-bound
  "Conservative upper bound ceil(mu + quantile*sigma); default quantile 2.0,
  clamped >= 1."
  ([node] (duration-upper-bound node 2.0))
  ([node quantile]
   (when-not (and (conj/finite-number? quantile) (>= (double quantile) 0.0))
     (bad! "upper-bound quantile must be non-negative finite" {:quantile quantile}))
   (let [mu (duration-predictive-mean node)
         sd (Math/sqrt (duration-predictive-variance node))
         ub (long (Math/ceil (+ mu (* (double quantile) sd))))]
     (max 1 ub))))

(defn duration-discount-for
  "Deterministic duration discount gamma^tau for scalar tau >= 1 and
  gamma in [0,1]."
  [tau gamma]
  (when-not (and (conj/finite-number? tau) (>= (double tau) 1.0))
    (bad! "duration must be finite >= 1" {:duration tau}))
  (when-not (and (conj/finite-number? gamma) (<= 0.0 (double gamma) 1.0))
    (bad! "gamma must be in [0,1]" {:gamma gamma}))
  (Math/pow (double gamma) (double tau)))

(defn duration-discount
  "Duration-weighted continuation discount for a Gamma-Poisson node.
  :expected (default) returns exact E[gamma^tau] for shifted negative-binomial
  tau >= 1: gamma*(b/(b+1-gamma))^a. :mean returns gamma^E[tau]."
  ([node gamma] (duration-discount node gamma :expected))
  ([node gamma mode]
   (when-not (and (conj/finite-number? gamma) (<= 0.0 (double gamma) 1.0))
     (bad! "gamma must be in [0,1]" {:gamma gamma}))
   (when-not (contains? #{:expected :mean} mode)
     (bad! "duration discount mode must be :expected or :mean" {:mode mode}))
   (let [g (double gamma)]
     (cond
       (== g 1.0) 1.0
       (== g 0.0) 0.0
       (= mode :mean)
       (Math/pow g (duration-predictive-mean node))
       :else
       (let [a (double (:shape node)) b (double (:rate node))]
         (* g (Math/pow (/ b (- (+ b 1.0) g)) a)))))))

(defn- update-duration-node [node tau]
  (let [node (validate-duration-node node [:duration] nil)
        k (- (double tau) 1.0)]
    {:shape (+ (double (:shape node)) k)
     :rate (+ (double (:rate node)) 1.0)
     :prior-shape (double (:prior-shape node))
     :prior-rate (double (:prior-rate node))
     :observations (inc (long (:observations node 0)))}))

(defn update-duration
  "O(1) Gamma-Poisson duration update for sojourn tau >= 1 (k = tau-1 added to
  shape, rate +1), applying model :forget toward the prior first."
  [model state oid tau]
  (validate-model model)
  (check-option! model state oid)
  (when-not (and (conj/finite-number? tau) (>= (double tau) 1.0))
    (bad! "duration must be finite >= 1" {:duration tau}))
  (let [k [state oid]
        r (double (:forget model))
        node0 (or (get-in model [:durations k]) (duration-node-default model))
        node1 (if (== r 1.0) node0 (forget-duration node0 r))
        node2 (update-duration-node node1 tau)]
    (assoc-in model [:durations k] node2)))

(defn forget-duration
  "Scale a duration node's sufficient statistics toward its Gamma prior by
  factor in [0,1]."
  [node factor]
  (validate-duration-node node [:duration] nil)
  (let [r (check-factor factor "duration forget")
        a0 (double (:prior-shape node))
        b0 (double (:prior-rate node))
        a (double (:shape node))
        b (double (:rate node))
        obs (long (:observations node 0))]
    (if (== r 1.0)
      node
      {:shape (+ a0 (* r (- a a0)))
       :rate (+ b0 (* r (- b b0)))
       :prior-shape a0
       :prior-rate b0
       :observations (long (Math/round (* r (double obs))))})))

(defn shock-duration
  "Shock-discount a duration node toward its prior."
  [node factor]
  (forget-duration node factor))

(defn merge-durations
  "Conjugate merge of two duration nodes sharing prior (a=a1+a2-a0,
  b=b1+b2-b0, observations summed)."
  [a b]
  (validate-duration-node a [:duration-a] nil)
  (validate-duration-node b [:duration-b] nil)
  (when-not (and (== (double (:prior-shape a)) (double (:prior-shape b)))
                 (== (double (:prior-rate a)) (double (:prior-rate b))))
    (bad! "cannot merge duration nodes with different priors"
          {:a a :b b}))
  (let [a0 (double (:prior-shape a)) b0 (double (:prior-rate a))]
    {:shape (+ (double (:shape a)) (double (:shape b)) (- a0))
     :rate (+ (double (:rate a)) (double (:rate b)) (- b0))
     :prior-shape a0 :prior-rate b0
     :observations (+ (long (:observations a 0)) (long (:observations b 0)))}))

(defn- decay-duration-if-present [model state oid ^double factor]
  (if-let [node (get-in model [:durations [state oid]])]
    (assoc-in model [:durations [state oid]] (shock-duration node factor))
    model))

(defn- shock-portal-rows-for-state [model state ^double factor]
  (update model :portals
          (fn [pm]
            (reduce-kv
             (fn [out k row]
               (if (= (first k) state)
                 (let [row' (conj/decay-map row factor)]
                   (if (empty? row') out (assoc out k row')))
                 (assoc out k row)))
             {} pm))))

(defn shock-discount-state
  "Shock-discount all option rows and portal rows sourced from `state`."
  [model state factor]
  (validate-model model)
  (let [f (check-factor factor "shock")
        opts (vec (get-in model [:state-options state] []))
        row-opts (into (set opts)
                       (for [[[s oid] _] (:transition-counts model)
                             :when (= s state)] oid))
        m (reduce (fn [m oid]
                    (if (contains? (:options m) oid)
                      (row-forget-apply m state oid f)
                      m))
                  model (sort-by canonical-key row-opts))]
    (shock-portal-rows-for-state m state f)))

(defn shock-discount-option
  "Shock-discount all rows/portal rows for one option id."
  [model oid factor]
  (validate-model model)
  (let [opt (get-in model [:options oid])]
    (when-not opt (bad! "unknown option" {:option oid}))
    (let [s (:source opt)
          f (check-factor factor "shock")
          m (row-forget-apply model s oid f)]
      (if (= :reach (:kind opt))
        (update m :portals
                (fn [pm]
                  (if-let [row (get pm [s (:target opt)])]
                    (let [row' (conj/decay-map row f)]
                      (if (empty? row') (dissoc pm [s (:target opt)])
                          (assoc pm [s (:target opt)] row')))
                    pm)))
        m))))

(defn transition-probs
  "Posterior predictive P(s'|state, option) as a map state->probability over
  `universe` (explicit 4th arg, or model :state-universe / derived known
  states). Includes symmetric Dirichlet prior mass for all universe states."
  ([model state oid] (transition-probs model state oid nil))
  ([model state oid universe]
   (validate-model model)
   (check-option! model state oid)
   (let [us (sort-canonical (or universe (model-states model)))
         counts (get-in model [:transition-counts [state oid]] {})]
     (conj/dirichlet-map counts (double (:prior model)) us))))

(defn outcome-probs
  "Posterior predictive P(outcome|state, option) vector over model outcomes."
  [model state oid]
  (validate-model model)
  (check-option! model state oid)
  (let [O (long (:outcomes model))
        counts (get-in model [:outcome-counts [state oid]] {})
        dense (vec (for [o (range O)] (double (get counts o 0.0))))]
    (conj/dirichlet-vector dense (double (:prior model)) 0 O)))

(defn- decay-counts-if-present [model map-key k ^double factor]
  (update model map-key
          (fn [m]
            (if (contains? m k)
              (let [row (conj/decay-map (get m k) factor)]
                (if (empty? row) (dissoc m k) (assoc m k row)))
              m))))

(defn update-transition
  "Row-level transition observation: decay the transition row by :forget and
  increment next-state count. Leaves outcome/duration rows untouched."
  [model state oid next-state]
  (validate-model model)
  (check-option! model state oid)
  (when-not (state-known? model next-state)
    (bad! "unknown next-state" {:next-state next-state}))
  (let [k [state oid]
        r (double (:forget model))
        model0 (if (== r 1.0)
                 model
                 (decay-counts-if-present model :transition-counts k r))]
    (assoc-in model0 [:transition-counts k next-state]
              (inc (double (get-in model0 [:transition-counts k next-state] 0.0))))))

(defn update-outcome
  "Row-level outcome observation: decay the outcome row by :forget and
  increment outcome index count. Leaves transition/duration rows untouched."
  [model state oid outcome]
  (validate-model model)
  (check-option! model state oid)
  (when-not (and (integer? outcome)
                 (<= 0 (long outcome) (dec (long (:outcomes model)))))
    (bad! "outcome index out of range"
          {:outcome outcome :outcomes (:outcomes model)}))
  (let [k [state oid]
        r (double (:forget model))
        model0 (if (== r 1.0)
                 model
                 (decay-counts-if-present model :outcome-counts k r))
        row (get-in model0 [:outcome-counts k] {})]
    (assoc-in model0 [:outcome-counts k]
              (assoc row (long outcome)
                     (inc (double (get row (long outcome) 0.0)))))))

(defn forget-model
  "Decay every count/portal/failure/damage row and every duration node toward
  its prior by factor in [0,1]."
  [model factor]
  (validate-model model)
  (let [f (check-factor factor "forget")]
    (if (== f 1.0)
      model
      (let [decay-rows (fn [m]
                         (into {}
                               (keep (fn [[k row]]
                                       (let [row' (conj/decay-map row f)]
                                         (when (seq row') [k row']))))
                               m))
            decay-scalars (fn [m]
                            (into {}
                                  (keep (fn [[k v]]
                                          (let [v' (* f (double v))]
                                            (when (not= v' 0.0) [k v']))))
                                  m))]
        (-> model
            (update :transition-counts decay-rows)
            (update :outcome-counts decay-rows)
            (update :failure-counts decay-scalars)
            (update :damage-totals decay-scalars)
            (update :portals decay-rows)
            (update :durations
                    (fn [dm]
                      (into {}
                            (for [[k node] dm]
                              [k (forget-duration node f)])))))))))

(defn observe-option
  "Observe one terminated/observed option step: decay the (state, option) row
  by :forget, increment transition to next-state and shared outcome index, and
  update the Gamma-Poisson duration node with tau (default 1). Does not touch
  portals/failure stats (use update-portal/record-failure)."
  ([model state oid next-state outcome] (observe-option model state oid next-state outcome 1))
  ([model state oid next-state outcome tau]
   (validate-model model)
   (check-option! model state oid)
   (when-not (state-known? model next-state)
     (bad! "unknown next-state" {:next-state next-state}))
   (when-not (and (integer? outcome) (<= 0 (long outcome) (dec (long (:outcomes model)))))
     (bad! "outcome index out of range" {:outcome outcome :outcomes (:outcomes model)}))
   (when-not (and (conj/finite-number? tau) (>= (double tau) 1.0))
     (bad! "duration must be finite >= 1" {:duration tau}))
   (let [k [state oid]
         r (double (:forget model))
         model0 (if (== r 1.0)
                  model
                  (-> model
                      (decay-counts-if-present :transition-counts k r)
                      (decay-counts-if-present :outcome-counts k r)
                      (decay-duration-if-present state oid r)))
         tc (assoc-in model0 [:transition-counts k next-state]
                      (inc (double (get-in model0 [:transition-counts k next-state] 0.0))))
         tc (update tc :outcome-counts
                    (fn [m] (let [row (get m k {})]
                              (assoc m k (assoc row (long outcome)
                                                (inc (double (get row (long outcome) 0.0))))))))
         node (or (get-in tc [:durations k]) (duration-node-default tc))
         tc (assoc-in tc [:durations k] (update-duration-node node tau))]
     (update tc :observations (fn [n] (inc (long (or n 0))))))))

(defn record-failure
  "Record intended-option failure and accumulated damage/drive-delta against
  (state, option), distinct from transition/outcome predictive counts.
  Existing failure/damage decays by :forget before increment."
  [model state oid damage]
  (validate-model model)
  (check-option! model state oid)
  (when-not (conj/finite-number? damage)
    (bad! "damage must be finite" {:damage damage}))
  (let [k [state oid]
        r (double (:forget model))
        f0 (double (get-in model [:failure-counts k] 0.0))
        d0 (double (get-in model [:damage-totals k] 0.0))
        f (* r f0) d (* r d0)]
    (-> model
        (assoc-in [:failure-counts k] (inc f))
        (assoc-in [:damage-totals k] (+ d (double damage))))))

(defn update-portal
  "Observe a boundary crossing source->target with last exit microstate id;
  decays the portal row by :forget and increments that exit's count."
  [model source target exit-micro]
  (validate-model model)
  (when-not (state-known? model source)
    (bad! "unknown portal source state" {:source source}))
  (when-not (state-known? model target)
    (bad! "unknown portal target state" {:target target}))
  (when (nil? exit-micro)
    (bad! "portal exit microstate cannot be nil" {}))
  (let [k [source target]
        r (double (:forget model))
        row0 (get-in model [:portals k] {})
        row1 (if (== r 1.0) row0 (conj/decay-map row0 r))
        row2 (assoc row1 exit-micro
                    (inc (double (get row1 exit-micro 0.0))))]
    (assoc-in model [:portals k] row2)))

(defn portal-distribution
  "Normalized portal distribution for source->target:
  {:probs {exit-micro p} :support [[exit-micro p] ...] :total n}."
  [model source target]
  (validate-model model)
  (let [row (get-in model [:portals [source target]] {})
        total (reduce + 0.0 (map #(double (val %)) row))
        keys-sorted (sort-by canonical-key (keys row))]
    (if (<= total 0.0)
      {:probs {} :support [] :total 0.0}
      (let [probs (into {} (for [k keys-sorted]
                             [k (/ (double (get row k 0.0)) total)]))]
        {:probs probs
         :support (mapv (fn [k] [k (get probs k)]) keys-sorted)
         :total total}))))

(defn portal-probs
  "Probability map exit-micro -> probability for source->target portals."
  [model source target]
  (:probs (portal-distribution model source target)))

(defn forget-portal
  "Decay portal counts for source->target by factor in [0,1]."
  [model source target factor]
  (validate-model model)
  (let [f (check-factor factor "portal forget")
        k [source target]]
    (if (contains? (:portals model) k)
      (let [row' (conj/decay-map (get-in model [:portals k]) f)]
        (if (empty? row')
          (update model :portals dissoc k)
          (assoc-in model [:portals k] row')))
      model)))

(defn shock-discount-portal
  "Shock-discount portal counts for source->target by factor in [0,1]."
  [model source target factor]
  (forget-portal model source target factor))

(defn- merge-row-maps [a b]
  (merge-with (fn [ra rb]
                (merge-with (fn [x y] (+ (double x) (double y))) ra rb))
              a b))

(defn merge-models
  "Combine two compatible sparse Semi-Markov models additively: counts/
  portals/failures/durations combine, durations via conjugate merge sharing
  prior. Throws on incompatible model constants."
  [a b]
  (validate-model a)
  (validate-model b)
  (doseq [k [:outcomes :prior :forget :max-degree :duration-prior]]
    (when-not (= (get a k) (get b k))
      (bad! "cannot merge incompatible semi-markov models"
            {:field k :a (get a k) :b (get b k)})))
  (let [state-universe
        (let [ua (:state-universe a) ub (:state-universe b)]
          (when (or ua ub) (sort-canonical (concat ua ub))))
        merge-state-opts (fn [sa sb]
                           (into {}
                                 (for [state (distinct (concat (keys sa) (keys sb)))]
                                   [state (vec (sort-by (fn [oid]
                                                          (let [opt (or (get-in a [:options oid])
                                                                        (get-in b [:options oid]))]
                                                            [(long (:local-index opt 0))
                                                             (canonical-key oid)]))
                                                        (distinct (concat (get sa state [])
                                                                          (get sb state [])))))])))
        merge-duration-map (fn [da db]
                             (merge-with merge-durations da db))
        merge-sum-map (fn [ma mb]
                        (merge-with (fn [x y] (+ (double x) (double y))) ma mb))]
    {:schema-version schema-version
     :type :semi-markov-model
     :max-degree (:max-degree a)
     :prior (:prior a)
     :forget (:forget a)
     :outcomes (:outcomes a)
     :state-universe state-universe
     :duration-prior (:duration-prior a)
     :options (merge (:options a) (:options b))
     :state-options (merge-state-opts (:state-options a) (:state-options b))
     :transition-counts (merge-row-maps (:transition-counts a) (:transition-counts b))
     :outcome-counts (merge-row-maps (:outcome-counts a) (:outcome-counts b))
     :failure-counts (merge-sum-map (:failure-counts a) (:failure-counts b))
     :damage-totals (merge-sum-map (:damage-totals a) (:damage-totals b))
     :portals (merge-row-maps (:portals a) (:portals b))
     :durations (merge-duration-map (:durations a) (:durations b))
     :observations (+ (long (:observations a 0)) (long (:observations b 0)))}))

(defn snapshot
  "Validated EDN-safe deep snapshot of a model."
  [model]
  (-> model validate-model pr-str edn/read-string))

(defn restore
  "Validate and return a restored model snapshot."
  [snap]
  (validate-model snap))
