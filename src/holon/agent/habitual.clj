(ns holon.agent.habitual
  "Fast habitual actor-critic and arbiter proposal over sparse joint SDRs.

  Generic opt-in module: a sparse linear Q actor plus linear value critic over
  a single discrete action set, with deterministic greedy proposal. State is
  plain EDN-safe maps/vectors (no hidden mutable arrays/atoms). `joint-sdr`
  composes block SDRs using the shared holon.sensorimotor feature-space
  descriptor so HTM/region/drive blocks share one indexed SDR. `propose`
  returns action values/probabilities for the EFE/decision arbitration layer;
  `learn` applies a normalized TD actor-critic update; `arbiter-proposal`
  adapts the Bayesian priority arbiter over the same sparse features."
  (:require [holon.agent.arbiter :as arbiter]
            [holon.numeric :as numeric]
            [holon.sdr :as sdr]))

(set! *unchecked-math* true)

(def schema-version 1)
(def defaults
  {:alpha 0.1 :gamma 0.9 :eta 0.05 :tau 1.0})

(defn- finite-number? [x]
  (and (number? x)
       (let [d (double x)]
         (and (== d d) (< (Math/abs d) Double/POSITIVE_INFINITY)))))

(defn make-habitual
  "Create a habitual actor-critic. Options: :actions (positive int),
  :n-inputs (positive int), :alpha (critic lr, default 0.1), :gamma (0.9),
  :eta (actor lr, 0.05), :tau (softmax temperature for proposal probs, 1.0)."
  [{:keys [actions n-inputs alpha gamma eta tau]
    :or {alpha 0.1 gamma 0.9 eta 0.05 tau 1.0}}]
  (when-not (and (integer? actions) (pos? (long actions)))
    (throw (ex-info "habitual :actions must be a positive integer"
                    {:error :invalid-habitual :actions actions})))
  (when-not (and (integer? n-inputs) (pos? (long n-inputs)))
    (throw (ex-info "habitual :n-inputs must be a positive integer"
                    {:error :invalid-habitual :n-inputs n-inputs})))
  (doseq [[k v] [[:alpha alpha] [:gamma gamma] [:eta eta] [:tau tau]]]
    (when-not (and (finite-number? v) (pos? (double v)))
      (throw (ex-info (str "habitual :" (name k) " must be positive finite")
                      {:error :invalid-habitual :field k :value v}))))
  (when-not (<= (double gamma) 1.0)
    (throw (ex-info "habitual :gamma must be in (0,1]"
                    {:error :invalid-habitual :gamma gamma})))
  {:schema-version schema-version
   :actions (long actions)
   :n-inputs (long n-inputs)
   :alpha (double alpha)
   :gamma (double gamma)
   :eta (double eta)
   :tau (double tau)
   :weights {}
   :critic {}
   :step 0})

(defn joint-sdr
  "Compose block SDRs into one sorted SDR using the shared feature-space
  descriptor (`holon.sensorimotor/feature-space-descriptor`). `blocks` maps
  block id -> active bit sequence/long-array in that block's local width.
  Bits are offset into the descriptor's disjoint global indices."
  [descriptor blocks]
  (when-not (and (map? descriptor) (map? blocks))
    (throw (ex-info "joint-sdr needs descriptor and blocks maps"
                    {:error :invalid-habitual})))
  (when-let [unknown (seq (remove #(contains? (:blocks descriptor) %) (keys blocks)))]
    (throw (ex-info "joint-sdr unknown block id"
                    {:error :invalid-habitual :unknown (vec unknown)})))
  (sdr/sdr
   (for [[bid bits] blocks
         :let [b (get-in descriptor [:blocks bid])
               width (long (:width b))
               off (long (:offset b))]
         bit bits]
     (do
       (when-not (and (integer? bit) (<= 0 (long bit)) (< (long bit) width))
         (throw (ex-info "joint-sdr block bit out of range"
                         {:error :invalid-habitual :block bid :bit bit :width width})))
       (+ off (long bit))))))

(defn- check-phi [habitual phi]
  (let [n (long (:n-inputs habitual))
        p (if (sdr/sdr? phi) phi (sdr/sdr phi))]
    (when-not (every? #(and (>= (long %) 0) (< (long %) n)) p)
      (throw (ex-info "habitual feature index out of range"
                      {:error :invalid-habitual :feature-width n})))
    p))

(defn- action-value [habitual phi action]
  (let [row (get (:weights habitual) (long action) {})]
    (reduce + 0.0 (map (fn [f] (double (get row (long f) 0.0))) phi))))

(defn action-values
  "Read-only vector of Q values for every action on sparse features `phi`."
  [habitual phi]
  (let [phi (check-phi habitual phi)
        A (long (:actions habitual))]
    (mapv #(action-value habitual phi %) (range A))))

(defn propose
  "Fast deterministic greedy habitual proposal for sparse features `phi`.
  Returns {:action :scores {a q} :probs {a p} :values [..] :phi [..]}.
  Read-only."
  [habitual phi]
  (let [phi (check-phi habitual phi)
        A (long (:actions habitual))
        vals (action-values habitual phi)
        chosen (long (numeric/argmax (double-array vals)))
        tau (double (:tau habitual))
        z (double-array A)]
    (dotimes [a A] (aset z a (/ (double (nth vals a)) tau)))
    (let [probs (vec (numeric/softmax-region A z))]
      {:action chosen
       :scores (into {} (map-indexed (fn [a v] [a (double v)]) vals))
       :probs (into {} (map-indexed (fn [a p] [a (double p)]) probs))
       :values (vec (map double vals))
       :phi (vec phi)})))

(defn- add-weight [m k delta]
  (let [old (double (get m k 0.0))
        nv (+ old (double delta))]
    (if (< (Math/abs nv) 1.0e-15)
      (dissoc m k)
      (assoc m k nv))))

(defn learn
  "Apply one normalized TD actor-critic update for `action` with `reward`
  from `phi` to `next-phi` (terminal `done?` eliminates bootstrap). Returns
  updated habitual map. Pure/EDN-safe: weight maps are updated sparsely."
  [habitual phi action reward next-phi done?]
  (let [phi (check-phi habitual phi)
        next-phi (check-phi habitual next-phi)
        A (long (:actions habitual))
        a (long action)
        _ (when-not (and (>= a 0) (< a A))
            (throw (ex-info "habitual action out of range"
                            {:error :invalid-habitual :action action :actions A})))
        _ (when-not (finite-number? reward)
            (throw (ex-info "habitual reward must be finite"
                            {:error :invalid-habitual :reward reward})))
        gamma (double (:gamma habitual))
        alpha (double (:alpha habitual))
        eta (double (:eta habitual))
        norm (max 1.0 (double (count phi)))
        v-s (reduce + 0.0 (map (fn [f] (double (get (:critic habitual) f 0.0))) phi))
        v-s2 (if done?
               0.0
               (reduce + 0.0 (map (fn [f] (double (get (:critic habitual) f 0.0))) next-phi)))
        v-delta (- (+ (double reward) (* gamma v-s2)) v-s)
        next-vals (action-values habitual next-phi)
        next-max (if done? 0.0 (double (apply max next-vals)))
        q-sa (action-value habitual phi a)
        q-delta (- (+ (double reward) (* gamma next-max)) q-sa)
        critic' (reduce (fn [m f] (add-weight m (long f) (* (/ alpha norm) v-delta))) (:critic habitual) phi)
        row (get (:weights habitual) a {})
        row' (reduce (fn [m f] (add-weight m (long f) (* (/ eta norm) q-delta))) row phi)
        weights' (if (empty? row') (dissoc (:weights habitual) a) (assoc (:weights habitual) a row'))]
    (-> habitual
        (assoc :critic critic' :weights weights'
               :step (inc (long (:step habitual)))
               :last-v-delta v-delta
               :last-q-delta q-delta))))

(defn arbiter-proposal
  "Select a proposal from an existing Bayesian arbiter over sparse features
  `features-by-id` (action ids must be numeric action indices). Returns
  [arbiter' {:action a :scores {a score} :means {a mean} :vars {a var}
  :sds {a sd} :chosen chosen}]."
  [arb features-by-id]
  (let [[arb' info] (arbiter/select arb features-by-id)
        chosen (:chosen info)]
    (if-not (integer? chosen)
      (throw (ex-info "arbiter action ids must be integer action indices"
                      {:error :invalid-habitual :chosen chosen}))
      (let [convert (fn [m] (into {} (for [[k v] m]
                                       (if (integer? k)
                                         [(long k) (double v)]
                                         (throw (ex-info "arbiter action ids must be integers"
                                                         {:error :invalid-habitual :id k}))))))]
        [arb' {:action (long chosen)
               :chosen (long chosen)
               :scores (convert (:scores info))
               :means (convert (:means info))
               :vars (convert (:vars info))
               :sds (convert (:sds info))}]))))
