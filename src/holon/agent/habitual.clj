(ns holon.agent.habitual
  "Fast habitual actor-critic / trace-enabled Q(λ) proposal over sparse joint
  SDRs. Generic opt-in module: sparse normalized Q weights with sparse
  eligibility traces (Q(lambda)), deterministic greedy proposal plus optional
  epsilon exploration via an EDN-safe LCG state, and Bayesian arbiter
  proposal. `joint-sdr` composes block SDRs using the shared
  holon.sensorimotor feature-space descriptor so HTM/region/drive blocks share
  one indexed SDR. `learn` applies normalized trace-enabled TD updates bounded
  by trace-cap/prune; all state is plain EDN-safe maps/vectors."
  (:require [holon.agent.arbiter :as arbiter]
            [holon.agent.q :as q]
            [holon.numeric :as numeric]
            [holon.sdr :as sdr]))

(set! *unchecked-math* true)

(def schema-version 1)
(def defaults
  {:alpha 0.1 :gamma 0.9 :eta 0.05 :tau 1.0 :lambda 0.9
   :epsilon 0.0 :trace-cap 4096 :trace-prune 1.0e-8 :seed 20261219})

(defn- finite-number? [x]
  (and (number? x)
       (let [d (double x)]
         (and (== d d) (< (Math/abs d) Double/POSITIVE_INFINITY)))))

(defn make-habitual
  "Create a habitual learner. Options: :actions, :n-inputs, :alpha (default
  0.1), :gamma (0.9), :eta (0.05), :tau (1.0), :lambda (0.9 eligibility
  trace decay), :epsilon (0.0 exploration probability), :trace-cap (4096),
  :trace-prune (1e-8), :seed."
  [{:keys [actions n-inputs alpha gamma eta tau lambda epsilon trace-cap trace-prune seed]
    :or {alpha 0.1 gamma 0.9 eta 0.05 tau 1.0 lambda 0.9 epsilon 0.0
         trace-cap 4096 trace-prune 1.0e-8 seed 20261219}}]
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
  (when-not (and (finite-number? lambda) (<= 0.0 (double lambda) 1.0))
    (throw (ex-info "habitual :lambda must be in [0,1]"
                    {:error :invalid-habitual :lambda lambda})))
  (when-not (and (<= (double gamma) 1.0)
                 (finite-number? epsilon) (<= 0.0 (double epsilon) 1.0)
                 (integer? trace-cap) (pos? (long trace-cap)))
    (throw (ex-info "habitual exploration/trace parameters invalid"
                    {:error :invalid-habitual})))
  {:schema-version schema-version
   :actions (long actions)
   :n-inputs (long n-inputs)
   :alpha (double alpha)
   :gamma (double gamma)
   :eta (double eta)
   :tau (double tau)
   :lambda (double lambda)
   :epsilon (double epsilon)
   :trace-cap (long trace-cap)
   :trace-prune (double trace-prune)
   :rng-state (long seed)
   :weights {}
   :traces {}
   :step 0})

(defn joint-sdr
  "Compose block SDRs into one sorted SDR using the shared feature-space
  descriptor."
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

(defn- next-rng ^long [s]
  (mod (+ (* (long s) 6364136223846793005) 1442695040888963407)
       9223372036854775783))

(defn propose
  "Fast habitual proposal for sparse features `phi`. Returns {:action
  :scores :probs :values :phi} and with opts :explore? true applies optional
  epsilon exploration using deterministic EDN-safe LCG state (returning
  :rng-state); read-only on the input habitual map."
  ([habitual phi] (propose habitual phi {}))
  ([habitual phi {:keys [explore?] :or {explore? false}}]
   (let [phi (check-phi habitual phi)
         A (long (:actions habitual))
         vals (action-values habitual phi)
         greedy (long (numeric/argmax (double-array vals)))
         tau (double (:tau habitual))
         z (double-array A)]
     (dotimes [a A] (aset z a (/ (double (nth vals a)) tau)))
     (let [probs (vec (numeric/softmax-region A z))
           eps (double (:epsilon habitual 0.0))
           rng0 (long (:rng-state habitual 1))
           [chosen rng1] (if (and explore? (pos? eps))
                           (let [u (/ (double (mod (next-rng rng0) 1000000)) 1000000.0)
                                 rng1 (next-rng rng0)]
                             (if (< u eps)
                               (let [u2 (mod (next-rng rng1) A)]
                                 [(long u2) (next-rng rng1)])
                               [greedy rng1]))
                           [greedy rng0])]
       {:action chosen
        :greedy-action greedy
        :rng-state rng1
        :explored? (not= chosen greedy)
        :scores (into {} (map-indexed (fn [a v] [a (double v)]) vals))
        :probs (into {} (map-indexed (fn [a p] [a (double p)]) probs))
        :values (vec (map double vals))
        :phi (vec phi)}))))

(defn- weights->dense ^doubles [weights ^long actions ^long n-inputs]
  (let [w (double-array (* actions n-inputs))]
    (doseq [[a row] (or weights {})
            :let [a (long a)]]
      (when-not (and (>= a 0) (< a actions))
        (throw (ex-info "habitual weight action out of range"
                        {:error :invalid-habitual :action a :actions actions})))
      (doseq [[f v] row
              :let [f (long f)]]
        (when-not (and (>= f 0) (< f n-inputs) (finite-number? v))
          (throw (ex-info "habitual weight entry invalid"
                          {:error :invalid-habitual :action a :feature f :value v})))
        (aset w (+ (* a n-inputs) f) (double v))))
    w))

(defn- dense-row->weights [^doubles w ^long off ^long n-inputs]
  (loop [f 0 m {}]
    (if (< f n-inputs)
      (let [v (aget w (+ off f))]
        (recur (inc f)
               (if (< (Math/abs v) 1.0e-15)
                 m
                 (assoc m f v))))
      m)))

(defn- dense->weights [^doubles w ^long actions ^long n-inputs]
  (loop [a 0 out {}]
    (if (< a actions)
      (let [row (dense-row->weights w (* a n-inputs) n-inputs)]
        (recur (inc a) (if (seq row) (assoc out a row) out)))
      out)))

(defn- validate-learn-args [habitual action opts]
  (let [A (long (:actions habitual))]
    (when-not (map? opts)
      (throw (ex-info "habitual learn opts must be a map"
                      {:error :invalid-habitual :opts opts})))
    (let [selected (long (or (:selected-action opts) action))]
      (when-not (and (integer? action) (integer? selected)
                     (>= selected 0) (< selected A))
        (throw (ex-info "habitual action out of range"
                        {:error :invalid-habitual :action action :actions A})))
      (when (contains? opts :greedy-action)
        (let [g (:greedy-action opts)]
          (when-not (and (integer? g) (>= (long g) 0) (< (long g) A))
            (throw (ex-info "habitual greedy action out of range"
                            {:error :invalid-habitual :greedy-action g
                             :actions A})))))
      selected)))

(defn learn
  "Apply one normalized Q(lambda) trace-enabled Watkins TD update for
  `action` with `reward` from `phi` to `next-phi` (terminal done? eliminates
  bootstrap and clears eligibility traces). Optional opts map: :selected-action
  (defaults to action), :greedy-action (validated behavior greedy action),
  :cut-traces? (force Watkins trace cut when selected action was strictly
  suboptimal at decision time). Strictly suboptimal actions cut traces before
  adding current features; tied actions do not. Sparse eligibility state is
  stored with the shared primitive sparse-table update in holon.agent.q and
  returned as EDN-safe maps; trace-cap/prune stay bounded."
  ([habitual phi action reward next-phi done?]
   (learn habitual phi action reward next-phi done? nil))
  ([habitual phi action reward next-phi done? opts]
   (let [phi (check-phi habitual phi)
         next-phi (check-phi habitual next-phi)
         A (long (:actions habitual))
         n (long (:n-inputs habitual))
         opts (or opts {})
         selected (validate-learn-args habitual action opts)
         _ (when-not (finite-number? reward)
             (throw (ex-info "habitual reward must be finite"
                             {:error :invalid-habitual :reward reward})))
         gamma (double (:gamma habitual))
         eta (double (:eta habitual))
         norm (max 1.0 (double (count phi)))
         eta-eff (if (== norm 1.0) eta (/ eta norm))
         t (inc (long (:step habitual)))
         w (weights->dense (:weights habitual) A n)
         table (q/trace-map->table (:traces habitual) A n (dec t))
         res (q/update-group-sparse!
              {:w w :table table :phi phi :active (q/distinct-features phi)
               :next-phi next-phi :action selected :reward reward :done? done?
               :gamma gamma :lambda (double (:lambda habitual 0.9))
               :eta eta-eff :n n :na A :t t
               :prune (double (:trace-prune habitual 1.0e-8))
               :cap (long (:trace-cap habitual 4096))
               :force-cut? (boolean (:cut-traces? opts))})
         weights' (dense->weights w A n)
         traces' (if done?
                   {}
                   (q/table->trace-map (:table res) n
                                       (double (:trace-prune habitual 1.0e-8))))
         td (double (:delta res))]
     (-> habitual
         (assoc :weights weights'
                :traces traces'
                :step t
                :last-td td
                :last-q-delta td
                :last-v-delta td)
         (dissoc :critic)))))

(defn arbiter-proposal
  "Select a proposal from an existing Bayesian arbiter over sparse features
  `features-by-id` (action ids must be numeric action indices)."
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
