(ns holon.region.belief-action-model
  "Action-conditioned discrete belief models: shared transition Dirichlet
  counts plus either the frozen legacy v1 flat outcome index or opt-in v2
  independent observation modalities with per-modality Dirichlet tables.
  Pure, deterministic and EDN-safe."
  (:require [holon.canonical :as canon]))

(set! *unchecked-math* true)

(def action-model-schema-version 1)
(def factored-action-model-schema-version 2)
(def prepared-cache-key (keyword "holon.region.belief" "prepared-cache"))

(defn- invalid!
  ([msg] (invalid! msg {}))
  ([msg data] (throw (ex-info msg (merge {:error :invalid-action-model} data)))))

(defn factored-action-model? [model]
  (and (map? model)
       (= factored-action-model-schema-version (:schema-version model))
       (= :factored (:mode model))))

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
        (invalid! "action model active-state-indices invalid"
                  {:active-state-indices active-state-indices}))))
  (when (some? novelty-prior)
    (when-not (and (canon/finite-number? novelty-prior)
                   (pos? (double novelty-prior)))
      (invalid! "action model novelty-prior must be positive finite"
                {:novelty-prior novelty-prior})))
  true)

(defn set-active-state-indices [model indices]
  (let [idxs (vec (sort (distinct (map long indices))))]
    (validate-action-model-extras! {:states (:states model)
                                    :active-state-indices idxs})
    (if (= idxs (:active-state-indices model))
      model
      (reset-prepared-cache (assoc model :active-state-indices idxs)))))

(defn- action-model-int [label x]
  (if (and (integer? x) (pos? (long x)))
    (long x)
    (invalid! (str "action model " label " must be a positive integer")
              {:field label :value x})))

(defn- modality-precision [id m]
  (let [raw (:precision m 1.0) p (double raw)]
    (when-not (and (canon/finite-number? raw) (>= p 0.0))
      (invalid! "modality precision must be finite non-negative"
                {:modality id :precision raw}))
    p))

(defn- positive-K [id K0]
  (if (and (integer? K0) (pos? (long K0)))
    (long K0)
    (invalid! "action model modality requires positive :K" {:modality id :K K0})))

(defn- check-modality-K! [id type K m]
  (when (and (= type :binary) (not= 2 K))
    (invalid! "binary modality must have K=2" {:modality id :K K}))
  (when (and (= type :count) (:max-count m)
             (not= K (inc (long (:max-count m)))))
    (invalid! "count modality K must equal max-count + 1"
              {:modality id :K K :max-count (:max-count m)}))
  K)

(defn- modality-K [id type m]
  (let [K0 (or (:K m)
               (when (= type :count) (some-> (:max-count m) long inc)))
        K (positive-K id K0)]
    (check-modality-K! id type K m)))

(defn- normalize-modality [m]
  (when-not (map? m)
    (invalid! "action model modality must be a map" {:modality m}))
  (let [id (:id m)
        type (or (:type m) :categorical)]
    (when (nil? id)
      (invalid! "action model modality requires :id" {:modality m}))
    (when-not (contains? #{:categorical :binary :count} type)
      (invalid! "action model modality type invalid"
                {:modality id :type type}))
    (assoc m :type type
           :K (modality-K id type m)
           :precision (modality-precision id m))))

(defn- normalize-modalities [raw]
  (when-not (and (sequential? raw) (seq raw))
    (invalid! "factored action model requires non-empty :modalities"
              {:modalities raw}))
  (let [ms (mapv normalize-modality raw)
        dups (->> (map :id ms) frequencies
                  (filter #(> (long (val %)) 1)) (map key) vec)]
    (when (seq dups)
      (invalid! "action model modality ids must be unique" {:ids dups}))
    ms))

(defn- factored-modalities [opts]
  (cond
    (contains? opts :modalities) (normalize-modalities (:modalities opts))
    (contains? opts :outcome-schema)
    (let [schema (:outcome-schema opts)]
      (when-not (and (map? schema) (= :factored (:mode schema)))
        (invalid! "action model :outcome-schema must be factored schema v2"
                  {:outcome-schema schema}))
      (normalize-modalities (:modalities schema)))
    :else nil))

(defn- parse-prior-forget [opts]
  (let [{:keys [prior forget] :or {prior 1.0 forget 0.99}} opts
        p (double prior)
        r (double forget)]
    (when-not (and (number? prior) (== p p) (> p 0.0)
                   (< (Math/abs p) Double/POSITIVE_INFINITY))
      (invalid! "action model :prior must be a positive finite number"
                {:prior prior}))
    (when-not (and (number? forget) (== r r) (<= 0.0 r 1.0))
      (invalid! "action model :forget must be in [0,1]" {:forget forget}))
    [p r]))

(defn- attach-options [model opts]
  (let [idxs (some->> (:active-state-indices opts) (map long) distinct sort vec)
        model (cond-> model
                (some? (:active-state-indices opts))
                (assoc :active-state-indices idxs)
                (some? (:novelty-prior opts))
                (assoc :novelty-prior (double (:novelty-prior opts)))
                (some? (:prior-table opts))
                (assoc :prior-table (:prior-table opts)))]
    (with-meta model {prepared-cache-key (volatile! nil)})))

(defn- build-legacy [opts dims]
  (let [{:keys [A S O p r]} dims]
    {:schema-version action-model-schema-version :type :action-model
     :actions A :states S :outcomes O :prior p :forget r
     :transition-counts (vec (repeat (* A S S) 0.0))
     :outcome-counts (vec (repeat (* A S O) 0.0)) :observations 0}))

(defn- build-factored [dims modalities]
  (let [{:keys [A S p r]} dims]
    {:schema-version factored-action-model-schema-version :mode :factored
     :type :action-model :actions A :states S :modalities modalities
     :prior p :forget r
     :transition-counts (vec (repeat (* A S S) 0.0))
     :modality-counts
     (into {} (for [m modalities]
                [(:id m) (vec (repeat (* A S (:K m)) 0.0))]))
     :observations 0}))

(defn make-action-model
  "Create an action model. Legacy input uses :outcomes positive int and
  returns frozen schema v1 flat outcome counts. Factored input supplies
  :modalities or a factored :outcome-schema and returns schema v2 with
  independent per-modality Dirichlet count tables."
  [opts]
  (when-not (map? opts)
    (invalid! "action model options must be a map" {:opts opts}))
  (let [modalities (factored-modalities opts)
        A (action-model-int :actions (:actions opts))
        S (action-model-int :states (:states opts))
        [p r] (parse-prior-forget opts)]
    (validate-action-model-extras!
     {:states S
      :active-state-indices (:active-state-indices opts)
      :novelty-prior (:novelty-prior opts)})
    (when (and modalities (contains? opts :outcomes))
      (invalid! "action model cannot mix :outcomes and factored modalities"))
    (if modalities
      (attach-options (build-factored {:A A :S S :p p :r r} modalities) opts)
      (let [O (action-model-int :outcomes (:outcomes opts))]
        (attach-options (build-legacy opts {:A A :S S :O O :p p :r r}) opts)))))

(defn- count-vector? [v n]
  (and (sequential? v) (= (long n) (count v))))

(defn- valid-count-vector? [v n]
  (and (count-vector? v n)
       (every? #(and (canon/finite-number? %) (>= (double %) 0.0)) v)))

(defn- validate-modality-counts! [model A S ms valid?]
  (let [mcs (:modality-counts model) ids (set (map :id ms))]
    (when-not (and (map? mcs) (= ids (set (keys mcs))))
      (invalid! "factored action model modality-counts keys invalid"
                {:expected ids :got (when (map? mcs) (set (keys mcs)))}))
    (doseq [m ms :let [mid (:id m) n (* A S (long (:K m)))]]
      (when-not (valid? (get mcs mid) n)
        (invalid! "factored action model modality count length invalid"
                  {:modality mid :expected n})))))

(defn- validate-factored-model! [model valid?]
  (let [A (long (:actions model))
        S (long (:states model))
        ms (normalize-modalities (:modalities model))]
    (when-not (and (= :factored (:mode model))
                   (= :action-model (:type model))
                   (integer? (:actions model)) (pos? A)
                   (integer? (:states model)) (pos? S))
      (invalid! "invalid factored action model header" {:model model}))
    (when-not (valid? (:transition-counts model) (* A S S))
      (invalid! "factored action model transition-counts length invalid"
                {:expected (* A S S)}))
    (validate-modality-counts! model A S ms valid?)
    (when-not (and (integer? (:observations model 0))
                   (not (neg? (long (:observations model 0)))))
      (invalid! "factored action model observations invalid"
                {:observations (:observations model)}))
    (validate-action-model-extras! model)
    model))

(defn- check-legacy-model [model]
  (when-not (and (map? model) (= :action-model (:type model)))
    (invalid! "expected an action model" {}))
  (when-not (= action-model-schema-version (:schema-version model))
    (invalid! "unsupported action model schema version"
              {:schema-version (:schema-version model)}))
  (validate-action-model-extras! model)
  model)

(defn- check-action-model
  "Checks the shape only, because every row access comes through here and the
  tables grow with the square of the states. Updates keep counts valid."
  [model]
  (if (factored-action-model? model)
    (validate-factored-model! model count-vector?)
    (check-legacy-model model)))

(defn validate-action-model
  "Checks the shape and every count. For models from outside: restored,
  supplied, or about to be merged."
  [model]
  (if (factored-action-model? model)
    (validate-factored-model! model valid-count-vector?)
    (check-legacy-model model)))

(defn- check-action-state [model action state]
  (check-action-model model)
  (let [A (long (:actions model))
        S (long (:states model))
        a (long action) s (long state)]
    (when-not (and (>= a 0) (< a A))
      (invalid! "action model action out of range"
                {:action action :actions A}))
    (when-not (and (>= s 0) (< s S))
      (invalid! "action model state out of range"
                {:state state :states S}))
    [a s]))

(defn- check-outcome-index [model action state outcome]
  (let [[a s] (check-action-state model action state)
        O (long (:outcomes model))
        o (long outcome)]
    (when-not (and (integer? outcome) (>= o 0) (< o O))
      (invalid! "action model outcome out of range"
                {:outcome outcome :outcomes O}))
    [a s o]))

(defn- check-next-state [model next-state]
  (let [S (long (:states model)) s' (long next-state)]
    (when-not (and (>= s' 0) (< s' S))
      (invalid! "action model next-state out of range"
                {:next-state next-state :states S}))
    s'))

(defn- modality-by-id [model mid]
  (some #(when (= mid (:id %)) %) (:modalities model)))

(defn- check-outcome-map [model outcomes]
  (when-not (map? outcomes)
    (invalid! "factored action model outcome must be a modality map"
              {:outcome outcomes}))
  (let [ms (:modalities model) ids (set (map :id ms))]
    (when-not (= ids (set (keys outcomes)))
      (invalid! "factored outcome modalities must match model"
                {:expected ids :got (set (keys outcomes))}))
    (doseq [m ms :let [mid (:id m) o (get outcomes mid) K (long (:K m))]]
      (when-not (and (integer? o) (<= 0 (long o) (dec K)))
        (invalid! "factored outcome out of range"
                  {:modality mid :outcome o :K K})))
    (into {} (for [m ms] [(:id m) (long (get outcomes (:id m)))]))))

(defn- scale-slice [counts offset n factor]
  (if (== (double factor) 1.0)
    counts
    (let [r (double factor)]
      (reduce (fn [v k]
                (let [idx (+ offset (long k))]
                  (assoc v idx (* r (double (nth v idx))))))
              counts (range (long n))))))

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

(defn- finish-update [model updated old-model {:keys [a s s']}]
  (let [active' (union-active-indices model s s')]
    (if (and active' (not= active' (:active-state-indices model)))
      (reset-prepared-cache (assoc updated :active-state-indices active'))
      (refresh-updated-cache updated old-model a s))))

(defn- update-legacy [model {:keys [action state next-state outcome]}]
  (let [[a s o] (check-outcome-index model action state outcome)
        S (long (:states model)) O (long (:outcomes model))
        s' (check-next-state model next-state)
        r (double (:forget model))
        t-base (* (+ (* a S) s) S)
        o-base (* (+ (* a S) s) O)
        tc (:transition-counts model)
        oc (:outcome-counts model)
        tc' (scale-slice tc t-base S r)
        oc' (scale-slice oc o-base O r)
        tidx (+ t-base s') oidx (+ o-base o)
        updated (assoc model
                       :transition-counts
                       (assoc tc' tidx (inc (double (nth tc' tidx))))
                       :outcome-counts
                       (assoc oc' oidx (inc (double (nth oc' oidx))))
                       :observations (inc (long (:observations model 0))))]
    (finish-update model updated model {:a a :s s :s' s'})))

(defn- update-factored-modalities [model {:keys [a s outcomes factor]}]
  (let [S (long (:states model)) r (double factor)]
    (reduce-kv
     (fn [m mid o]
       (let [mrec (modality-by-id model mid)
             K (long (:K mrec))
             offset (* (+ (* a S) s) K)
             counts (get m mid)
             counts' (scale-slice counts offset K r)
             idx (+ offset (long o))]
         (assoc m mid (assoc counts' idx (inc (double (nth counts' idx)))))))
     (:modality-counts model) outcomes)))

(defn- update-factored [model {:keys [action state next-state outcome]}]
  (let [[a s] (check-action-state model action state)
        S (long (:states model))
        s' (check-next-state model next-state)
        outcomes (check-outcome-map model outcome)
        r (double (:forget model))
        t-base (* (+ (* a S) s) S)
        tc (:transition-counts model)
        tc' (scale-slice tc t-base S r)
        tidx (+ t-base s')
        mcs' (update-factored-modalities
              model {:a a :s s :outcomes outcomes :factor r})
        updated (assoc model
                       :transition-counts
                       (assoc tc' tidx (inc (double (nth tc' tidx))))
                       :modality-counts mcs'
                       :observations (inc (long (:observations model 0))))]
    (finish-update model updated model {:a a :s s :s' s'})))

(defn update-action-model [model input]
  (if (factored-action-model? model)
    (update-factored model input)
    (update-legacy model input)))

(defn- scale-all [v r]
  (if (== r 1.0) v (mapv #(* r (double %)) v)))

(defn forget-action-model [model factor]
  (check-action-model model)
  (let [r (double factor)]
    (when-not (and (number? factor) (== r r) (<= 0.0 r 1.0))
      (invalid! "action model forgetting factor must be in [0,1]"
                {:factor factor}))
    (if (== r 1.0)
      model
      (reset-prepared-cache
       (cond-> (assoc model
                      :transition-counts (scale-all (:transition-counts model) r))
         (factored-action-model? model)
         (assoc :modality-counts
                (into {} (for [[mid v] (:modality-counts model)]
                           [mid (scale-all v r)])))
         (not (factored-action-model? model))
         (assoc :outcome-counts (scale-all (:outcome-counts model) r)))))))

(defn shock-discount-action-model [model factor]
  (forget-action-model model factor))

(defn- discount-modalities [model a s r]
  (let [S (long (:states model))]
    (into {}
          (for [[mid v] (:modality-counts model)
                :let [K (long (:K (modality-by-id model mid)))
                      offset (* (+ (* a S) s) K)]]
            [mid (scale-slice v offset K r)]))))

(defn- discount-row-map [model a s r]
  (let [S (long (:states model))
        t-base (* (+ (* a S) s) S)
        tc (scale-slice (:transition-counts model) t-base S r)
        factored? (factored-action-model? model)
        mcs (when factored? (discount-modalities model a s r))
        oc (when-not factored?
             (let [O (long (:outcomes model))
                   o-base (* (+ (* a S) s) O)]
               (scale-slice (:outcome-counts model) o-base O r)))]
    (cond-> (assoc model :transition-counts tc)
      mcs (assoc :modality-counts mcs)
      oc (assoc :outcome-counts oc))))

(defn discount-model-row [model {:keys [factor action state]}]
  (check-action-model model)
  (let [[a s] (check-action-state model action state)
        r (double factor)]
    (when-not (and (number? factor) (== r r) (<= 0.0 r 1.0))
      (invalid! "action model shock factor must be in [0,1]" {:factor factor}))
    (if (== r 1.0)
      model
      (reset-prepared-cache (discount-row-map model a s r)))))

(def compatible-keys
  [:schema-version :mode :actions :states :outcomes :modalities
   :prior :forget :active-state-indices :novelty-prior :prior-table])

(defn compatible? [a b]
  (let [a (validate-action-model a)
        b (validate-action-model b)]
    (= (select-keys a compatible-keys)
       (select-keys b compatible-keys))))

(defn- combine-modality-counts [a b]
  (into {} (for [m (:modalities a)
                 :let [mid (:id m)]]
             [mid (mapv + (get (:modality-counts a) mid)
                        (get (:modality-counts b) mid))])))

(defn combine-action-models [a b]
  (if-not (compatible? a b)
    [nil :incompatible]
    [(reset-prepared-cache
      (cond-> (assoc a
                     :transition-counts
                     (mapv + (:transition-counts a) (:transition-counts b))
                     :observations (+ (long (:observations a 0))
                                      (long (:observations b 0))))
        (factored-action-model? a)
        (assoc :modality-counts (combine-modality-counts a b))
        (not (factored-action-model? a))
        (assoc :outcome-counts
               (mapv + (:outcome-counts a) (:outcome-counts b)))))
     :combined]))

(defn- dirichlet-probs [counts prior offset n]
  (canon/dirichlet-vector counts (double prior) (long offset) (long n)))

(defn- checked-prior-vector [prior n]
  (when (some? prior)
    (when-not (and (sequential? prior) (= (long n) (count prior))
                   (every? #(and (canon/finite-number? %) (pos? (double %))) prior))
      (invalid! "structured Dirichlet prior has wrong shape or non-positive mass"
                {:prior prior :size n}))
    (mapv double prior)))

(defn- outcome-prior-vector [model action state n]
  (let [group (get-in model [:prior-table :group-of state])]
    (checked-prior-vector
     (get-in model [:prior-table :outcomes group action]) n)))

(defn- modality-prior-vector [model modality action state n]
  (let [group (get-in model [:prior-table :group-of state])]
    (checked-prior-vector
     (get-in model [:prior-table :modalities group modality action]) n)))

(defn- dirichlet-vector-probs [counts priors offset]
  (let [offset (long offset)
        alphas (mapv (fn [i prior]
                       (+ (double prior) (double (nth counts (+ offset i)))))
                     (range (count priors)) priors)
        total (reduce + 0.0 alphas)]
    (mapv #(/ (double %) total) alphas)))

(defn- scalar-active-transition-probs [model ^long offset]
  (let [S (long (:states model)) prior (double (:prior model))
        counts (:transition-counts model) active (:active-state-indices model)
        counted (for [i (range S)
                      :when (not (zero? (double (nth counts (+ offset i)))))]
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

(defn- active-transition-probs [model ^long offset]
  (let [S (long (:states model))
        action (long (quot offset (* S S)))
        state (long (mod (quot offset S) S))
        group (get-in model [:prior-table :group-of state])
        bias (get-in model [:prior-table :stay-bias group action])]
    (if-not bias
      (scalar-active-transition-probs model offset)
      (let [[stay-prior exit-prior] (checked-prior-vector bias 2)
            counts (:transition-counts model)
            counted (for [i (range S)
                          :when (not (zero? (double (nth counts (+ offset i)))))]
                      i)
            active-set (into (set (:active-state-indices model)) (cons state counted))
            active-sum (reduce + 0.0
                               (for [i active-set]
                                 (double (nth counts (+ offset i)))))
            prior-sum (reduce + 0.0
                              (for [i active-set]
                                (if (= i state) stay-prior exit-prior)))
            unseen (- S (count active-set))
            novelty (double (or (:novelty-prior model) (:prior model)))
            denom (+ prior-sum (if (pos? unseen) novelty 0.0) active-sum)
            unseen-each (if (pos? unseen) (/ (/ novelty (double unseen)) denom) 0.0)]
        (vec (for [i (range S)]
               (if (contains? active-set i)
                 (/ (+ (if (= i state) stay-prior exit-prior)
                       (double (nth counts (+ offset i)))) denom)
                 unseen-each)))))))

(defn- transition-row-probs [model ^long offset]
  (if (some? (:active-state-indices model))
    (active-transition-probs model offset)
    (dirichlet-probs (:transition-counts model) (double (:prior model))
                     offset (long (:states model)))))

(defn transition-probs [model action state]
  (let [[a s] (check-action-state model action state)
        S (long (:states model))]
    (if-let [override (get-in model [:context-transition-probs [a s]])]
      (vec override)
      (transition-row-probs model (* (+ (* a S) s) S)))))

(defn transition-row-alphas
  "Dirichlet parameters of a transition row, over the same outcomes as
  `transition-probs`: every known state, and one entry for all the states not
  seen yet. Unused capacity is not something left to learn about."
  [model action state]
  (check-action-model model)
  (let [[a s] (check-action-state model action state)
        S (long (:states model))
        prior (double (:prior model))
        base (* (+ (* a S) s) S)
        counts (:transition-counts model)
        alpha (fn [i] (+ prior (double (nth counts (+ base (long i))))))]
    (if-let [active (:active-state-indices model)]
      (let [counted (remove #(zero? (double (nth counts (+ base (long %))))) (range S))
            known (sort (into (set active) counted))]
        (cond-> (mapv alpha known)
          (< (count known) S)
          (conj (double (or (:novelty-prior model) prior)))))
      (mapv alpha (range S)))))

(defn- legacy-outcome-probs [model action state]
  (let [[a s] (check-outcome-index model action state 0)
        S (long (:states model)) O (long (:outcomes model))]
    (if-let [override (get-in model [:context-outcome-probs [a s]])]
      (vec override)
      (let [base (* (+ (* a S) s) O)]
        (if-let [priors (outcome-prior-vector model a s O)]
          (dirichlet-vector-probs (:outcome-counts model) priors base)
          (dirichlet-probs (:outcome-counts model) (:prior model) base O))))))

(defn- modality-row-context [model modality action state]
  (when-not (factored-action-model? model)
    (invalid! "factored action model modality row required"
              {:modality modality}))
  (let [[a s] (check-action-state model action state)
        m (modality-by-id model modality)]
    (when-not m
      (invalid! "unknown action model modality" {:modality modality}))
    (let [S (long (:states model)) K (long (:K m))
          base (* (+ (* a S) s) K)
          counts (get-in model [:modality-counts modality])]
      {:K K :base base :counts counts})))

(defn modality-outcome-probs [model modality action state]
  (let [{:keys [K base counts]}
        (modality-row-context model modality action state)]
    (if-let [override (get-in model [:context-modality-outcome-probs modality [action state]])]
      (vec override)
      (if-let [priors (modality-prior-vector model modality action state K)]
        (dirichlet-vector-probs counts priors base)
        (dirichlet-probs counts (:prior model) base K)))))

(defn- factored-outcome-probs [model action state]
  (check-action-model model)
  (into {}
        (for [m (:modalities model)]
          [(:id m) (modality-outcome-probs model (:id m) action state)])))

(defn outcome-probs [model action state]
  (if (factored-action-model? model)
    (factored-outcome-probs model action state)
    (legacy-outcome-probs model action state)))

(defn action-outcome-likelihood [model action]
  (check-action-model model)
  (if (factored-action-model? model)
    (let [S (long (:states model))]
      (into {}
            (for [m (:modalities model)
                  :let [mid (:id m)]]
              [mid (mapv #(modality-outcome-probs model mid action %)
                         (range S))])))
    (let [S (long (:states model))]
      (mapv #(outcome-probs model action %) (range S)))))

(defn action-transition-matrix [model action]
  (check-action-model model)
  (let [S (long (:states model))]
    (mapv #(transition-probs model action %) (range S))))

(defn factored-outcome-likelihood [model action state outcomes]
  (when-not (factored-action-model? model)
    (invalid! "factored-outcome-likelihood requires factored action model" {}))
  (let [outcomes (check-outcome-map model outcomes)]
    (reduce * 1.0
            (for [m (:modalities model)
                  :let [mid (:id m)
                        probs (modality-outcome-probs model mid action state)
                        o (long (get outcomes mid))]]
              (double (nth probs o))))))

(defn outcome-row-alphas [model action state]
  (check-action-model model)
  (when (factored-action-model? model)
    (invalid! "outcome-row-alphas requires legacy flat action model" {}))
  (let [[a s] (check-outcome-index model action state 0)
        S (long (:states model)) O (long (:outcomes model))
        base (* (+ (* a S) s) O)
        priors (or (outcome-prior-vector model a s O)
                   (vec (repeat O (double (:prior model)))))
        counts (:outcome-counts model)]
    (vec (for [o (range O)]
           (+ (nth priors o) (double (nth counts (+ base o))))))))

(defn modality-row-alphas [model modality action state]
  (let [{:keys [K base counts]}
        (modality-row-context model modality action state)
        priors (or (modality-prior-vector model modality action state K)
                   (vec (repeat K (double (:prior model)))))]
    (vec (for [o (range K)]
           (+ (nth priors o) (double (nth counts (+ base o))))))))
