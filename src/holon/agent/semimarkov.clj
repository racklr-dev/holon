(ns holon.agent.semimarkov
  "Generic sparse option-indexed Semi-Markov belief model.

  Stores only visited (state, option) rows keyed by external state/option IDs
  (no dense A*S*S matrices), with Dirichlet transition/outcome counts over the
  shared grounding outcome schema indices, sparse portal exit distributions,
  and per-(state, option) Gamma-Poisson sojourn duration nodes. EDN-safe,
  deterministic pure updates, opt-in/default-off."
  (:require [clojure.edn :as edn]
            [holon.agent.semimarkov-duration :as dur]
            [holon.agent.semimarkov-validation :as val]
            [holon.canonical :as canon]))

(set! *unchecked-math* true)

(def schema-version val/schema-version)
(def defaults
  {:outcomes 1
   :max-degree 8
   :prior 1.0
   :forget 0.99
   :duration-prior {:shape 1.0 :rate 1.0}})

(def validate-model val/validate-model)
(def check-factor val/check-factor)
(def option-id val/option-id)
(def stay-option-id val/stay-option-id)
(def reach-option-id val/reach-option-id)

(def duration-node dur/duration-node)
(def rate-mean dur/rate-mean)
(def rate-variance dur/rate-variance)
(def duration-predictive-mean dur/duration-predictive-mean)
(def duration-predictive-variance dur/duration-predictive-variance)
(def duration-mean dur/duration-mean)
(def duration-variance dur/duration-variance)
(def duration-upper-bound dur/duration-upper-bound)
(def duration-discount-for dur/duration-discount-for)
(def duration-discount dur/duration-discount)
(def duration-cost dur/duration-cost)
(def update-duration dur/update-duration)
(def forget-duration dur/forget-duration)
(def shock-duration dur/shock-duration)
(def merge-durations dur/merge-durations)

(defn make-model
  "Create a sparse Semi-Markov model. Options: :outcomes positive int,
  :states/:state-universe optional declared state ids, :max-degree positive
  int (default 8), :prior positive finite (default 1.0), :forget in [0,1]
  (default 0.99), :duration-prior {:shape :rate} (default 1/1)."
  ([] (make-model {}))
  ([opts]
   (assoc (val/validate-construction opts)
          :type :semi-markov-model
          :options {}
          :state-options {}
          :transition-counts {}
          :outcome-counts {}
          :failure-counts {}
          :damage-totals {}
          :portals {}
          :durations {}
          :observations 0)))

(defn available-options
  "Ordered local option ids available in `state` (stay first then reach by
  canonical target order)."
  [model state]
  (vec (get-in model [:state-options state] [])))

(defn- check-local-options! [model state adjacent]
  (val/validate-model model)
  (when-not (sequential? adjacent)
    (val/bad! "adjacent targets must be sequential"
              {:state state :adjacent adjacent}))
  (when (and (some? (:state-universe model))
             (not (contains? (set (:state-universe model)) state)))
    (val/bad! "unknown state" {:state state})))

(defn- local-option-spec [state targets]
  (let [stay-id (val/stay-option-id state)
        stay {:id stay-id :kind :stay :source state
              :target state :local-index 0}
        reach (map-indexed
               (fn [i target]
                 (let [oid (val/reach-option-id state target)]
                   [oid {:id oid :kind :reach :source state
                         :target target :local-index (inc (long i))}]))
               targets)]
    [(into [stay-id] (map first) reach)
     (into {stay-id stay} reach)]))

(defn- removed-option-ids [model state new-ids]
  (let [keep (set new-ids)
        old (get-in model [:state-options state] [])
        sourced (for [[oid opt] (:options model)
                      :when (= state (:source opt))
                      :when (not (contains? keep oid))]
                  oid)]
    (into (set (remove keep old)) sourced)))

(defn- removed-reach-targets [model removed-ids]
  (into #{}
        (keep (fn [oid]
                (let [opt (get-in model [:options oid])]
                  (when (= :reach (:kind opt))
                    (:target opt)))))
        removed-ids))

(defn- drop-rows-where [model dropped-key?]
  (let [clean (fn [m] (into {} (remove dropped-key?) m))]
    (-> model
        (update :transition-counts clean)
        (update :outcome-counts clean)
        (update :failure-counts clean)
        (update :damage-totals clean)
        (update :durations clean))))

(defn- drop-local-rows [model state removed-ids]
  (drop-rows-where model
                   (fn [[[s oid] _]]
                     (and (= s state) (contains? removed-ids oid)))))

(defn- prune-portal-rows [portals state remove-targets keep-targets]
  (into {}
        (remove (fn [[[s t] _]]
                  (and (= s state)
                       (contains? remove-targets t)
                       (not (contains? keep-targets t)))))
        portals))

(defn set-local-options
  "Set the local relational option set for `state`: stay + reach to each
  distinct adjacent target (excluding state), sorted canonically and capped
  at `:max-degree`. Rows of removed options are pruned to keep sparse storage
  bounded. Returns updated model."
  [model state adjacent]
  (check-local-options! model state adjacent)
  (let [md (long (:max-degree model))
        targets (vec (take (dec md)
                           (canon/sort-canonical (remove #(= state %) adjacent))))
        [new-ids new-opts] (local-option-spec state targets)
        removed-ids (removed-option-ids model state new-ids)
        keep-targets (set targets)
        remove-targets (removed-reach-targets model removed-ids)
        m (-> model
              (update :options #(merge (apply dissoc % removed-ids) new-opts))
              (assoc-in [:state-options state] new-ids))]
    (-> m
        (drop-local-rows state removed-ids)
        (assoc :portals (prune-portal-rows (:portals model)
                                           state remove-targets keep-targets)))))

(defn- decay-map-entry [m k ^double factor]
  (if (contains? m k)
    (let [row' (canon/decay-map (get m k) factor)]
      (if (empty? row') (dissoc m k) (assoc m k row')))
    m))

(defn- decay-counts-if-present [model map-key k ^double factor]
  (update model map-key decay-map-entry k factor))

(defn- nonzero-number? [v]
  (not= 0.0 (double v)))

(defn- scale-entry [m k ^double factor keep?]
  (if (contains? m k)
    (let [v (* factor (double (get m k 0.0)))]
      (if (keep? v) (assoc m k v) (dissoc m k)))
    m))

(defn- decay-duration-entry [m k ^double factor]
  (if-let [node (get m k)]
    (assoc m k (forget-duration node factor))
    m))

(defn- decay-duration-if-present [model state oid ^double factor]
  (update model :durations decay-duration-entry [state oid] factor))

(defn- row-forget-apply [model state oid ^double factor]
  (let [k [state oid]]
    (-> model
        (decay-counts-if-present :transition-counts k factor)
        (decay-counts-if-present :outcome-counts k factor)
        (update :failure-counts scale-entry k factor pos?)
        (update :damage-totals scale-entry k factor nonzero-number?)
        (update :durations decay-duration-entry k factor))))

(defn forget-row
  "Decay one (state, option) row (transition/outcome/failure/damage and
  duration node toward its prior) by factor in [0,1]."
  [model state oid factor]
  (val/validate-model model)
  (val/check-option! model state oid)
  (row-forget-apply model state oid (check-factor factor "forget")))

(defn shock-discount-row
  "Shock-discount one (state, option) row by factor in [0,1]."
  [model state oid factor]
  (val/validate-model model)
  (val/check-option! model state oid)
  (row-forget-apply model state oid (check-factor factor "shock")))

(defn- shock-portal-row [[k row] state ^double factor]
  (if (= (first k) state)
    (let [row' (canon/decay-map row factor)]
      (when (seq row') [k row']))
    [k row]))

(defn- shock-portal-rows-for-state [model state ^double factor]
  (update model :portals
          (fn [pm]
            (into {} (keep #(shock-portal-row % state factor)) pm))))

(defn shock-discount-state
  "Shock-discount all option rows and portal rows sourced from `state`."
  [model state factor]
  (val/validate-model model)
  (let [f (check-factor factor "shock")
        opts (vec (get-in model [:state-options state] []))
        row-opts (into (set opts)
                       (for [[[s oid] _] (:transition-counts model)
                             :when (= s state)] oid))
        m (reduce (fn [m oid]
                    (if (contains? (:options m) oid)
                      (row-forget-apply m state oid f)
                      m))
                  model (sort-by canon/canonical-key row-opts))]
    (shock-portal-rows-for-state m state f)))

(defn shock-discount-option
  "Shock-discount all rows/portal rows for one option id."
  [model oid factor]
  (val/validate-model model)
  (let [opt (get-in model [:options oid])]
    (when-not opt (val/bad! "unknown option" {:option oid}))
    (let [s (:source opt)
          f (check-factor factor "shock")
          m (row-forget-apply model s oid f)]
      (if (= :reach (:kind opt))
        (update m :portals decay-map-entry [s (:target opt)] f)
        m))))

(defn transition-probs
  "Posterior predictive P(s'|state, option) as a map state->probability over
  `universe` (explicit 4th arg, or model :state-universe / derived known
  states). Includes symmetric Dirichlet prior mass for all universe states."
  ([model state oid] (transition-probs model state oid nil))
  ([model state oid universe]
   (val/validate-model model)
   (val/check-option! model state oid)
   (let [us (canon/sort-canonical (or universe (val/model-states model)))
         counts (get-in model [:transition-counts [state oid]] {})]
     (canon/dirichlet-map counts (double (:prior model)) us))))

(defn outcome-probs
  "Posterior predictive P(outcome|state, option) vector over model outcomes."
  [model state oid]
  (val/validate-model model)
  (val/check-option! model state oid)
  (let [O (long (:outcomes model))
        counts (get-in model [:outcome-counts [state oid]] {})
        dense (vec (for [o (range O)] (double (get counts o 0.0))))]
    (canon/dirichlet-vector dense (double (:prior model)) 0 O)))

(defn update-transition
  "Row-level transition observation: decay the transition row by :forget and
  increment next-state count. Leaves outcome/duration rows untouched."
  [model state oid next-state]
  (val/validate-model model)
  (val/check-option! model state oid)
  (when-not (val/state-known? model next-state)
    (val/bad! "unknown next-state" {:next-state next-state}))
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
  (val/validate-model model)
  (val/check-option! model state oid)
  (when-not (and (integer? outcome)
                 (<= 0 (long outcome) (dec (long (:outcomes model)))))
    (val/bad! "outcome index out of range"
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

(defn- decay-row-map [m ^double factor]
  (into {}
        (keep (fn [[k row]]
                (let [row' (canon/decay-map row factor)]
                  (when (seq row') [k row']))))
        m))

(defn- decay-scalar-map [m ^double factor]
  (reduce-kv (fn [out k v]
               (let [v' (* factor (double v))]
                 (if (nonzero-number? v') (assoc out k v') out)))
             {} m))

(defn- decay-duration-map [m ^double factor]
  (into {}
        (for [[k node] m]
          [k (forget-duration node factor)])))

(defn forget-model
  "Decay every count/portal/failure/damage row and every duration node toward
  its prior by factor in [0,1]."
  [model factor]
  (val/validate-model model)
  (let [f (check-factor factor "forget")]
    (if (== f 1.0)
      model
      (-> model
          (update :transition-counts decay-row-map f)
          (update :outcome-counts decay-row-map f)
          (update :failure-counts decay-scalar-map f)
          (update :damage-totals decay-scalar-map f)
          (update :portals decay-row-map f)
          (update :durations decay-duration-map f)))))

(defn- parse-observe-args [args]
  (case (count args)
    4 (conj (vec args) 1.0)
    5 (vec args)
    (val/bad! "observe-option expects 4 or 5 trailing arguments"
              {:args (count args)})))

(defn- validate-observe! [model [state oid next-state outcome tau]]
  (val/validate-model model)
  (val/check-option! model state oid)
  (when-not (val/state-known? model next-state)
    (val/bad! "unknown next-state" {:next-state next-state}))
  (when-not (and (integer? outcome)
                 (<= 0 (long outcome) (dec (long (:outcomes model)))))
    (val/bad! "outcome index out of range"
              {:outcome outcome :outcomes (:outcomes model)}))
  (when-not (and (canon/finite-number? tau) (>= (double tau) 1.0))
    (val/bad! "duration must be finite >= 1" {:duration tau})))

(defn- decay-observe-row [model k ^double factor]
  (if (== factor 1.0)
    model
    (-> model
        (decay-counts-if-present :transition-counts k factor)
        (decay-counts-if-present :outcome-counts k factor)
        (update :failure-counts scale-entry k factor pos?)
        (update :damage-totals scale-entry k factor nonzero-number?)
        (decay-duration-if-present (first k) (second k) factor))))

(defn- bump-transition [model k next-state]
  (assoc-in model [:transition-counts k next-state]
            (inc (double (get-in model [:transition-counts k next-state] 0.0)))))

(defn- bump-outcome [model k outcome]
  (update model :outcome-counts
          (fn [m]
            (let [row (get m k {})]
              (assoc m k (assoc row (long outcome)
                                (inc (double (get row (long outcome) 0.0)))))))))

(defn- bump-duration [model k tau]
  (let [node (or (get-in model [:durations k])
                 (dur/duration-node-default model))]
    (assoc-in model [:durations k] (dur/update-duration-node node tau))))

(defn observe-option
  "Observe one terminated/observed option step: decay the (state, option) row
  by :forget, increment transition to next-state and shared outcome index, and
  update the Gamma-Poisson duration node with tau (default 1). Does not
  increment failure stats, but decays existing failure/damage rows with the
  row (use update-portal/record-failure to record new portals/failures)."
  [model & args]
  (let [[state oid next-state outcome tau :as parsed] (parse-observe-args args)]
    (validate-observe! model parsed)
    (let [k [state oid]
          r (double (:forget model))]
      (-> model
          (decay-observe-row k r)
          (bump-transition k next-state)
          (bump-outcome k outcome)
          (bump-duration k tau)
          (update :observations #(inc (long (or % 0))))))))

(defn record-failure
  "Record intended-option failure and accumulated damage/drive-delta against
  (state, option), distinct from transition/outcome predictive counts.
  Existing failure/damage decays by :forget before increment."
  [model state oid damage]
  (val/validate-model model)
  (val/check-option! model state oid)
  (when-not (canon/finite-number? damage)
    (val/bad! "damage must be finite" {:damage damage}))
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
  (val/validate-model model)
  (when-not (val/state-known? model source)
    (val/bad! "unknown portal source state" {:source source}))
  (when-not (val/state-known? model target)
    (val/bad! "unknown portal target state" {:target target}))
  (when (nil? exit-micro)
    (val/bad! "portal exit microstate cannot be nil" {}))
  (let [k [source target]
        r (double (:forget model))
        row0 (get-in model [:portals k] {})
        row1 (if (== r 1.0) row0 (canon/decay-map row0 r))
        row2 (assoc row1 exit-micro
                    (inc (double (get row1 exit-micro 0.0))))]
    (assoc-in model [:portals k] row2)))

(defn portal-distribution
  "Normalized portal distribution for source->target:
  {:probs {exit-micro p} :support [[exit-micro p] ...] :total n}."
  [model source target]
  (val/validate-model model)
  (let [row (get-in model [:portals [source target]] {})
        total (reduce + 0.0 (map #(double (val %)) row))
        keys-sorted (sort-by canon/canonical-key (keys row))]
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
  (val/validate-model model)
  (let [f (check-factor factor "portal forget")
        k [source target]]
    (if (contains? (:portals model) k)
      (let [row' (canon/decay-map (get-in model [:portals k]) f)]
        (if (empty? row')
          (update model :portals dissoc k)
          (assoc-in model [:portals k] row')))
      model)))

(defn shock-discount-portal
  "Shock-discount portal counts for source->target by factor in [0,1]."
  [model source target factor]
  (forget-portal model source target factor))

(defn- add-values [x y]
  (+ (double x) (double y)))

(defn- merge-row-maps [a b]
  (merge-with (fn [ra rb] (merge-with add-values ra rb)) a b))

(defn- merge-sum-map [ma mb]
  (merge-with add-values ma mb))

(defn- check-merge-compatible [a b]
  (doseq [k [:outcomes :prior :forget :max-degree :duration-prior]]
    (when-not (= (get a k) (get b k))
      (val/bad! "cannot merge incompatible semi-markov models"
                {:field k :a (get a k) :b (get b k)}))))

(defn- merged-universe [a b]
  (let [ua (:state-universe a)
        ub (:state-universe b)]
    (when (or ua ub) (canon/sort-canonical (concat ua ub)))))

(defn- options-for-state [model state]
  (filter #(= state (:source %)) (vals (:options model))))

(defn- state-option-union [a b state]
  (let [opts (concat (options-for-state a state) (options-for-state b state))
        targets (canon/sort-canonical
                 (keep #(when (= :reach (:kind %)) (:target %)) opts))]
    {:stay? (boolean (some #(= :stay (:kind %)) opts))
     :targets targets}))

(defn- capped-targets [md stay? targets]
  (let [slots (max 0 (- (long md) (if stay? 1 0)))]
    (vec (take slots targets))))

(defn- state-option-ids [state stay? targets]
  (let [reach (mapv #(val/reach-option-id state %) targets)]
    (if stay? (into [(val/stay-option-id state)] reach) reach)))

(defn- option-record-lookup [a b oid]
  (or (get-in a [:options oid]) (get-in b [:options oid])))

(defn- reindexed-local-options [a b ids]
  (into {}
        (map-indexed
         (fn [i oid]
           [oid (assoc (option-record-lookup a b oid)
                       :local-index (long i))])
         ids)))

(defn- merged-state-spec [a b state]
  (let [md (long (:max-degree a))
        {:keys [stay? targets]} (state-option-union a b state)
        kept (capped-targets md stay? targets)
        ids (state-option-ids state stay? kept)
        removed (remove (set kept) targets)]
    {:ids ids
     :records (reindexed-local-options a b ids)
     :removed-targets (into #{} (map (fn [t] [state t])) removed)}))

(defn- merged-option-specs [a b]
  (let [states (distinct (concat (keys (:state-options a))
                                 (keys (:state-options b))
                                 (map :source (vals (:options a)))
                                 (map :source (vals (:options b)))))]
    (into {} (map (fn [state] [state (merged-state-spec a b state)])) states)))

(defn- merged-option-tables [specs]
  (let [state-options (into {}
                            (map (fn [[state spec]] [state (:ids spec)]))
                            specs)
        options (into {}
                      (mapcat (fn [[_ spec]] (:records spec)))
                      specs)
        removed-targets (into #{} (mapcat :removed-targets (vals specs)))]
    {:options options
     :state-options state-options
     :removed-targets removed-targets
     :kept-oids (set (mapcat :ids (vals specs)))}))

(defn- merged-header [a b tables]
  {:schema-version schema-version
   :type :semi-markov-model
   :max-degree (:max-degree a)
   :prior (:prior a)
   :forget (:forget a)
   :outcomes (:outcomes a)
   :state-universe (merged-universe a b)
   :duration-prior (:duration-prior a)
   :options (:options tables)
   :state-options (:state-options tables)})

(defn- merged-count-tables [a b]
  {:transition-counts (merge-row-maps (:transition-counts a)
                                      (:transition-counts b))
   :outcome-counts (merge-row-maps (:outcome-counts a)
                                   (:outcome-counts b))
   :failure-counts (merge-sum-map (:failure-counts a) (:failure-counts b))
   :damage-totals (merge-sum-map (:damage-totals a) (:damage-totals b))
   :portals (merge-row-maps (:portals a) (:portals b))
   :durations (merge-with merge-durations (:durations a) (:durations b))
   :observations (+ (long (:observations a 0)) (long (:observations b 0)))})

(defn- prune-merged-option-rows [model kept-oids]
  (drop-rows-where model
                   (fn [[[_ oid] _]] (not (contains? kept-oids oid)))))

(defn- prune-merged-portals [portals removed-targets]
  (into {} (remove (fn [[k _]] (contains? removed-targets k))) portals))

(defn merge-models
  "Combine two compatible sparse Semi-Markov models additively: counts/
  portals/failures/durations combine and durations merge conjugately sharing
  prior. Per-state local options are unioned deterministically (stay first,
  canonically sorted reach targets), capped to :max-degree and reindexed
  0..n-1; option rows and portals for pruned options/targets are dropped.
  Throws on incompatible model constants."
  [a b]
  (val/validate-model a)
  (val/validate-model b)
  (check-merge-compatible a b)
  (let [tables (merged-option-tables (merged-option-specs a b))
        model (merge (merged-header a b tables)
                     (merged-count-tables a b))
        merged (-> model
                   (prune-merged-option-rows (:kept-oids tables))
                   (update :portals prune-merged-portals (:removed-targets tables)))]
    (val/validate-model merged)))

(defn snapshot
  "Validated EDN-safe deep snapshot of a model."
  [model]
  (-> model val/validate-model pr-str edn/read-string))

(defn restore
  "Validate and return a restored model snapshot."
  [snap]
  (val/validate-model snap))
