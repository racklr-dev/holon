(ns holon.agent.grounding
  "Generic grounding bridge between dynamic scope/region/codespace IDs,
  homeostatic need/drive changes and the discrete action-model/EFE interface.
  Stable external IDs bind deterministically to bounded latent-state indices
  via a registry (birth allocates, split allocates, merge combines rows,
  archive retains without reuse, unseen falls back to prior/nearest); outcome
  IDs are discretized per-need drive-delta bins plus optional event
  categories; EFE preference distributions derive from goals/log-preference
  drive reduction. Default-off, EDN-safe/checkpointable, no domain tokens."
  (:require [holon.agent.goals :as goals]
            [holon.numeric :as numeric]
            [holon.region.belief :as belief]))

(set! *unchecked-math* true)
(def schema-version 1)

(defn registry-capacity
  "Capacity for a monotonic, never-reusing state registry: explicit
  :max-basin-ids if configured, else generous headroom (64x active basin cap,
  at least 4096) so cumulative splits/relabels do not exhaust a registry sized
  only for currently active basins."
  [cfg]
  (let [cfg (or cfg {})]
    (long (or (:max-basin-ids cfg)
              (max 4096 (* 64 (long (:max-basins cfg 8))))))))

(defn make-state-registry
  ([] (make-state-registry {}))
  ([{:keys [max-active embeddings]}]
   {:schema-version schema-version :max-active (long (or max-active 64))
    :embeddings (or embeddings {}) :id->state {} :state->id {}
    :next-index 0 :active [] :archived {} :overflow 0}))

(defn- check-space [reg]
  (when-not (and (map? reg) (= schema-version (:schema-version reg)))
    (throw (ex-info "invalid state registry" {:registry reg})))
  reg)

(defn state-index [reg id] (get-in (check-space reg) [:id->state id]))
(defn state-id [reg idx] (get-in (check-space reg) [:state->id (long idx)]))

(defn ensure-state
  "Return [registry' idx]. Existing active IDs keep their index; unseen IDs
  allocate the next index (birth), bounded by :max-active / model state
  capacity on :next-index (archived IDs keep their indices and are never
  reused). Throws explicitly when bounded capacity is exhausted."
  [reg id]
  (check-space reg)
  (if-let [i (get-in reg [:id->state id])]
    [reg (long i)]
    (let [n (long (:next-index reg))
          max-e (long (:max-active reg))]
      (when (>= n max-e)
        (throw (ex-info "state registry active state capacity exhausted"
                        {:max-active max-e :next-index n
                         :active (count (:active reg)) :id id})))
      (let [reg' (-> reg
                     (assoc-in [:id->state id] n)
                     (assoc-in [:state->id n] id)
                     (assoc :next-index (inc n)
                            :active (conj (vec (:active reg)) id)))]
        [reg' n]))))

(defn archive-state [reg id]
  (if-let [i (state-index reg id)]
    (-> reg
        (update :id->state dissoc id)
        (update :state->id dissoc i)
        (update :active (fn [a] (vec (remove #{id} a))))
        (assoc-in [:archived id] {:index i :retained true}))
    reg))

(defn nearest-state
  "Deterministic nearest active state by embedding if present, else nil."
  [reg embedding]
  (let [emb (:embeddings reg)]
    (when (and (seq emb) (sequential? embedding))
      (let [dist2 (fn [a b] (reduce + 0.0 (map (fn [x y] (let [d (- (double x) (double y))] (* d d))) a b)))
            best (reduce (fn [best [id e]]
                           (let [d (dist2 embedding e)
                                 bi (nth best 0)
                                 bd (nth best 1)]
                             (cond
                               (nil? bi) [id d]
                               (< d (double bd)) [id d]
                               (and (= d (double bd))
                                    (neg? (compare (str id) (str bi)))) [id d]
                               :else best)))
                         [nil nil] emb)]
        (first best)))))

(defn resolve-state
  "Resolve external ID to [registry idx source]; unseen uses nearest embedding
  if provided (ensuring it) else returns [registry nil :prior]."
  [reg id embedding]
  (if-let [i (state-index reg id)]
    [reg (long i) :bound]
    (if-let [near (when (and (seq (:embeddings reg)) (nil? (state-index reg id)))
                    (nearest-state reg embedding))]
      (let [[r i] (ensure-state reg near)] [r i :nearest])
      [reg nil :prior])))

(defn- merge-state-sources [si ri s]
  (cond
    (= s ri) []
    (= s si) (if (= ri si) [si] [si ri])
    :else [s]))

(defn- merge-state-count-vector [model si ri merge-last?]
  (let [A (long (:actions model))
        S (long (:states model))
        D (if merge-last? S (long (:outcomes model)))
        counts (vec (get model (if merge-last?
                                 :transition-counts
                                 :outcome-counts)))]
    (vec (for [a (range A) s (range S) d (range D)
               :let [ss (merge-state-sources si ri s)
                     ds (if merge-last? (merge-state-sources si ri d) [d])]]
           (reduce + 0.0
                   (for [s0 ss d0 ds]
                     (double (nth counts (+ (* (+ (* a S) s0) D) d0)))))))))

(defn- registry-state-indices [registry]
  (vec (sort (distinct (keep #(get-in registry [:id->state %])
                              (:active registry))))))

(defn- merge-model-states [model si ri]
  (assoc model
         :transition-counts (merge-state-count-vector model si ri true)
         :outcome-counts (merge-state-count-vector model si ri false)))

(defn sync-action-model-indices
  "Sync action-model :active-state-indices with active registry state indices.
  Sets the key when the model tracks it or the registry has active states;
  preserves cached prepared matrices when the set is unchanged."
  [model registry]
  (if (and model registry)
    (let [idxs (registry-state-indices registry)]
      (if (or (contains? model :active-state-indices) (seq idxs))
        (belief/set-active-state-indices model idxs)
        model))
    model))

(defn reattach-action-model-caches
  "Reattach prepared-cache metadata to action models in cloned runtime state
  maps after arrays/clone-value strips metadata."
  [source target]
  (reduce (fn [t path]
            (let [s (get-in source path)
                  tm (get-in target path)]
              (if (and (map? s) (map? tm) (= :action-model (:type s)))
                (let [holder (belief/prepared-cache-holder s)]
                  (assoc-in t path
                            (belief/with-prepared-cache
                              tm (when holder @holder))))
                t)))
          target [[:regions :action-model] [:beliefs :action-model]]))

(defn merge-states
  "Merge retired state into survivor: collapse outgoing rows and incoming
  columns of the retired latent state into the survivor for both transition
  and outcome Dirichlet counts (retired row/columns become zero), then
  archive the retired external ID without index reuse. Returns
  [model registry']."
  [model reg survivor retired]
  (let [si (state-index reg survivor)
        ri (state-index reg retired)
        both? (and (some? si) (some? ri))]
    (cond
      (and both? (= (long si) (long ri))) [model reg]
      both? (let [reg' (archive-state reg retired)
                  m1 (belief/reset-prepared-cache
                      (merge-model-states model (long si) (long ri)))
                  m2 (if (contains? m1 :active-state-indices)
                       (belief/set-active-state-indices
                        m1 (registry-state-indices reg'))
                       m1)]
              [m2 reg'])
      :else [model (if (some? ri) (archive-state reg retired) reg)])))

(defn merge-region-maps
  "Update registry for region map lifecycle: new regions bind, retired regions
  archive, merged survivor/retired combine rows via merge-region-transition.
  regions map id -> {:members ...}; returns [registry']. IDs without active
  rows allocate on birth; split new ids allocate separate rows."
  [reg old-regions new-regions]
  (let [old-ids (set (keys old-regions))
        new-ids (set (keys new-regions))
        born (sort-by str (remove old-ids new-ids))
        dead (sort-by str (remove new-ids old-ids))
        reg (reduce (fn [r id] (first (ensure-state r id))) reg born)
        reg (reduce (fn [r id] (archive-state r id)) reg dead)]
    reg))

(defn make-outcome-schema
  "Outcome schema from needs: per-need delta bins (-,0,+ below/stable/above
  thresholds) plus optional event categories. Returns {:needs [...] :events
  [...] :bins [...] :size n} with stable outcome indices."
  ([needs] (make-outcome-schema needs [] {}))
  ([needs events] (make-outcome-schema needs events {}))
  ([needs events {:keys [threshold]}]
   (let [th (double (or threshold 0.05))
         needs (vec needs)
         event-ids (vec events)
         per (vec (for [need needs
                        bin [-1 0 1]
                        :let [id (:id need)
                              k (str (name id) ":" (if (neg? bin) :loss
                                                       (if (pos? bin) :gain :stable)))]]
                    {:id k :need id :bin bin :threshold th}))
         entries (vec (concat (map-indexed (fn [i b] (assoc b :index i)) per)
                              (map-indexed (fn [i ev]
                                             {:id (str "event:" (name ev)) :event ev
                                              :index (+ (count per) i)})
                                           event-ids)))]
     {:schema-version schema-version :needs needs :events event-ids
      :threshold th :entries entries :size (count entries)})))

(defn- need-span [need]
  (let [[lo hi] (goals/need-range need)
        span (- (double hi) (double lo))]
    (if (> span 1.0e-12) span 1.0)))

(defn- need-spans [schema]
  (into {} (for [n (:needs schema)] [(:id n) (need-span n)])))

(defn- changed-outcome-candidates [entries deltas th spans]
  (vec (for [e entries
             :when (and (:need e) (contains? deltas (:need e)))
             :let [d (double (get deltas (:need e) 0.0))
                   span (double (get spans (:need e) 1.0))
                   b (cond (> d th) 1 (< d (- th)) -1 :else 0)]
             :when (and (= (long (:bin e)) (long b))
                        (not (zero? (long b))))]
         {:index (:index e) :need (:need e) :bin (long b)
          :magnitude (/ (Math/abs d) span)})))

(defn- best-changed-outcome [changed]
  (when (seq changed)
    (first (sort-by (fn [c]
                      [(- (double (:magnitude c))) (long (:index c))])
                    changed))))

(defn- event-outcome-index [entries event-set]
  (some (fn [e]
          (when (and (:event e) (contains? event-set (:event e)))
            (:index e)))
        entries))

(defn- stable-outcome-index [entries deltas]
  (some (fn [e]
          (when (and (:need e) (= 0 (:bin e))
                     (contains? deltas (:need e)))
            (:index e)))
        entries))

(defn encode-outcome
  "Encode per-need deltas + event set to a deterministic outcome index:
  changed need bin (largest range-span-normalized |delta|, ties by schema
  order) wins, else a matching event category, else the first present need's
  stable bin, else 0."
  [schema deltas events]
  (let [th (double (:threshold schema 0.05))
        entries (:entries schema)
        changed (changed-outcome-candidates entries deltas th
                                            (need-spans schema))
        best (best-changed-outcome changed)
        event-index (event-outcome-index entries (set events))
        stable-index (stable-outcome-index entries deltas)]
    (or (:index best) event-index stable-index 0)))

(defn- need-inside? [need h]
  (let [[lo hi] (goals/need-range need)]
    (and (>= (double h) (double lo)) (<= (double h) (double hi)))))

(defn- need-move-utility [need h d]
  (let [span (need-span need)
        h2 (+ (double h) (* (double d) span))
        base (- (double (goals/drive need h))
                (double (goals/drive need h2)))
        sp (double (:setpoint need 0.0))
        w (double (or (:weight need) 1.0))
        shaped (/ (* w (- (Math/abs (- (double h) sp))
                          (Math/abs (- h2 sp))))
                  span)]
    (if (and (== 0.0 (double base))
             (need-inside? need h)
             (need-inside? need h2))
      shaped
      base)))

(defn- event-utility [opts event]
  (let [eus (or (:event-utilities opts) (:event-preferences opts) {})]
    (double (or (get eus event)
                (get eus (keyword event))
                (get eus (name event))
                0.0))))

(defn- need-outcome-utility [need bin {:keys [h th w needs values]}]
  (let [d (* (double bin) th)
        base (need-move-utility need h d)]
    (if (pos? (double w))
      (let [span (need-span need)
            h2 (+ (double h) (* d span))
            post-values (assoc (or values {}) (:id need) h2)
            total (goals/total-drive-at (vec needs) post-values)]
        (- (double base) (* (double w) (double total))))
      base)))

(defn outcome-utilities
  "Utility per outcome entry: need outcomes score drive reduction, with
  span-normalized setpoint-shaped utility for movement inside the healthy
  zero-drive range so health loss is negative and gain positive. Opt-in
  :sojourn-cost-weight (default 0.0) subtracts w times the post-move total
  drive across all needs (other needs held at current values, span-scaled h2)
  from every need outcome bin so lingering unmet needs cost neutral outcomes
  and healing outranks doing nothing. Event outcomes use opts
  :event-utilities/:event-preferences (default 0.0)."
  ([schema needs values] (outcome-utilities schema needs values {}))
  ([schema needs values opts]
   (let [by-id (into {} (for [n needs] [(:id n) n]))
         th (double (:threshold schema 0.05))
         opts (or opts {})
         sw (goals/top-down-number :sojourn-cost-weight
                                   (get opts :sojourn-cost-weight 0.0))]
     (vec
      (for [e (:entries schema)]
        (double
         (cond
           (:event e) (event-utility opts (:event e))
           (:need e) (if-let [need (get by-id (:need e))]
                       (need-outcome-utility
                        need (:bin e)
                        {:h (double (get values (:need e) 0.0))
                         :th th :w sw :needs needs :values values})
                       0.0)
           :else 0.0)))))))

(defn preferences-from-needs
  "P_g(o)=softmax(beta * utility(o)) derived from goals/log-preference drive
  reduction; returns preference probability vector over outcomes. The fourth
  argument may be a beta number or an opts map including :beta and
  outcome-utilities options such as :event-utilities or
  :sojourn-cost-weight."
  ([schema needs values] (preferences-from-needs schema needs values 1.0))
  ([schema needs values beta-or-opts]
   (let [opts (if (map? beta-or-opts) beta-or-opts {})
         beta (if (map? beta-or-opts)
                (double (:beta beta-or-opts 1.0))
                (double beta-or-opts))
         u (outcome-utilities schema needs values opts)
         n (count u)
         z (double-array n)]
     (dotimes [i n] (aset z i (* beta (double (nth u i)))))
     (vec (numeric/softmax-region n z)))))

(defn grounded-action-model
  "Create an action model sized for bounded registry states and fixed action
  count; unknown/unseen state resolves to prior rows (ensure-state on first
  observed transition). Tracks currently allocated registry state indices and
  an explicit novelty-prior allowance for unallocated states so symmetric
  prior mass does not dilute visited transition rows."
  [registry {:keys [actions outcomes prior forget novelty-prior]}]
  (let [S (max 1 (long (:max-active registry 64)))
        p (or prior 1.0)]
    (belief/make-action-model
     {:actions actions :states S :outcomes outcomes
      :prior p :forget (or forget 0.99)
      :active-state-indices (registry-state-indices registry)
      :novelty-prior (or novelty-prior p)})))

(defn learn-grounded-transition
  "Update registry/action-model from an observed external-ID transition:
  (state-id,action)->(next-state-id,outcome-id). Unseen states allocate;
  returns [model' registry' indices]."
  [model registry {:keys [state next-state action outcome]}]
  (let [[reg1 si src1] (resolve-state registry state nil)
        [reg2 si2 src2] (resolve-state reg1 next-state nil)
        _ (when (nil? si) (throw (ex-info "unseen state has no registry row" {:state state})))
        _ (when (nil? si2) (throw (ex-info "unseen next-state has no registry row" {:next-state next-state})))
        active (registry-state-indices reg2)
        model0 (if (contains? model :active-state-indices)
                 (belief/set-active-state-indices model active)
                 model)
        model' (belief/action-model-update model0 action si si2 outcome)]
    [model' reg2 {:state-index (long si) :next-state-index (long si2)
                  :sources [src1 src2]}]))
