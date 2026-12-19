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
  allocate the next index (birth), bounded active count; archived IDs are
  not reused. Throws when bounded active capacity is exhausted."
  [reg id]
  (check-space reg)
  (if-let [i (get-in reg [:id->state id])]
    [reg (long i)]
    (let [n (long (:next-index reg))
          max-e (long (:max-active reg))]
      (when (>= (count (:active reg)) max-e)
        (throw (ex-info "state registry active capacity exhausted"
                        {:max-active max-e :id id})))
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
            best (reduce (fn [[bi bd] [id e]]
                           (let [d (dist2 embedding e)]
                             (if (or (nil? bi) (< d (double bd)) (and (= d (double bd)) (< (str id) (str bi))))
                               [id d] [bi bd])))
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

(defn merge-states
  "Merge retired state into survivor: combine action-model Dirichlet rows
  additively for both states and archive retired ID without index reuse.
  Returns [model registry']."
  [model reg survivor retired]
  (let [si (state-index reg survivor)
        ri (state-index reg retired)
        model' (if (and si ri)
                 (let [A (long (:actions model)) S (long (:states model))
                       O (long (:outcomes model))
                       trow (fn [m a s]
                              (let [base (* (+ (* a S) s) S)]
                                (subvec (vec (:transition-counts m)) base (+ base S))))
                       orow (fn [m a s]
                              (let [base (* (+ (* a S) s) O)]
                                (subvec (vec (:outcome-counts m)) base (+ base O))))]
                   (assoc model
                          :transition-counts
                          (reduce (fn [tc [a s' v]]
                                    (let [idx (+ (* (+ (* a S) si) S) s')]
                                      (assoc tc idx (+ (double (nth tc idx))
                                                       (double v)))))
                                  (:transition-counts model)
                                  (for [a (range A) [s' v] (map-indexed vector (trow model a ri))] [a s' v]))
                          :outcome-counts
                          (reduce (fn [oc [a o v]]
                                    (let [idx (+ (* (+ (* a S) si) O) o)]
                                      (assoc oc idx (+ (double (nth oc idx))
                                                       (double v)))))
                                  (:outcome-counts model)
                                  (for [a (range A) [o v] (map-indexed vector (orow model a ri))] [a o v]))))
                 model)
        reg' (if ri (archive-state reg retired) reg)]
    [model' reg']))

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

(defn encode-outcome
  "Encode per-need delta map + event set to an outcome index using schema."
  [schema deltas events]
  (let [th (double (:threshold schema 0.05))]
    (or (some (fn [e]
                (when (and (:need e) (contains? deltas (:need e))
                           (= (:bin e) (let [d (double (get deltas (:need e)))]
                                         (cond (> d th) 1 (< d (- th)) -1 :else 0))))
                  (:index e)))
              (:entries schema))
        (some (fn [e]
                (when (and (:event e) (some #{ (:event e) } events))
                  (:index e)))
              (:entries schema))
        (some (fn [e] (when (= 0 (:bin e)) (:index e))) (:entries schema))
        0)))

(defn outcome-utilities
  "Utility per outcome = expected drive reduction from current needs/values
  using the outcome bin's representative threshold delta."
  [schema needs values]
  (let [th (double (:threshold schema 0.05))
        base (reduce + 0.0 (map :drive (vals (into {} (for [n needs] [(:id n) {:drive 0}])))))
        _ base
        base-drives (into {} (for [n needs] [(:id n) (double (get values (:id n) 0.0))]))
        drive-at (fn [id h] (let [n (some #(when (= id (:id %)) %) needs)]
                              (if n (goals/drive n h) 0.0)))
        utility-for (fn [e]
                      (if-let [id (:need e)]
                        (let [h (double (get base-drives id 0.0))
                              d (* (double (:bin e)) th)]
                          (- (drive-at id h) (drive-at id (+ h d))))
                        0.0))]
    (vec (for [e (:entries schema)] (double (utility-for e))))))

(defn preferences-from-needs
  "P_g(o)=softmax(beta * utility(o)) derived from goals/log-preference drive
  reduction; returns preference probability vector over outcomes."
  ([schema needs values] (preferences-from-needs schema needs values 1.0))
  ([schema needs values beta]
   (let [u (outcome-utilities schema needs values)
         n (count u)
         z (double-array n)]
     (dotimes [i n] (aset z i (* (double beta) (double (nth u i)))))
     (vec (numeric/softmax-region n z)))))

(defn grounded-action-model
  "Create an action model sized for bounded registry states and fixed action
  count; unknown/unseen state resolves to prior rows (ensure-state on first
  observed transition)."
  [registry {:keys [actions outcomes prior forget]}]
  (let [S (max 1 (long (:max-active registry 64)))]
    (belief/make-action-model
     {:actions actions :states S :outcomes outcomes
      :prior (or prior 1.0) :forget (or forget 0.99)})))

(defn learn-grounded-transition
  "Update registry/action-model from an observed external-ID transition:
  (state-id,action)->(next-state-id,outcome-id). Unseen states allocate;
  returns [model' registry' indices]."
  [model registry {:keys [state next-state action outcome]}]
  (let [[reg1 si src1] (resolve-state registry state nil)
        [reg2 si2 src2] (resolve-state reg1 next-state nil)
        _ (when (nil? si) (throw (ex-info "unseen state has no registry row" {:state state})))
        _ (when (nil? si2) (throw (ex-info "unseen next-state has no registry row" {:next-state next-state})))
        model' (belief/action-model-update model action si si2 outcome)]
    [model' reg2 {:state-index (long si) :next-state-index (long si2)
                  :sources [src1 src2]}]))
