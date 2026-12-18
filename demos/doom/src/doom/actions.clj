(ns doom.actions
  "Data-driven action groups and mapping to ViZDoom button names. Policy
  action indices map through scenario action groups to generic action values
  ({:turn :left, :move :forward, :fire :on}); the sidecar turns those into
  available ViZDoom buttons.")

(def group-actions
  {:turn [:left :still :right]
   :move [:forward :still :back]
   :fire [:off :on]
   :strafe [:left :still :right]
   :use [:off :on]})

(defn make-groups
  "Groups from scenario config: vector of group ids or {:id ..} maps.
  Returns policy-compatible groups with action count :actions plus the
  ordered action values in :values. A group with :components (e.g. an
  adapter-level joint [:turn :fire] group) keeps :components and its action
  values are component-value vectors of matching length."
  [spec]
  (mapv (fn [g]
          (let [id (if (map? g) (:id g) g)
                vals (vec (or (:actions g) (group-actions id)))
                comps (when (map? g) (:components g))]
            (when-not (seq vals)
              (throw (ex-info "action group has no actions" {:group g})))
            (when comps
              (when-not (= (count comps) (count (first vals)))
                (throw (ex-info "compound action values must match :components"
                                {:group g}))))
            (cond-> {:id id :actions (count vals) :values vals}
              comps (assoc :components (vec comps)))))
        spec))

(defn actions-map
  "Action index vector -> {group-id action-keyword}; a compound group with
  :components expands its selected vector value into component action keys."
  [groups action-indices]
  (reduce (fn [m [{:keys [id values components]} idx]]
            (let [v (nth values (long idx))]
              (if components
                (merge m (zipmap components v))
                (assoc m id v))))
          {}
          (map vector groups action-indices)))

(def ^:private button-for
  {[:turn :left] [:TURN_LEFT :MOVE_LEFT]
   [:turn :right] [:TURN_RIGHT :MOVE_RIGHT]
   [:turn :still] []
   [:move :forward] [:MOVE_FORWARD]
   [:move :back] [:MOVE_BACKWARD]
   [:move :still] []
   [:strafe :left] [:MOVE_LEFT]
   [:strafe :right] [:MOVE_RIGHT]
   [:strafe :still] []
   [:fire :on] [:ATTACK]
   [:fire :off] []
   [:use :on] [:USE]
   [:use :off] []})

(defn buttons-for
  "Set of ViZDoom button names pressed for generic action map. Chooses the
  first available alternative for a generic action and ignores unavailable
  actions (e.g. move back in scenarios with no backward button)."
  [action-map available-buttons]
  (let [avail (set (map #(clojure.string/upper-case (name %)) available-buttons))]
    (into #{}
          (keep (fn [[group val]]
                  (some (fn [b]
                          (let [nm (clojure.string/upper-case (name b))]
                            (when (contains? avail nm) nm)))
                        (get button-for [group val]))))
          action-map)))

(defn action-map-for-indices [groups idxs available-buttons]
  (buttons-for (actions-map groups idxs) available-buttons))

(defn action-index [groups group-id action-value]
  (let [g (first (filter #(= group-id (:id %)) groups))]
    (.indexOf ^java.util.List (vec (:values g)) action-value)))
