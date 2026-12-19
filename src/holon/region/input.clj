(ns holon.region.input
  "Generic input contract validation/normalization. No required self token,
  no domain ontology; optional hints are data only."
  (:require [holon.region.schema :as schema]))

(def hint-keys #{:coordinates :relations :groups :hierarchy :affinity})
(def channel-types #{:count :binary :categorical :binned})

(defn- fail [msg data]
  (throw (ex-info msg (merge {:error :invalid-input} data))))

(defn normalize-observation [o]
  (when-not (map? o) (fail "observation must be a map" {:observation o}))
  (let [id (or (:entity-id o) (:token o))
        feats (vec (or (:features o) (:slice o) []))
        val (double (or (:value o) 1.0))]
    (when (nil? id) (fail "observation requires :entity-id or :token" {:observation o}))
    (when-not (and (sequential? feats) (every? number? feats))
      (fail "observation :features must be numeric indices" {:observation o}))
    (cond-> {:entity-id id :features feats :value val}
      (:channel-id o) (assoc :channel-id (:channel-id o))
      (:outcome o) (assoc :outcome (:outcome o)))))

(defn validate-hints [hints]
  (when (some? hints)
    (when-not (map? hints) (fail "hints must be a map" {:hints hints}))
    (when-let [unknown (seq (remove hint-keys (keys hints)))]
      (fail "unknown hint keys" {:unknown (vec unknown)}))
    (doseq [[k v] hints]
      (case k
        :coordinates (when-not (map? v) (fail ":coordinates must be a map" {:value v}))
        :affinity (when-not (or (map? v) (sequential? v))
                    (fail ":affinity must be a map or sequence" {:value v}))
        (when-not (or (map? v) (sequential? v))
          (fail (str k " must be a map or sequence") {:value v})))))
  hints)

(defn validate-event [ev]
  (when-not (map? ev) (fail "event must be a map" {:event ev}))
  (when (and (some? (:event-index ev))
             (not (and (integer? (:event-index ev)) (pos? (:event-index ev)))))
    (fail "event-index must be a positive integer" {:event-index (:event-index ev)}))
  (when (and (some? (:observations ev)) (not (sequential? (:observations ev))))
    (fail ":observations must be sequential" {:observations (:observations ev)}))
  (when (and (some? (:channels ev)) (not (map? (:channels ev))))
    (fail ":channels must be a map" {:channels (:channels ev)}))
  (when (and (some? (:actions ev)) (not (map? (:actions ev))))
    (fail ":actions must be a map" {:actions (:actions ev)}))
  (validate-hints (:hints ev))
  (when-let [ce (seq (:channel-events ev))]
    (doseq [e ce]
      (when-not (and (map? e) (:channel-id e) (contains? e :outcome))
        (fail "channel-event requires :region-id/:channel-id/:outcome"
              {:channel-event e}))))
  (let [normalized
        (cond-> {:observations (mapv normalize-observation (or (:observations ev) []))
                 :channels (or (:channels ev) {})
                 :actions (or (:actions ev) {})
                 :hints (or (:hints ev) {})
                 :channel-events (vec (or (:channel-events ev) []))}
          (some? (:event-index ev)) (assoc :event-index (long (:event-index ev)))
          (some? (:goals ev)) (assoc :goals (:goals ev))
          (some? (:outcome ev)) (assoc :outcome (:outcome ev)))]
    ;; Preserve generic extra event attributes (e.g. adapter record lists) while
    ;; normalizing the frozen generic fields.
    (merge ev normalized)))

(defn validate-channel-schema
  "Validate a declared generic channel schema map."
  [{:keys [channel-id type K prior support-bins] :as ch}]
  (when-not (contains? channel-types type)
    (fail "unknown channel type" {:type type}))
  (when-not (and (integer? K) (pos? (long K)))
    (fail "channel K must be a positive integer" {:K K}))
  (when (nil? channel-id) (fail "channel requires :channel-id" {:channel ch}))
  (when (nil? support-bins)
    (fail "channel requires declared :support-bins" {:channel-id channel-id}))
  (when (and (= type :binary) (not= (long K) 2))
    (fail "binary channel K must be 2" {:K K}))
  (schema/channel-schema ch))

(defn validate-input
  "Validate a generic adapter input map. Entities/tokens and self labels are
  optional; events carry generic observations/channels/actions/hints."
  [input]
  (when-not (map? input) (fail "input must be a map" {:input input}))
  (let [entities (vec (or (:entities input) []))
        events (vec (or (:events input) []))
        channels (or (:channel-schemas input) {})]
    (doseq [e entities]
      (when-not (map? e) (fail "entity must be a map" {:entity e}))
      (when (nil? (:id e)) (fail "entity requires :id" {:entity e})))
    (doseq [[cid ch] channels]
      (validate-channel-schema (assoc ch :channel-id (or (:channel-id ch) cid))))
    (doseq [ev events] (validate-event ev))
    (validate-hints (:hints input))
    {:entities entities
     :events events
     :channel-schemas channels
     :hints (or (:hints input) {})
     :goals (or (:goals input) [])}))

(defn self-label? [input entity-id]
  (some #(and (or (= entity-id (:id %)) (= entity-id (:entity-id %)))
              (:self-label? %))
        (:entities input)))
