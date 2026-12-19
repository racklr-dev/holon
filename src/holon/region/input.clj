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
        f0 (or (:features o) (:slice o) [])
        feats (if (vector? f0) f0 (vec f0))
        val (double (or (:value o) 1.0))]
    (when (nil? id) (fail "observation requires :entity-id or :token" {:observation o}))
    (when-not (and (sequential? feats) (every? number? feats))
      (fail "observation :features must be numeric indices" {:observation o}))
    (if (and (double? (:value o))
             (vector? f0)
             (= 3 (count o))
             (contains? o :entity-id)
             (contains? o :features)
             (contains? o :value))
      o
      (let [cid (:channel-id o)
            outcome (:outcome o)
            base {:entity-id id :features feats :value val}]
        (if cid
          (if outcome
            (assoc base :channel-id cid :outcome outcome)
            (assoc base :channel-id cid))
          (if outcome (assoc base :outcome outcome) base))))))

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

(defn- normalized-observation-fast? [o]
  (and (map? o)
       (= 3 (count o))
       (some? (:entity-id o))
       (double? (:value o))
       (vector? (:features o))
       (every? number? (:features o))))

(defn validate-event-at
  "Validate ev with a forced event index (used by commit to avoid rebuilding
  the input map with an assoc before validation)."
  [ev forced-index]
  (when-not (map? ev) (fail "event must be a map" {:event ev}))
  (let [event-index forced-index
        observations (:observations ev)
        channels (:channels ev)
        actions (:actions ev)
        hints (:hints ev)
        channel-events (:channel-events ev)
        goals (:goals ev)
        outcome (:outcome ev)]
    (when (and (some? event-index)
               (not (and (integer? event-index) (pos? event-index))))
      (fail "event-index must be a positive integer" {:event-index event-index}))
    (when (and (some? observations) (not (sequential? observations)))
      (fail ":observations must be sequential" {:observations observations}))
    (when (and (some? channels) (not (map? channels)))
      (fail ":channels must be a map" {:channels channels}))
    (when (and (some? actions) (not (map? actions)))
      (fail ":actions must be a map" {:actions actions}))
    (when (some? hints) (validate-hints hints))
    (when-let [ce (seq channel-events)]
      (doseq [e ce]
        (when-not (and (map? e) (:channel-id e) (contains? e :outcome))
          (fail "channel-event requires :region-id/:channel-id/:outcome"
                {:channel-event e}))))
    (let [obs (or observations [])
          fast-obs? (and (vector? observations)
                         (loop [i 0 n (count observations)]
                           (if (< i n)
                             (if (normalized-observation-fast? (nth observations i))
                               (recur (inc i) n)
                               false)
                             true)))
          norm-obs (if fast-obs? observations (mapv normalize-observation obs))
          ce-vec (cond (vector? channel-events) channel-events
                       (nil? channel-events) []
                       :else (vec channel-events))
          plain? (and (= 3 (count ev))
                      (contains? ev :observations)
                      (contains? ev :channels)
                      (contains? ev :actions)
                      (some? event-index))
          base (cond
                 plain?
                 {:event-index (long event-index)
                  :observations norm-obs
                  :channels (or channels {})
                  :actions (or actions {})
                  :hints (or hints {})
                  :channel-events ce-vec}
                 (some? event-index)
                 (assoc ev
                        :event-index (long event-index)
                        :observations norm-obs
                        :channels (or channels {})
                        :actions (or actions {})
                        :hints (or hints {})
                        :channel-events ce-vec)
                 :else
                 (assoc ev
                        :observations norm-obs
                        :channels (or channels {})
                        :actions (or actions {})
                        :hints (or hints {})
                        :channel-events ce-vec))
          base (if (some? goals) (assoc base :goals goals) base)]
      ;; Preserve generic extra event attributes while normalizing frozen
      ;; generic fields.
      (if (some? outcome) (assoc base :outcome outcome) base))))
(defn validate-event [ev] (validate-event-at ev (:event-index ev)))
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
