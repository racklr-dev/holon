(ns holon.region.checkpoint
  "Canonical EDN checkpoint encode/decode/restore for complete C0 state,
  including RNG states, schema hashes, epochs, tombstones, scope mappings,
  slots/remap ledger, affinity scheduler, provenance, beliefs/decisions and
  consumer remap. Version/epoch/schema mismatch errors unless explicit
  versioned remap is supplied."
  (:require [clojure.edn :as edn]
            [holon.region.schema :as schema]))

(def checkpoint-version 1)

(defn- long-array? [x]
  (= (type (long-array 0)) (type x)))

(defn serialize-value
  "Convert long-array RNG states to EDN-safe maps; recursively canonical."
  [x]
  (cond
    (long-array? x)
    {:__array-type__ :long
     :values (vec (for [i (range (alength ^longs x))] (aget ^longs x i)))}
    (map? x) (into {} (for [[k v] x] [k (serialize-value v)]))
    (vector? x) (mapv serialize-value x)
    (list? x) (apply list (map serialize-value x))
    (set? x) (set (map serialize-value x))
    :else x))

(defn deserialize-value [x]
  (cond
    (and (map? x) (= :long (:__array-type__ x)) (vector? (:values x)))
    (let [vs (:values x) a (long-array (count vs))]
      (dotimes [i (count vs)] (aset a i (long (nth vs i))))
      a)
    (map? x) (into {} (for [[k v] x] [k (deserialize-value v)]))
    (vector? x) (mapv deserialize-value x)
    (list? x) (apply list (map deserialize-value x))
    (set? x) (set (map deserialize-value x))
    :else x))

(defn state-with-rng-registry [state]
  (if (:rng-registry state)
    state
    (let [seed (long (or (:seed state) 1))]
      (assoc state :rng-registry
             {:sampling {:seed seed :state seed}
              :birth-jitter {:seed (+ 1 seed) :state (+ 1 seed)}
              :slot-allocation {:seed (+ 2 seed) :state (+ 2 seed)}
              :arbiter {:seed seed :state seed}
              :calibration {:seed (+ 3 seed) :state (+ 3 seed)}
              :bootstrap {:seed 20261217 :state 20261217}}))))

(defn checkpoint
  "Build a checkpoint envelope map for state."
  [state]
  (let [state (state-with-rng-registry state)]
    {:checkpoint-version checkpoint-version
     :schema-version schema/schema-version
     :schema-hashes (schema/schema-hashes state)
     :rng-registry (serialize-value (:rng-registry state))
     :epochs {:observation (:observation-epoch state 0)
              :stream (:stream-event-index state 0)
              :region-map (:region-map-epoch state 0)
              :output (:output-epoch state 0)}
     :state (serialize-value state)}))

(defn encode [cp]
  (schema/canonical-edn (if (map? cp) cp (checkpoint cp))))

(defn decode
  "Decode checkpoint EDN text or envelope map; returns envelope map."
  [text-or-cp]
  (if (string? text-or-cp)
    (edn/read-string text-or-cp)
    text-or-cp))

(defn- mismatch! [error msg data]
  (throw (ex-info msg (merge {:error error} data))))

(defn- version->long
  "Coerce an integer-valued checkpoint version number to long without throwing
  on non-numeric or non-integral values (returns nil)."
  [v]
  (when (number? v)
    (try
      (let [n (long v)]
        (when (or (integer? v) (== (double v) (double n)))
          n))
      (catch Throwable _ nil))))

(defn restore
  "Restore state from checkpoint text/map. opts:
  :expected-checkpoint-version, :expected-schema-hashes, :expected-epochs,
  :expected-rng-registry, :explicit-remap {:from-version :to-version :entries}.
  Any version/schema/epoch/rng mismatch errors unless explicit versioned remap
  matches a checkpoint-version mismatch; accepted remap is recorded."
  ([cp] (restore cp {}))
  ([cp {:keys [expected-checkpoint-version expected-schema-hashes expected-epochs
               expected-rng-registry explicit-remap] :as opts}]
   (let [cp (decode cp)
         raw-version (when (map? cp) (:checkpoint-version cp))
         cv (when (map? cp) (version->long raw-version))]
     (when-not (some? cv)
       (mismatch! :checkpoint-version-mismatch "invalid checkpoint schema/version"
                  {:got raw-version}))
     (let [exp-v (when (some? expected-checkpoint-version)
                   (version->long expected-checkpoint-version))
           target-version (long (or exp-v checkpoint-version))
           is-current? (= cv (long checkpoint-version))
           expected-mismatch? (and (some? expected-checkpoint-version)
                                   (not= exp-v cv))
           remap-from (when (map? explicit-remap)
                        (version->long (:from-version explicit-remap)))
           remap-to (when (map? explicit-remap)
                      (version->long (:to-version explicit-remap)))
           valid-remap? (and (map? explicit-remap)
                             (some? remap-from) (some? remap-to)
                             (= cv remap-from)
                             (= target-version remap-to)
                             (sequential? (:entries explicit-remap)))
           migration? (or (not is-current?) expected-mismatch?)]
       (when (and migration? (not valid-remap?))
         (mismatch! :checkpoint-version-mismatch "checkpoint version mismatch"
                    {:expected (or expected-checkpoint-version checkpoint-version)
                     :got raw-version}))
       (when (and expected-schema-hashes
                  (not= expected-schema-hashes (serialize-value (:schema-hashes cp))))
         (mismatch! :checkpoint-schema-mismatch "checkpoint schema hashes mismatch"
                    {:expected expected-schema-hashes :got (:schema-hashes cp)}))
       (when (and expected-epochs
                  (not= expected-epochs (:epochs cp)))
         (mismatch! :checkpoint-epoch-mismatch "checkpoint epoch mismatch"
                    {:expected expected-epochs :got (:epochs cp)}))
       (when (and expected-rng-registry
                  (not= (serialize-value expected-rng-registry) (:rng-registry cp)))
         (mismatch! :checkpoint-rng-mismatch "checkpoint RNG registry mismatch"
                    {:expected (serialize-value expected-rng-registry) :got (:rng-registry cp)}))
       (let [state (deserialize-value (:state cp))
             record (assoc explicit-remap :kind :schema-migrate :ledger-version 1
                           :tx-id (long (or (:observation-epoch state 0) 0)))
             state (if (and migration? valid-remap?)
                     (-> state
                         (update :ledger (fnil conj []) record)
                         (update :remap-ledger (fnil conj []) record))
                     state)]
         state)))))

(defn roundtrip [state]
  (restore (encode (checkpoint state))))

(defn exact-restore? [a b]
  (= (encode (checkpoint a)) (encode (checkpoint b))))
