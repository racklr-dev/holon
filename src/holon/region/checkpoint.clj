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
    (assoc state :rng-registry {:sampling {:seed (long (or (:seed state 1)) 1) :state (long (:seed state 1))}
                                 :birth-jitter {:seed (+ 1 (long (or (:seed state 1)))) :state (+ 1 (long (or (:seed state 1))))}
                                 :slot-allocation {:seed (+ 2 (long (or (:seed state 1)))) :state (+ 2 (long (or (:seed state 1))))}
                                 :arbiter {:seed (long (or (:seed state 1)) 1) :state (long (or (:seed state 1)))}
                                 :calibration {:seed (+ 3 (long (or (:seed state 1)))) :state (+ 3 (long (or (:seed state 1))))}
                                 :bootstrap {:seed 20261217 :state 20261217}})))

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

(defn restore
  "Restore state from checkpoint text/map. opts:
  :expected-checkpoint-version, :expected-schema-hashes, :expected-epochs,
  :expected-rng-registry, :explicit-remap {:from-version :to-version :entries}.
  Any version/schema/epoch/rng mismatch errors unless explicit versioned remap
  matches a checkpoint-version mismatch; accepted remap is recorded."
  ([cp] (restore cp {}))
  ([cp {:keys [expected-checkpoint-version expected-schema-hashes expected-epochs
               expected-rng-registry explicit-remap] :as opts}]
   (let [cp (decode cp)]
     (when-not (and (map? cp) (= checkpoint-version (long (:checkpoint-version cp 0))))
       (mismatch! :checkpoint-version-mismatch "invalid checkpoint schema/version"
                  {:got (:checkpoint-version cp)}))
     (let [cv (long (:checkpoint-version cp))]
       (when (and expected-checkpoint-version
                  (not= (long expected-checkpoint-version) cv))
         (if (and explicit-remap
                  (= cv (long (:from-version explicit-remap)))
                  (= (long expected-checkpoint-version) (long (:to-version explicit-remap)))
                  (sequential? (:entries explicit-remap)))
           :accepted
           (mismatch! :checkpoint-version-mismatch "checkpoint version mismatch"
                      {:expected expected-checkpoint-version :got cv}))))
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
           state (if (and explicit-remap
                          expected-checkpoint-version
                          (not= (long expected-checkpoint-version) (long (:checkpoint-version cp))))
                   (-> state
                       (update :ledger (fnil conj []) (assoc explicit-remap :kind :schema-migrate))
                       (update :remap-ledger (fnil conj []) explicit-remap))
                   state)]
       state))))

(defn roundtrip [state]
  (restore (encode (checkpoint state))))

(defn exact-restore? [a b]
  (= (encode (checkpoint a)) (encode (checkpoint b))))
