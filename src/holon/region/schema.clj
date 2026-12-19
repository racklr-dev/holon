(ns holon.region.schema
  "Canonical EDN, SHA-256 digests, and versioned schema descriptors for the
  generic region/decision/calibration modules."
  (:require [holon.canonical :as canonical]))

(set! *unchecked-math* true)

(def schema-version 1)
(def decision-schema
  {:schema-version 1
   :type :inert-decision-head
   :options [:o0 :o1]
   :option-dim 2
   :feature-width 40})

(defn canonical-edn
  "Canonical EDN text via shared holon.canonical."
  [x]
  (canonical/canonical-edn x))

(defn sha256
  "SHA-256 hex digest of UTF-8 string s via shared holon.canonical."
  [s]
  (canonical/sha256 s))

(def ^:private digest-cache-limit 4096)
(def ^:private digest-cache (atom {}))
(defn digest
  "Canonical SHA-256 digest of x. Pure result memoized in a bounded cache;
  cache metadata is never part of state equality or checkpoints."
  [x]
  (if-let [[_ v] (find @digest-cache x)]
    v
    (let [v (canonical/sha256 (canonical/canonical-edn x))]
      (swap! digest-cache
             (fn [m]
               (if (>= (count m) digest-cache-limit)
                 {x v}
                 (assoc m x v))))
      v)))
(defn full-equal? [a b]
  (= (canonical/canonical-edn a) (canonical/canonical-edn b)))

(defn channel-schema
  "Canonical frozen channel schema map."
  [{:keys [channel-id type K prior support-bins bin-edges source-version feature-encoding]}]
  {:schema-version schema-version
   :channel-id channel-id
   :type type
   :K (long (or K 1))
   :prior (or prior (if (= type :count) {:alpha 1.0 :beta 1.0}
                       (vec (repeat (long (or K 1)) 1.0))))
   :support-bins (or support-bins [{:lo 0 :hi :inf}])
   :bin-edges (vec (or bin-edges []))
   :source-version (or source-version 1)
   :feature-encoding (or feature-encoding {:kind :generic})})

(defn lattice-schema
  "Canonical lattice schema for a region's channels map keyed channel-id."
  [channels]
  {:schema-version schema-version
   :channels (into (sorted-map)
                   (for [[cid node] channels]
                     [cid (channel-schema (assoc (:schema node) :channel-id cid))]))})

(def ^:private lattice-hash-cache (atom {}))
(def ^:private lattice-hash-cache-limit 4096)
(defn- lattice-schema-key [channels]
  (into (sorted-map)
        (for [[cid node] channels]
          [cid (:schema node)])))
(defn lattice-schema-hash [channels]
  (let [k (lattice-schema-key channels)]
    (if-let [[_ v] (find @lattice-hash-cache k)]
      v
      (let [v (digest (lattice-schema channels))]
        (swap! lattice-hash-cache
               (fn [m]
                 (if (>= (count m) lattice-hash-cache-limit)
                   {k v}
                   (assoc m k v))))
        v))))

(def ^:private decision-hash
  (delay (canonical/sha256 (canonical/canonical-edn decision-schema))))
(defn decision-schema-hash [] @decision-hash)
(defn decision-schema-canonical [] decision-schema)

(defn output-schema [version capacity slot-width]
  {:schema-version schema-version
   :code-space-version (long (or version 1))
   :capacity (long (or capacity 4096))
   :slot-width (long (or slot-width 32))})
(def ^:private output-hash-cache (atom {}))
(defn output-schema-hash [version capacity slot-width]
  (let [k [(long (or version 1)) (long (or capacity 4096)) (long (or slot-width 32))]]
    (if-let [[_ v] (find @output-hash-cache k)]
      v
      (let [v (digest (output-schema version capacity slot-width))]
        (swap! output-hash-cache assoc k v)
        v))))

(defn schema-hashes [state]
  {:lattice (digest (into (sorted-map)
                          (for [[rid r] (:regions state)]
                            [rid (lattice-schema (:channels r))])))
   :decision (decision-schema-hash)
   :output (output-schema-hash (get-in state [:codespace :version] 1)
                               (get-in state [:codespace :capacity] 4096)
                               (get-in state [:codespace :slot-width] 32))})
