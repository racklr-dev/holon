(ns bnm-compat.snapshot
  "Translation of legacy bayesian-news-model format-3 snapshots (file or
  ModelStore parts and BNM3 node rows) into the compat wrapper and a Holon
  lattice model. Never writes to the source store."
  (:require [bnm-compat.adapter :as adapter]
            [bnm.geo :as geo]
            [clojure.edn :as edn]
            [holon.lattice.model :as lat]
            [holon.lattice.track :as htrack]))

(set! *unchecked-math* true)

(def bnm-format-version 3)
(def bnm-magic 0x424E4D33)
(def bnm-saved-arrays
  [:h :last :ybar :smu :tmu :sa :ta :kappa :sk :tk :loss-own :loss-ch :disp])

(def shared-arrays
  "Legacy node arrays that map onto the same Holon node arrays."
  [:h :ybar :smu :tmu :sa :ta :kappa :sk :tk :loss-own :loss-ch :disp])

(def ^:private dcls (Class/forName "[D"))

(defn decode-bnm-node
  "Decode a BNM3 node blob into keyword -> double-array."
  [^bytes data]
  (when-not (bytes? data)
    (throw (ex-info "bnm node blob must be bytes" {:type (some-> data type)})))
  (let [bb (java.nio.ByteBuffer/wrap data)]
    (.order bb java.nio.ByteOrder/LITTLE_ENDIAN)
    (when-not (= (.getInt bb) (unchecked-int bnm-magic))
      (throw (ex-info "not a BNM3 node blob" {})))
    (let [narr (.getInt bb)]
      (when-not (= narr (count bnm-saved-arrays))
        (throw (ex-info "unsupported BNM3 node array count" {:count narr}))))
    (loop [ks bnm-saved-arrays out {}]
      (if (seq ks)
        (let [k (first ks)
              n (.getInt bb)
              a (double-array n)]
          (when (neg? n)
            (throw (ex-info "invalid BNM3 array length" {:key k :length n})))
          (dotimes [i n] (aset a i (.getDouble bb)))
          (recur (next ks) (assoc out k a)))
        out))))

(defn copy-legacy-arrays!
  "Copy shared legacy arrays into a Holon node, validating shapes."
  [node arrays]
  (doseq [k shared-arrays]
    (let [^doubles src (get arrays k)
          ^doubles dst (get node k)]
      (when-not (and (instance? dcls src) (instance? dcls dst))
        (throw (ex-info "legacy snapshot is missing a node array" {:id (:id node) :key k})))
      (when-not (= (alength src) (alength dst))
        (throw (ex-info "stored node array shape mismatch"
                        {:id (:id node) :key k :stored (alength src) :expected (alength dst)})))
      (System/arraycopy src 0 dst 0 (alength src))))
  node)

(defn wrapper-structure
  "The bnm-style structure (without :kind) from legacy or compat rows."
  [tracked linked]
  {:tracked tracked
   :nodes (vec (for [[row links] linked]
                 (merge {:id (:id row) :level (:level row)}
                        (select-keys links [:parents :neighbors :children]))))})

(defn legacy-model
  "Translate legacy bnm format-3 parts and rows into a compat wrapper with a
  Holon lattice model, marked legacy so the first save! rewrites the store."
  [{:keys [header volumes pending track]} rows]
  (when-not (= bnm-format-version (:format header))
    (throw (ex-info "unknown legacy model format" {:format (:format header)})))
  (let [cfg (adapter/merge-config (:config header))
        linked (sort-by (comp :order second)
                        (map (juxt identity (comp edn/read-string :links)) rows))
        structure (wrapper-structure (:tracked header) linked)
        ann-structure (adapter/annotate-structure structure)
        pool (lat/data->pool (:pool header))
        hconfig (adapter/holon-config cfg)
        lattice0 (lat/create ann-structure hconfig pool)
        nodes (:nodes lattice0)]
    (when-not (= (count linked) (count nodes))
      (throw (ex-info "snapshot structure/node count mismatch"
                      {:rows (count linked) :nodes (count nodes)})))
    (doseq [[[row links] node] (map vector linked nodes)]
      (let [sources (:sources links)]
        (when-not (and (= sources (:sources node))
                       (= (:id row) (:id node)))
          (throw (ex-info "stored node does not fit the structure"
                          {:id (:id row) :expected (:sources node) :stored sources}))))
      (copy-legacy-arrays! node (decode-bnm-node (:data row))))
    (let [exposure (or (:exposure header) {})
          scale (double (get-in cfg [:scale] 1000.0))
          e (reduce + 0.0 (vals exposure))
          unit (if (pos? e) (/ scale e) 1.0)
          bin (:bin header)
          stats (:stats header)
          holon-stats {:bins (long (or (:bins stats) 0))
                       :se 0.0
                       :points (double (or (:points stats) 0.0))}
          lattice (lat/refresh!
                   (assoc lattice0
                          :bin bin
                          :stats holon-stats
                          :unit unit))
          track-state (htrack/<-part track)
          vol (when volumes
                {:epoch (:epoch volumes)
                 :units (java.util.HashMap. ^java.util.Map (or (:units volumes) {}))})
          ids (mapv :id nodes)]
      {:config cfg
       :structure structure
       :index (adapter/structure-index structure)
       :bin bin
       :pending (or pending {})
       :exposure exposure
       :volumes vol
       :stats (or stats {:bins 0 :sq-log-err 0.0 :sq-log-err-base 0.0 :points 0.0})
       :calibration (:calibration header)
       :spread (:spread header)
       :track track-state
       :pool pool
       :lattice lattice
       :saved {:bin bin :ids ids :track track-state :legacy? true}
       :compat/routes (java.util.HashMap.)})))
