(ns holon.lattice.store
  "Saving and restoring a holon lattice model through a
  holon.store/ModelStore.

  A model is stored as a :header part (config without runtime :kind-fn,
  bin, stats, unit, data->pool pool), one row per node (:id :level :links :data)
  where :links is EDN node structure kinds/parents/neighbors/children/
  sources/order and :data is store/encode-arrays-mixed of the node's
  learned arrays, including dispersion, exceedance/coverage calibration
  and CUSUM/regime fields. Arrays are stored as little-endian doubles (long
  arrays round-trip through the typed decoder), so a model restored from a
  store is bit-for-bit the model that was saved; derived indices and source
  blocks are rebuilt from the structure and stored derived arrays (including
  mu/alpha, which may be lazily stale on inactive sparse nodes) are preserved
  bit-exact rather than recomputed.

  Calibration/spread/track evaluation state is caller-owned and can be
  passed as extra parts."
  (:require [clojure.edn :as edn]
            [holon.lattice.model :as lat]
            [holon.store :as store]))

(def format-version 3)

(def ^:private compatible-formats #{2 format-version})

(def saved-double-keys
  "Learned/state double arrays stored per node: sufficient statistics,
  running means, dispersion, exceedance/coverage calibration and CUSUM
  state, plus derived parameters restored bit-exact on load."
  [:prior :mu-share :h :obs :ybar :mu :smu :tmu :alpha :sa :ta :r
   :lam-own :lam :calib-pred :lam-ch :chsum :kappa :sk :tk :loss-own
   :loss-ch :disp :cal-n :cal-pos :cal-scale :frac :res-hist :res-scale
   :res-total :cusum-pos :cusum-neg :regime-strength :action-sum :action-exp
   :child-coobs])

(def saved-long-keys [:regime-flag :regime-last])

(def ^:private long-set (set saved-long-keys))

(defn- node-arrays [node]
  (reduce (fn [m k]
            (if-let [a (get node k)]
              (assoc m k a)
              m))
          {}
          (concat saved-double-keys saved-long-keys)))

(defn encode-node
  "A node's learned arrays as bytes (store/encode-arrays-mixed format)."
  ^bytes [node]
  (store/encode-arrays-mixed (node-arrays node)))

(defn- same-array-shape? [k a b]
  (cond
    (contains? long-set k) (and (instance? (Class/forName "[J") a)
                                (instance? (Class/forName "[J") b)
                                (= (alength ^longs a) (alength ^longs b)))
    :else (and (instance? (Class/forName "[D") a)
               (instance? (Class/forName "[D") b)
               (= (alength ^doubles a) (alength ^doubles b)))))

(defn decode-into!
  "Fill `node`'s arrays from `data` when the stored key set and shapes
  agree; throws ex-info otherwise. Optional :allow-missing keys permit
  backward-compatible decode of older format blobs. Returns `node`."
  ([node data] (decode-into! node data nil))
  ([node ^bytes data opts]
   (let [arrays (store/decode-arrays-typed data long-set)
         expected (set (keys (node-arrays node)))
         got (set (keys arrays))
         missing (remove got expected)
         extra (remove expected got)
         allow (set (:allow-missing opts #{}))]
     (when-not (and (empty? extra) (every? allow missing))
       (throw (ex-info "stored node arrays do not fit the model"
                       {:id (:id node)
                        :missing (vec missing)
                        :extra (vec extra)})))
     (doseq [[k a] arrays]
      (let [target (get node k)]
        (when-not (same-array-shape? k a target)
          (let [alen (if (contains? long-set k)
                       (alength ^longs a)
                       (alength ^doubles a))
                tlen (if (contains? long-set k)
                       (alength ^longs target)
                       (alength ^doubles target))]
            (throw (ex-info "stored node array shape mismatch"
                            {:id (:id node) :key k :expected tlen :actual alen}))))
         (if (contains? long-set k)
           (System/arraycopy ^longs a 0 ^longs target 0 (alength ^longs a))
           (System/arraycopy ^doubles a 0 ^doubles target 0 (alength ^doubles a)))))
     node)))

(defn node->row
  "One node row: structure links (including resolved :kind, :sources and
  order) as EDN and learned arrays as bytes."
  [node order]
  {:id (:id node)
   :level (:level node)
   :links (pr-str {:kind (:kind node)
                   :parents (:parents node)
                   :neighbors (:neighbors node)
                   :children (:children node)
                   :perceptual? (boolean (:perceptual? node))
                   :sources (:sources node)
                   :order order})
   :data (encode-node node)})

(defn row-links [row] (edn/read-string (:links row)))

(defn header [mdl]
  {:format format-version
   :config (dissoc (:config mdl) :kind-fn)
   :bin (:bin mdl)
   :stats (:stats mdl)
   :unit (:unit mdl)
   :pool (lat/pool->data (:pool mdl))})

(defn rows
  "Every node of `mdl` as a row in model order."
  [mdl]
  (vec (map-indexed (fn [i node] (node->row node i)) (:nodes mdl))))

(defn assemble
  "A working model from its header part and node rows."
  [header node-rows]
  (let [fmt (:format header)]
    (when-not (contains? compatible-formats fmt)
      (throw (ex-info (if (= 1 fmt)
                        "unsupported lattice model format 1 (legacy pre-per-channel ta shape); expected format 3"
                        (str "unsupported lattice model format " (pr-str fmt)
                             "; expected format " format-version))
                      {:format fmt :expected format-version}))))
  (let [linked (sort-by (comp :order second)
                        (map (juxt identity row-links) node-rows))
        structure {:nodes (vec (for [[row links] linked]
                                 (merge {:id (:id row) :level (:level row)}
                                        (select-keys links [:kind :parents :neighbors :children :perceptual?]))))}
        mdl (lat/create structure (dissoc (:config header) :kind-fn)
                        (lat/data->pool (:pool header)))
        legacy2? (= 2 (:format header))]
    (doseq [[[row links] node] (map vector linked (:nodes mdl))]
      (when (and (contains? links :sources)
                 (not= (:sources links) (:sources node)))
        (throw (ex-info "stored node sources do not fit the structure"
                        {:id (:id row)})))
      (decode-into! node (:data row)
                    (when legacy2? {:allow-missing #{:child-coobs}})))
    (merge mdl (select-keys header [:bin :stats :unit]))))

(defn save-model!
  "Write `mdl` to `store` (header, every node row, deleting dropped node
  ids); optional `extra-parts` are written in the same transaction.
  Returns `mdl`."
  ([store mdl] (save-model! store mdl nil))
  ([store mdl extra-parts]
   (let [ids (mapv :id (:nodes mdl))
         existing (set (store/node-ids store))
         deleted (vec (remove (set ids) existing))]
     (store/write! store (merge {:header (header mdl)} extra-parts)
                   (rows mdl) deleted)
     mdl)))

(defn load-model
  "The model stored in `store`, or nil when it has no header."
  [store]
  (when-let [h (store/read-part store :header)]
    (assemble h (store/read-nodes store nil))))
