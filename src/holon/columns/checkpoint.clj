(ns holon.columns.checkpoint
  "Saving and restoring a temporal memory through a ModelStore row.

  A TM value is mostly primitive arrays (segments, synapses, activity) plus
  small EDN scalars. This namespace packs long arrays as doubles (cell/segment
  ids are well below 2^53), keeps double arrays as doubles, and stores the
  whole thing as one row: :links carries the EDN metadata, :data the packed
  arrays from holon.store/encode-arrays. Restoring produces fresh arrays, bit
  for bit, so a restored model continues exactly where the saved one stopped."
  (:require [holon.store :as store]))

(set! *unchecked-math* true)

(def tm-long-keys
  [:active-cells :winner-cells :predicted-cells :predicted-active-cells
   :active-basal-segments :active-apical-segments
   :matching-basal-segments :matching-apical-segments
   :basal-potential-overlaps :apical-potential-overlaps
   :prev-predicted-cells :prev-apical-input :prev-apical-growth-candidates
   :zombie-permutation])

(def conn-long-keys
  [:seg-cell :seg-head :seg-syn-count :syn-pre :syn-next :syn-seg
   :syn-pre-next :pre-head :cell-seg-count :mask :stamp])

(def conn-double-keys [:syn-perm])

(def conn-scalar-keys
  [:num-cells :input-size :seg-cap :seg-count :syn-cap :syn-count])

(defn- longs->doubles ^doubles [^longs a]
  (let [n (alength a)
        d (double-array n)]
    (dotimes [i n] (aset d i (double (aget a i))))
    d))

(defn- doubles->longs ^longs [^doubles d]
  (let [n (alength d)
        a (long-array n)]
    (dotimes [i n] (aset a i (long (aget d i))))
    a))

(defn- conn-array-key [side k] (keyword (str (name side) "-" (name k))))

(defn encode-tm
  "A TM as {:meta <EDN map> :data <bytes>}."
  [tm]
  (let [tm-arrays (into {}
                        (keep (fn [k]
                                (when-let [a (get tm k)]
                                  [(keyword (str "tm-" (name k))) (longs->doubles a)]))
                              tm-long-keys))
        conn-arrays (into {}
                          (for [side [:basal :apical]
                                k (concat conn-long-keys conn-double-keys)
                                :let [conn (get tm side)
                                      a (get conn k)]
                                :when a]
                            [(conn-array-key side k)
                             (if (contains? (set conn-double-keys) k)
                               (let [^doubles d a]
                                 (let [c (double-array (alength d))]
                                   (System/arraycopy d 0 c 0 (alength d)) c))
                               (longs->doubles a))]))
        arrays (merge tm-arrays conn-arrays)
        meta {:params (:params tm)
              :iteration (:iteration tm)
              :dead (vec (:dead tm))
              :rng (vec (:rng tm))
              :has-zombie? (some? (:zombie-permutation tm))
              :has-prev? (some? (:prev-predicted-cells tm))
              :conn-meta (into {}
                               (for [side [:basal :apical]]
                                 [side (select-keys (get tm side) conn-scalar-keys)]))}]
    {:meta meta :data (store/encode-arrays arrays)}))

(defn decode-tm
  "Rebuild a TM from `meta` and packed `data` produced by `encode-tm`."
  [meta ^bytes data]
  (let [arrays (store/decode-arrays data)
        tm (into {}
                 (keep (fn [k]
                         (when-let [d (get arrays (keyword (str "tm-" (name k))))]
                           [k (doubles->longs d)]))
                       tm-long-keys))
        conns (into {}
                    (for [side [:basal :apical]]
                      [side
                       (let [base (merge {:num-cells 0 :input-size 0 :seg-cap 0 :seg-count 0
                                          :syn-cap 0 :syn-count 0}
                                         (get-in meta [:conn-meta side]))
                             with-longs (into base
                                              (keep (fn [k]
                                                      (when-let [d (get arrays (conn-array-key side k))]
                                                        [k (doubles->longs d)]))
                                                    conn-long-keys))
                             with-doubles (into with-longs
                                                (keep (fn [k]
                                                        (when-let [d (get arrays (conn-array-key side k))]
                                                          [k (let [^doubles d d
                                                                   out (double-array (alength d))]
                                                               (System/arraycopy d 0 out 0 (alength d))
                                                               out)]))
                                                      conn-double-keys))]
                         with-doubles)]))
        rng (let [st (long-array (count (:rng meta)))]
              (dotimes [i (count (:rng meta))] (aset st i (long (nth (:rng meta) i))))
              st)
        tm (assoc tm
                  :params (:params meta)
                  :rng rng
                  :basal (:basal conns)
                  :apical (:apical conns)
                  :dead (set (:dead meta))
                  :iteration (:iteration meta))]
    tm))

(defn save-tm!
  "Save `tm` as row `id` in `store` (a holon.store/ModelStore)."
  [store id tm]
  (let [{:keys [meta data]} (encode-tm tm)]
    (store/write! store {} [{:id id :level 0 :links (pr-str {:holon/tm meta}) :data data}] [])
    tm))

(defn load-tm
  "The TM saved under `id`, or nil."
  [store id]
  (when-let [row (first (store/read-nodes store [id]))]
    (let [links (store/<-text (:links row))]
      (when-let [meta (:holon/tm links)]
        (decode-tm meta (:data row))))))
