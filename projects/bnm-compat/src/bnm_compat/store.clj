(ns bnm-compat.store
  "Compat storage over bnm.store/ModelStore (parts + node rows, used by
  newsroom's world_parts/world_nodes tables): save-what-changed semantics,
  compat format assembly, transparent legacy snapshot conversion on load,
  explicit import!, and one-node drivers queries."
  (:require [bnm-compat.adapter :as adapter]
            [bnm-compat.outlook :as outlook]
            [bnm-compat.snapshot :as snapshot]
            [bnm.store :as bstore]
            [clojure.edn :as edn]
            [holon.lattice.model :as lat]
            [holon.lattice.store :as lst]
            [holon.lattice.track :as htrack]
            [holon.store :as hstore]))

;; Jolt's EDN reader cannot read a keyword token whose name starts with a
;; digit after the slash (:bnm-compat/1 round-trips to unreadable text), so
;; the compat header format keyword is :bnm-compat/v1.
(def compat-format :bnm-compat/v1)
(def compat-lattice-version 1)

(defn volumes-part [w]
  (when-let [v (:volumes w)]
    {:epoch (:epoch v)
     :units (into {} (:units v))}))

(defn header
  "The compat :header part: everything learned outside node rows."
  [w]
  (let [lattice (:lattice w)]
    {:format compat-format
     :lattice-version compat-lattice-version
     :config (:config w)
     :lattice-config (dissoc (:config lattice) :kind-fn)
     :tracked (get-in w [:structure :tracked])
     :bin (:bin w)
     :exposure (:exposure w)
     :stats (:stats w)
     :calibration (:calibration w)
     :spread (:spread w)
     :pool (lat/pool->data (:pool lattice))
     :unit (:unit lattice)}))

(defn rows [w]
  (lst/rows (:lattice w)))

(defn node-id-list [w]
  (mapv :id (:nodes (:lattice w))))

(defn linked-rows
  "Sort node rows by their stored :order and parse their links."
  [node-rows]
  (sort-by (comp :order second)
           (map (juxt identity (comp edn/read-string :links)) node-rows)))

(defn- volumes-from-part [part]
  (when part
    {:epoch (:epoch part)
     :units (java.util.HashMap. ^java.util.Map (or (:units part) {}))}))

(defn- holon-stats [stats]
  {:bins (long (or (:bins stats) 0))
   :se 0.0
   :points (double (or (:points stats) 0.0))})

(defn assemble-compat
  "A compat wrapper from a compat header and node rows plus parts."
  [{:keys [header volumes pending track]} node-rows]
  (when-not (= compat-format (:format header))
    (throw (ex-info "unknown compat model format" {:format (:format header)})))
  (when (and (contains? header :lattice-version)
             (not= compat-lattice-version (:lattice-version header)))
    (throw (ex-info "unsupported compat lattice version"
                    {:version (:lattice-version header)})))
  (let [cfg (adapter/merge-config (:config header))
        linked (linked-rows node-rows)
        structure (snapshot/wrapper-structure (:tracked header) linked)
        ann-structure (adapter/annotate-structure structure)
        pool (lat/data->pool (:pool header))
        hconfig (assoc (dissoc (or (:lattice-config header)
                                   (adapter/holon-config cfg))
                               :kind-fn)
                       :kind-fn adapter/kind-of)
        lattice0 (lat/create ann-structure hconfig pool)
        nodes (:nodes lattice0)]
    (when-not (= (count linked) (count nodes))
      (throw (ex-info "stored node count does not fit the structure"
                      {:rows (count linked) :nodes (count nodes)})))
    (doseq [[[row links] node] (map vector linked nodes)]
      (when-not (= (:id row) (:id node))
        (throw (ex-info "stored node order does not fit the structure"
                        {:row (:id row) :node (:id node)})))
      (when (and (contains? links :sources)
                 (not= (:sources links) (:sources node)))
        (throw (ex-info "stored node sources do not fit the structure"
                        {:id (:id row)})))
      (lst/decode-into! node (:data row)))
    (let [bin (:bin header)
          stats (:stats header)
          unit (double (or (:unit header)
                           (let [exposure (or (:exposure header) {})
                                 scale (double (get-in cfg [:scale] 1000.0))
                                 e (reduce + 0.0 (vals exposure))]
                             (if (pos? e) (/ scale e) 1.0))))
          lattice (lat/refresh! (assoc lattice0
                                       :bin bin
                                       :stats (holon-stats stats)
                                       :unit unit))
          track-state (htrack/<-part track)
          ids (mapv :id (:nodes lattice))]
      {:config cfg
       :structure structure
       :index (adapter/structure-index structure)
       :bin bin
       :pending (or pending {})
       :exposure (or (:exposure header) {})
       :volumes (volumes-from-part volumes)
       :stats (or stats {:bins 0 :sq-log-err 0.0 :sq-log-err-base 0.0 :points 0.0})
       :calibration (:calibration header)
       :spread (:spread header)
       :track track-state
       :pool pool
       :lattice lattice
       :saved {:bin bin :ids ids :track track-state}
       :compat/routes (java.util.HashMap.)})))

(defn load
  "The model kept in `store` (a bnm.store/ModelStore), or nil when empty.
  A legacy bnm format-3 snapshot is translated transparently and marked so
  its first save! rewrites the compat format."
  [store]
  (when-let [h (bstore/read-part store :header)]
    (let [parts {:header h
                 :volumes (bstore/read-part store :volumes)
                 :pending (bstore/read-part store :pending)
                 :track (bstore/read-part store :track)}
          node-rows (bstore/read-nodes store nil)]
      (cond
        (= compat-format (:format h)) (assemble-compat parts node-rows)
        (= snapshot/bnm-format-version (:format h)) (snapshot/legacy-model parts node-rows)
        :else (throw (ex-info "unknown model format" {:format (:format h)}))))))

(defn save!
  "Writes `w` through bnm.store/ModelStore with bnm's save-what-changed
  semantics. When the model has learned since it was last saved/loaded (bin
  or node ids changed, or it came from a legacy snapshot), writes every part
  and row and deletes dropped node ids; otherwise writes only :pending, plus
  :track when a forecast was registered since. Returns the wrapper marked
  saved."
  [store w]
  (let [ids (node-id-list w)
        saved (:saved w)
        fresh? (and saved
                    (not (:legacy? saved))
                    (= (:bin saved) (:bin w))
                    (= (:ids saved) ids))]
    (if fresh?
      (bstore/write! store
                     (cond-> {:pending (:pending w {})}
                       (not (identical? (:track saved) (:track w)))
                       (assoc :track (htrack/->part (:track w))))
                     [] [])
      (bstore/write! store
                     {:header (header w)
                      :volumes (volumes-part w)
                      :pending (:pending w {})
                      :track (htrack/->part (:track w))}
                     (rows w)
                     (vec (remove (set ids) (bstore/node-ids store)))))
    (assoc w :saved {:bin (:bin w) :ids ids :track (:track w)})))

(defn import!
  "Convert the model in `from` (a legacy bnm snapshot store or compat store)
  into `to` (a compat store), writing every part and row. Returns the compat
  model. The source store is only read."
  [from to]
  (let [w (load from)]
    (when-not w
      (throw (ex-info "source store holds no model" {})))
    (save! to (dissoc w :saved))))

;; --- drivers: one node read from the store without loading the whole model ------------------

(defn- decode-ybar [legacy? row]
  (let [arr (:ybar (if legacy?
                     (snapshot/decode-bnm-node (:data row))
                     (hstore/decode-arrays (:data row))))]
    arr))

(defn node-drivers*
  "Connections rows for node `id` in channel `channel` (keyword), read from
  `store` without loading the whole model. Returns nil when the node is not
  stored. The store is only asked for the header, target row and its source
  rows."
  [store id channel]
  (let [header (bstore/read-part store :header)]
    (when header
      (when-not (or (= compat-format (:format header))
                    (= snapshot/bnm-format-version (:format header)))
        (throw (ex-info "unknown model format" {:format (:format header)})))
      (let [row (first (bstore/read-nodes store [id]))]
        (when row
          (let [links (edn/read-string (:links row))
                sources (:sources links)
                source-rows (bstore/read-nodes store sources)
                legacy? (= snapshot/bnm-format-version (:format header))
                cfg (adapter/merge-config (:config header))
                hconfig (if legacy?
                          (adapter/holon-config cfg)
                          (assoc (dissoc (or (:lattice-config header)
                                             (adapter/holon-config cfg))
                                         :kind-fn)
                                 :kind-fn adapter/kind-of))
                pool (lat/data->pool (:pool header))
                links-map links
                target-id id
                kind (if legacy? (adapter/kind-of target-id)
                         (or (:kind links-map) (adapter/kind-of target-id)))
                make-node (fn [nid level k parents neighbors children]
                            {:id nid :level level :kind k
                             :parents (vec parents) :neighbors (vec neighbors)
                             :children (vec children)})
                placeholders (vec (for [sid sources :when (not= sid target-id)]
                                    (make-node sid 0 (adapter/kind-of sid) [] [] [])))
                target (make-node target-id (:level row) kind
                                  (:parents links-map) (:neighbors links-map)
                                  (:children links-map))
                mini (lat/create {:nodes (conj placeholders target)} hconfig pool)
                nodes (:nodes mini)
                index (:index mini)
                target-node (nth nodes (get index target-id))]
            (when-not (= (vec sources) (vec (:sources target-node)))
              (throw (ex-info "stored node sources do not fit its links"
                              {:id id :stored (vec sources) :built (vec (:sources target-node))})))
            (if legacy?
              (snapshot/copy-legacy-arrays! target-node
                                            (snapshot/decode-bnm-node (:data row)))
              (lst/decode-into! target-node (:data row)))
            (let [by-id (into {} (map (juxt :id identity) source-rows))
                  C (count adapter/channels)]
              (doseq [sid sources :when (not= sid target-id)]
                (let [srow (get by-id sid)]
                  (when-not srow
                    (throw (ex-info "stored source node is missing"
                                    {:id id :source sid})))
                  (let [^doubles yb (decode-ybar legacy? srow)
                        ^doubles dst (:ybar (nth nodes (get index sid)))]
                    (when-not (and yb dst (= (alength yb) (alength dst) C))
                      (throw (ex-info "stored source ybar shape mismatch"
                                      {:id id :source sid})))
                    (System/arraycopy yb 0 dst 0 C)))))
            (lat/refresh! mini)
            (outlook/connections* mini target-id (adapter/channel-index channel))))))))

(defn drivers
  [store id channel & {:keys [n] :or {n 10}}]
  (vec (take n (node-drivers* store id channel))))
