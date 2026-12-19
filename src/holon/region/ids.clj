(ns holon.region.ids
  "Monotonic never-reused column/region IDs, tombstones, and versioned
  scope<->column/region mappings independent of region IDs."
  (:require [clojure.string :as str]))

(defn col-id [n] (keyword (str "col:" (long n))))
(defn region-id [n] (keyword (str "region:" (long n))))
(defn parse-id [id]
  (let [s (if (keyword? id) (name id) (str id))]
    (cond
      (str/starts-with? s "col:") {:kind :column :n (parse-long (subs s 4))}
      (str/starts-with? s "region:") {:kind :region :n (parse-long (subs s 7))}
      :else nil)))

(defn canonical-compare [a b] (compare (pr-str a) (pr-str b)))
(defn sorted-ids [ids] (vec (sort canonical-compare ids)))
(defn sort-id-vectors [vs] (sort-by (fn [v] (mapv pr-str (sort canonical-compare v))) vs))

(defn make-registry
  ([] (make-registry {}))
  ([{:keys [next-col next-region]}]
   {:next-col (long (or next-col 0))
    :next-region (long (or next-region 0))
    :tombstones {:columns #{} :regions #{}}}))

(defn allocate-col [{:keys [next-col] :as reg}]
  (when (contains? (:columns (:tombstones reg)) (col-id next-col))
    (throw (ex-info "column id already tombstoned" {:error :id-reuse :id (col-id next-col)})))
  [(col-id next-col) (assoc reg :next-col (inc (long next-col)))])

(defn allocate-region [{:keys [next-region] :as reg}]
  (when (contains? (:regions (:tombstones reg)) (region-id next-region))
    (throw (ex-info "region id already tombstoned" {:error :id-reuse :id (region-id next-region)})))
  [(region-id next-region) (assoc reg :next-region (inc (long next-region)))])

(defn retire-col [reg id] (assoc-in reg [:tombstones :columns] (conj (get-in reg [:tombstones :columns] #{}) id)))
(defn retire-region [reg id] (assoc-in reg [:tombstones :regions] (conj (get-in reg [:tombstones :regions] #{}) id)))
(defn tombstoned? [reg kind id] (contains? (get-in reg [:tombstones kind]) id))

;; region state helpers (state stores registry under :ids)
(defn alloc-col [state]
  (let [[id reg] (allocate-col (:ids state))]
    [id (assoc state :ids reg)]))
(defn alloc-region [state]
  (let [[id reg] (allocate-region (:ids state))]
    [id (assoc state :ids reg)]))

;; --- scope mapping table ----------------------------------------------------

(defn make-scope-table [] {:entries {} :epoch 0})

(defn scope-entry [id columns regions epoch provenance]
  {:scope-id id
   :columns (set columns)
   :regions (set regions)
   :mapping-epoch (long epoch)
   :schema-version 1
   :provenance (or provenance [])})

(defn add-scope-mapping [state scope-id {:keys [columns regions provenance]}]
  (let [ep (long (:region-map-epoch state 0))
        table (or (:scope-mappings state) (make-scope-table))
        entry (scope-entry scope-id columns regions ep provenance)]
    (assoc state :scope-mappings (assoc-in table [:entries scope-id] entry))))

(defn lookup-scope
  "Look up a scope mapping. A stale epoch or unknown scope errors deterministically."
  ([state scope-id] (lookup-scope state scope-id nil))
  ([state scope-id expected-epoch]
   (let [entry (get-in state [:scope-mappings :entries scope-id])]
     (when-not entry
       (throw (ex-info "unknown scope mapping" {:error :unknown-scope :scope-id scope-id})))
     (when (and (some? expected-epoch)
                (not= (long expected-epoch) (long (:mapping-epoch entry))))
       (throw (ex-info "stale scope epoch"
                       {:error :stale-scope-epoch :scope-id scope-id
                        :expected (long expected-epoch)
                        :actual (long (:mapping-epoch entry))})))
     entry)))

(defn update-scope-mapping [state scope-id columns regions provenance]
  (let [ep (long (:region-map-epoch state 0))
        old (get-in state [:scope-mappings :entries scope-id])]
    (when (and old (= (long ep) (long (:mapping-epoch old)))
               (or (not= (set columns) (:columns old))
                   (not= (set regions) (:regions old))))
      (throw (ex-info "scope mapping change requires a new region-map epoch"
                      {:error :scope-mapping-epoch})))
    (add-scope-mapping state scope-id {:columns columns :regions regions
                                      :provenance provenance})))

(defn scope-id? [id]
  (let [s (cond
            (keyword? id) (if-let [ns (namespace id)]
                            (str ns "/" (name id))
                            (name id))
            :else (str id))]
    (or (str/starts-with? s "scope/") (str/starts-with? s "scope:"))))
