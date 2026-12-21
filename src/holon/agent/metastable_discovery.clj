(ns holon.agent.metastable-discovery
  "Deterministic generic metastable-basin partitioner: configurable spectral
  clustering on empirical transition graphs, portals and partition validation."
  (:require [holon.agent.graph :as graph]
            [holon.canonical :as canon]))

(set! *unchecked-math* true)

(def schema-version 1)
(def defaults
  {:max-basins 8 :min-basin-size 2 :min-clusters 2 :max-clusters 8
   :min-timescale-separation 1.5 :min-dwell-ratio 0.75 :max-boundary-flux 0.25
   :min-edge-count 1.0 :likelihood-tau 1.0
   :consolidation-interval 64 :min-evidence-observations 20
   :partition-hysteresis {:cadences 2 :min-overlap 0.5}
   :kmeans-max-iter 50 :max-history 8 :max-transfers 32})

(defn invalid! [msg data]
  (throw (ex-info msg (merge {:error :invalid-metastable} data))))

(defn merge-config [opts]
  (let [opts (or opts {})]
    (merge defaults opts
           {:partition-hysteresis
            (merge (:partition-hysteresis defaults)
                   (:partition-hysteresis opts))})))

(defn check-registry-id! [reg]
  (when-not (and (map? reg) (= schema-version (:schema-version reg)))
    (invalid! "invalid metastable registry state" {:registry reg})))

(defn- check-positive-int! [label v]
  (when-not (and (integer? v) (pos? (long v)))
    (invalid! (str label " must be positive integer") {:field label :value v})))

(defn- check-positive-num! [label v]
  (when-not (and (canon/finite-number? v) (pos? (double v)))
    (invalid! (str label " must be positive finite") {:field label :value v})))

(defn- check-unit-num! [label v]
  (when-not (and (canon/finite-number? v) (<= 0.0 (double v) 1.0))
    (invalid! (str label " must be in [0,1]") {:field label :value v})))

(defn check-config [cfg]
  (doseq [[k lim] [[:max-basins check-positive-int!]
                   [:min-basin-size check-positive-int!]
                   [:min-clusters check-positive-int!]
                   [:max-clusters check-positive-int!]
                   [:consolidation-interval check-positive-int!]
                   [:max-history check-positive-int!]
                   [:max-transfers check-positive-int!]
                   [:kmeans-max-iter check-positive-int!]
                   [:min-edge-count check-positive-num!]
                   [:likelihood-tau check-positive-num!]
                   [:min-timescale-separation check-positive-num!]]]
    (lim (name k) (get cfg k)))
  (when (> (long (:min-clusters cfg)) (long (:max-clusters cfg)))
    (invalid! "min-clusters exceeds max-clusters" {:config cfg}))
  (when (contains? cfg :max-basin-ids)
    (check-positive-int! "max-basin-ids" (:max-basin-ids cfg)))
  (check-unit-num! "min-dwell-ratio" (:min-dwell-ratio cfg))
  (check-unit-num! "max-boundary-flux" (:max-boundary-flux cfg))
  cfg)

(defn- mode-timescale [lambda tau]
  (let [a (Math/abs (double lambda))]
    (cond
      (<= a 1.0e-12) 0.0
      (>= a (- 1.0 1.0e-12)) (* 1.0e6 (double tau))
      :else (/ (- (double tau)) (Math/log a)))))

(defn- implied-timescales [values tau]
  (mapv #(mode-timescale % tau) (rest values)))

(defn- gap-ratio [values k tau]
  (let [n (count values)]
    (cond
      (<= (long k) 1) nil
      (< (long k) (long n))
      (let [slow (mode-timescale (nth values (dec k)) tau)
            fast (mode-timescale (nth values k) tau)]
        (cond
          (and (pos? slow) (pos? fast)) (/ slow fast)
          (pos? slow) 1.0e6
          :else 0.0))
      (= (long k) (long n))
      (/ (mode-timescale (nth values (dec n)) tau)
         (max 1.0e-12 (double tau)))
      :else nil)))

(defn- candidate-range [n opts]
  (let [max-k (min (long (:max-clusters opts 8))
                   (if (= n 2) 2 (max 1 (dec n))))
        min-k (long (:min-clusters opts 2))]
    (range min-k (inc max-k))))

(defn- candidate-ks [values n opts]
  (let [tau (double (:likelihood-tau opts 1.0))
        min-sep (double (:min-timescale-separation opts 1.5))]
    (->> (candidate-range n opts)
         (keep (fn [k]
                 (when-let [r (gap-ratio values k tau)]
                   (when (>= (double r) min-sep) [k (double r)]))))
         (sort-by (fn [[k r]] [(- (double r)) (long k)]))
         vec)))

(defn- max-gap [values n opts]
  (let [tau (double (:likelihood-tau opts 1.0))
        ratios (keep #(gap-ratio values % tau) (candidate-range n opts))]
    (reduce max 1.0 (map double ratios))))

(defn- sq-dist [a b]
  (let [ds (map (fn [x y] (- (double x) (double y))) a b)]
    (reduce + 0.0 (map #(* % %) ds))))

(defn- nearest-sq-dist [p centers]
  (reduce min Double/POSITIVE_INFINITY (map #(sq-dist p %) centers)))

(defn- farthest-index [dists]
  (reduce (fn [bi i]
            (if (> (double (nth dists i)) (double (nth dists bi))) i bi))
          0 (range (count dists))))

(defn- init-centers [points k]
  (loop [centers [(nth points 0)]]
    (if (>= (count centers) (long k))
      centers
      (let [dists (mapv #(nearest-sq-dist % centers) points)]
        (recur (conj centers (nth points (farthest-index dists))))))))

(defn- assign-points [points centers]
  (vec (for [p points]
         (let [ds (mapv #(sq-dist p %) centers)]
           (reduce (fn [bi i]
                     (if (< (double (nth ds i)) (double (nth ds bi))) i bi))
                   0 (range (count centers)))))))

(defn- mean-point [points idxs]
  (let [d (count (first points))
        n (double (count idxs))]
    (vec (for [j (range d)]
           (/ (reduce + 0.0 (map #(double (nth (nth points %) j)) idxs)) n)))))

(defn- update-centers [points assign centers k]
  (let [groups (reduce (fn [m [i a]] (update m a (fnil conj []) i))
                       {} (map-indexed vector assign))]
    (vec (for [c (range (long k))]
           (if-let [idxs (get groups c)]
             (mean-point points idxs)
             (nth centers c))))))

(defn- kmeans [points k max-iter]
  (loop [centers (init-centers points k) assign nil iter 0]
    (let [a (assign-points points centers)]
      (if (or (= a assign) (>= (long iter) (long max-iter)))
        a
        (recur (update-centers points a centers k) a (inc (long iter)))))))

(defn- unit-row [raw]
  (let [norm (Math/sqrt (reduce + 0.0 (map #(* % %) raw)))]
    (if (> norm 1.0e-12)
      (mapv #(/ % norm) raw)
      raw)))

(defn- embedding-points
  "Ng-Jordan-Weiss embedding: undo the stationary sqrt(pi) weighting of the
  normalized symmetric eigenvectors, then row-normalize state points so
  k-means clusters follow connectivity rather than visit frequency."
  [vectors comp pi k]
  (vec (for [i (range (count comp))
             :let [s (nth comp i)
                   scale (Math/sqrt (max 1.0e-12
                                         (double (get pi s 1.0e-12))))
                   raw (vec (for [j (range k)]
                              (/ (double (nth (nth vectors j) i))
                                 scale)))]]
         (unit-row raw))))

(defn- spectral-clusters [points comp k max-iter]
  (let [assign (kmeans points k max-iter)
        groups (reduce (fn [m [i a]]
                         (update m a (fnil conj []) (nth comp i)))
                       {} (map-indexed vector assign))]
    (mapv (fn [a] (vec (sort-by canon/canonical-key (get groups a []))))
          (range (long k)))))

(defn- discover-component [rows pi comp opts]
  (let [n (count comp)
        min-size (long (:min-basin-size opts 2))
        max-iter (long (:kmeans-max-iter opts 50))]
    (if (< n 2)
      {:clusters [comp] :gap 1.0}
      (let [matrix (graph/symmetric-lazy-matrix rows pi comp)
            {:keys [values vectors]} (graph/symmetric-eigen matrix)
            ks (candidate-ks values n opts)
            found (some (fn [[k ratio]]
                          (let [points (embedding-points vectors comp pi k)
                                cl (spectral-clusters points comp k max-iter)]
                            (when (and (= (long k) (count cl))
                                       (every? #(>= (count %) min-size) cl))
                              {:clusters cl :gap ratio})))
                        ks)]
        (or found {:clusters [comp] :gap (max-gap values n opts)})))))

(defn- basin-id [members]
  [:basin (first (canon/sort-canonical members))])

(defn- row-internal-prob [row members]
  (reduce + 0.0 (map #(double (get row % 0.0)) members)))

(defn- basin-confidence [rows pi members]
  (let [total (reduce + 0.0 (map #(double (get pi % 0.0)) members))]
    (if (pos? total)
      (/ (reduce + 0.0
                 (for [s members
                       :let [ps (double (get pi s 0.0))]]
                   (* ps (row-internal-prob (get rows s) members))))
         total)
      1.0)))

(defn- dwell-flux [rows pi micro->basin]
  (let [states (keys micro->basin)
        total (reduce + 0.0 (map #(double (get pi % 0.0)) states))
        internal (reduce + 0.0
                         (for [s states
                               :let [ps (double (get pi s 0.0))
                                     row (get rows s)
                                     b (get micro->basin s)]]
                           (* ps (reduce + 0.0
                                         (for [[t p] row
                                               :when (= (get micro->basin t) b)]
                                           (double p))))))]
    (if (pos? total)
      [(/ internal total) (max 0.0 (- 1.0 (/ internal total)))]
      [0.0 0.0])))

(defn- basin-adjacency [counts micro->basin basin-ids]
  (reduce-kv
   (fn [m from row]
     (let [bf (get micro->basin from)]
       (reduce-kv
        (fn [m2 to w]
          (let [bt (get micro->basin to)]
            (if (and (not= bf bt) (pos? (double w)))
              (-> m2 (update bf (fnil conj #{}) bt)
                  (update bt (fnil conj #{}) bf))
              m2)))
        m row)))
   (into {} (for [b basin-ids] [b #{}]))
   counts))

(defn- build-basins [ctx clusters]
  (vec (for [members clusters
             :let [id (basin-id members)]]
         {:id id :members members :size (count members)
          :confidence (basin-confidence (:rows ctx) (:pi ctx) members)})))

(defn- spectral-gap-metric [values components]
  (let [n (count values)
        c (max 1 (long components))]
    (cond
      (< (long n) 2) 0.0
      (>= (long c) (long n)) 1.0
      :else (- 1.0 (Math/abs (double (nth values (long c))))))))

(defn- build-metrics [ctx micro->basin n-basins timescale-sep]
  (let [values (:values ctx)
        dwell-flux-v (dwell-flux (:rows ctx) (:pi ctx) micro->basin)
        adj (basin-adjacency (:counts ctx) micro->basin
                             (set (vals micro->basin)))]
    {:spectral-gap (spectral-gap-metric values (:components ctx 1))
     :eigenvalues (vec values)
     :implied-timescales (vec (:timescales ctx))
     :internal-dwell-ratio (double (first dwell-flux-v))
     :boundary-flux (double (second dwell-flux-v))
     :timescale-separation (double timescale-sep)
     :micro-diameter (graph/shortest-path-diameter (:micro-adj ctx))
     :basin-diameter (graph/shortest-path-diameter adj)
     :n-micro (count (:states ctx))
     :n-basins (long n-basins)}))

(defn- partition-map [ctx clusters status timescale-sep]
  (let [states (:states ctx)
        basins (build-basins ctx clusters)
        micro->basin (into {} (for [b basins, m (:members b)] [m (:id b)]))
        basin->micros (into {} (map (juxt :id :members) basins))
        basins-map (into {} (map (juxt :id identity) basins))
        adj (basin-adjacency (:counts ctx) micro->basin (keys basin->micros))]
    {:schema-version schema-version
     :type :partition
     :micro->basin micro->basin
     :basin->micros basin->micros
     :basins basins-map
     :adjacency adj
     :portals {}
     :metrics (build-metrics ctx micro->basin (count basins) timescale-sep)
     :status status
     :canonical-order (vec states)}))

(defn- zero-metrics [n-micro]
  {:spectral-gap 0.0 :eigenvalues [] :implied-timescales []
   :internal-dwell-ratio 0.0 :boundary-flux 0.0
   :timescale-separation 1.0 :micro-diameter 0 :basin-diameter 0
   :n-micro (long n-micro) :n-basins 0})

(defn- empty-partition [states status]
  {:schema-version schema-version :type :partition
   :micro->basin {} :basin->micros {} :basins {} :adjacency {}
   :portals {} :metrics (zero-metrics (count states))
   :status status :canonical-order (vec states)})

(defn- discovery-ctx [tg cfg]
  (let [states (:states tg) counts (:counts tg)
        rows (:rows tg) pi (:stationary tg)
        values (if (empty? counts)
                 []
                 (:values (graph/symmetric-eigen
                           (graph/symmetric-lazy-matrix rows pi states))))
        timescales (implied-timescales values (double (:likelihood-tau cfg)))
        components (graph/weak-components rows states)
        results (mapv #(discover-component rows pi % cfg) components)
        base-gap (reduce max 1.0 (map :gap results))
        gap (if (> (count components) 1) (max 1.0e6 base-gap) base-gap)]
    {:states states :counts counts :rows rows :pi pi :values values
     :components (count components)
     :timescales timescales :micro-adj (:adjacency tg)
     :clusters (vec (mapcat :clusters results))
     :gap gap}))

(defn- choose-partition [cfg ctx clusters gap]
  (let [cand (partition-map ctx clusters :partition gap)
        m (:metrics cand)]
    (if (and (>= (count clusters) 2)
             (>= (double (:internal-dwell-ratio m))
                 (double (:min-dwell-ratio cfg)))
             (<= (double (:boundary-flux m))
                 (double (:max-boundary-flux cfg))))
      cand
      (partition-map ctx [(:states ctx)] :flat gap))))

(defn discover-partition
  "Discover a deterministic metastable partition from transition-model
  evidence and options. See docs/HIERARCHICAL-PLANNING.md §3.3."
  [evidence opts]
  (let [cfg (merge-config opts)
        _ (check-config cfg)
        tg (graph/transition-graph evidence cfg)
        states (:states tg)
        counts (:counts tg)]
    (if (empty? states)
      (empty-partition states :no-partition)
      (let [ctx (discovery-ctx tg cfg)
            clusters (:clusters ctx)]
        (cond
          (empty? counts)
          (partition-map ctx [states] :flat 1.0)
          (> (count clusters) (long (:max-basins cfg 8)))
          (empty-partition states :no-partition)
          :else
          (choose-partition cfg ctx clusters (:gap ctx)))))))

(defn- partition-header-types? [p]
  (and (map? p) (= schema-version (:schema-version p))
       (= :partition (:type p))
       (contains? #{:partition :no-partition :flat} (:status p))
       (sequential? (:canonical-order p))))

(defn- partition-header-maps? [p]
  (and (map? (:micro->basin p)) (map? (:basin->micros p))
       (map? (:basins p)) (map? (:adjacency p))
       (map? (:portals p)) (map? (:metrics p))))

(defn- check-partition-header! [p]
  (when-not (and (partition-header-types? p) (partition-header-maps? p))
    (invalid! "invalid partition" {:partition p})))

(defn- check-partition-members! [p]
  (let [m2b (:micro->basin p) b2m (:basin->micros p)]
    (doseq [[m b] m2b]
      (when-not (contains? (set (get b2m b [])) m)
        (invalid! "micro->basin disagrees with basin->micros"
                  {:micro m :basin b})))
    (doseq [[b ms] b2m
            :let [bmap (get-in p [:basins b])]]
      (when-not (and (= b (:id bmap))
                     (= (vec ms) (vec (sort-by canon/canonical-key ms))))
        (invalid! "basin summary disagrees with members" {:basin b}))
      (doseq [m ms]
        (when-not (= b (get m2b m))
          (invalid! "basin member missing from micro->basin"
                    {:micro m :basin b}))))))

(defn validate-partition
  "Validate partition schema, member consistency and canonical ordering."
  [p]
  (check-partition-header! p)
  (check-partition-members! p)
  (when-not (= (vec (:canonical-order p))
               (vec (canon/sort-canonical (:canonical-order p))))
    (invalid! "partition canonical-order must be sorted distinct"
              {:canonical-order (:canonical-order p)}))
  p)

(defn update-portals
  "Record an observed boundary crossing `last-micro -> micro` as an exit from
  `last-micro` into the target basin; returns the updated partition."
  ([partition last-micro micro] (update-portals partition last-micro micro 1.0))
  ([partition last-micro micro weight]
   (validate-partition partition)
   (let [m2b (:micro->basin partition)
         src (get m2b last-micro)
         tgt (get m2b micro)
         w (double weight)]
     (when-not (and (canon/finite-number? w) (pos? w))
       (invalid! "portal weight must be positive finite" {:weight weight}))
     (if (and src tgt (not= src tgt))
       (update-in partition [:portals [src tgt] last-micro]
                  (fnil + 0.0) w)
       partition))))

(defn portal-probs
  "Normalized portal exit-microstate distribution for source->target basins;
  accepts either a partition map or a portals map."
  [portals-or-partition source target]
  (let [portals (if (and (map? portals-or-partition)
                         (contains? portals-or-partition :portals))
                  (:portals portals-or-partition)
                  portals-or-partition)
        row (get portals [source target] {})
        total (reduce + 0.0 (map double (vals row)))]
    (if (pos? total)
      (into {} (for [[k v] row] [k (/ (double v) total)]))
      {})))

