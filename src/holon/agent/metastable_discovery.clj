(ns holon.agent.metastable-discovery
  "Deterministic generic metastable-basin partitioner.

  Candidate partitions are selected by Bayesian/BIC model comparison against a
  degree-corrected block-model null: the configuration-null log-likelihood gain
  M*Q (modularity, excluding diagonal self-transitions so visit-frequency skew
  does not split off high-mass states) minus a BIC complexity penalty
  0.5*K*(K-1)*log(1+M). Deterministic greedy agglomeration over valid
  partitions (min-basin-size/max-basins/min-clusters) replaces spectral
  eigendecomposition/k-means and fixed timescale-gap thresholds; dwell/flux
  remain explicit sojourn-quality controls."
  (:require [augur.math :as amath]
            [holon.agent.graph :as graph]
            [holon.canonical :as canon]))

(set! *unchecked-math* true)

(def schema-version 1)
(def structure-penalty-weight 0.05)
(def defaults
  {:max-basins 8 :min-basin-size 2 :min-clusters 2 :max-clusters 8
   :min-dwell-ratio 0.75 :max-boundary-flux 0.25
   :min-edge-count 1.0 :structure-penalty structure-penalty-weight
   :consolidation-interval 64 :min-evidence-observations 20
   :partition-hysteresis {:cadences 2 :min-overlap 0.5}
   :max-history 8 :max-transfers 32})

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
                   [:min-edge-count check-positive-num!]]]
    (lim (name k) (get cfg k)))
  (when (> (long (:min-clusters cfg)) (long (:max-clusters cfg)))
    (invalid! "min-clusters exceeds max-clusters" {:config cfg}))
  (when (contains? cfg :max-basin-ids)
    (check-positive-int! "max-basin-ids" (:max-basin-ids cfg)))
  (check-unit-num! "min-dwell-ratio" (:min-dwell-ratio cfg))
  (check-unit-num! "max-boundary-flux" (:max-boundary-flux cfg))
  (when-not (and (canon/finite-number? (:structure-penalty cfg))
                 (>= (double (:structure-penalty cfg)) 0.0))
    (invalid! "structure-penalty must be finite non-negative"
              {:structure-penalty (:structure-penalty cfg)}))
  cfg)

(defn- offdiag-counts [counts]
  (into {}
        (keep (fn [[from row]]
                (let [kept (into {}
                                 (filter (fn [[to w]]
                                           (and (not= from to)
                                                (pos? (double w)))))
                                 row)]
                  (when (seq kept) [from kept]))))
        counts))

(defn- edge-totals [offdiag]
  (let [kout (reduce-kv
              (fn [m from row]
                (assoc m from (reduce + 0.0 (map double (vals row)))))
              {} offdiag)
        kin (reduce-kv
             (fn [m from row]
               (reduce-kv (fn [m2 to w]
                            (update m2 to (fnil + 0.0) (double w)))
                          m row))
             {} offdiag)
        m (reduce + 0.0 (vals kout))]
    {:kout kout :kin kin :m m}))

(defn- assignment [clusters]
  (into {} (for [c clusters m c] [m c])))

(defn partition-evidence
  "Directed beta-Bernoulli adjacency-block likelihood with BIC and an explicit
  log-prior penalty, all in nats."
  [counts clusters opts]
  (let [alpha (double (or (:alpha opts) 1.0))
        beta (double (or (:beta opts) 1.0))]
    (when-not (and (canon/finite-number? alpha) (pos? alpha)
                   (canon/finite-number? beta) (pos? beta))
      (invalid! "partition beta prior parameters must be positive finite"
                {:alpha alpha :beta beta}))
    (let [clusters (vec clusters)
          k (count clusters)
          sizes (mapv count clusters)
          n (reduce + 0 sizes)
          block-index (into {} (for [i (range k)
                                     state (nth clusters i)]
                                 [state i]))
          edges (reduce-kv
                 (fn [present from row]
                   (reduce-kv
                    (fn [present2 to w]
                      (when-not (and (canon/finite-number? w)
                                     (>= (double w) 0.0))
                        (invalid! "partition transition counts must be finite non-negative"
                                  {:from from :to to :count w}))
                      (if (and (pos? (double w))
                               (contains? block-index from)
                               (contains? block-index to))
                        (update present2 [(get block-index from)
                                          (get block-index to)] (fnil inc 0))
                        present2))
                    present row))
                 {} counts)
          possible (* n n)
          log-ml (reduce + 0.0
                         (for [r (range k) s (range k)
                               :let [trials (* (long (nth sizes r)) (long (nth sizes s)))
                                     observed (long (get edges [r s] 0))]]
                           (- (amath/log-beta (+ observed alpha)
                                              (+ trials (- observed) beta))
                              (amath/log-beta alpha beta))))
          bic (* 0.5 k k (Math/log (max 1.0 possible)))
          prior-penalty (* (double (or (:structure-penalty opts)
                                       structure-penalty-weight))
                           0.5 k k (Math/log (+ 1.0 possible)))]
      {:log-marginal-likelihood (double log-ml)
       :bic-penalty (double bic)
       :log-prior-penalty (double prior-penalty)
       :log-evidence (- (double log-ml) (double bic) (double prior-penalty))})))

(defn compare-partition-candidates
  "Score and normalize a candidate vector with a stable log-sum-exp."
  [counts candidates opts]
  (let [scored (mapv (fn [clusters]
                       (assoc (partition-evidence counts clusters opts)
                              :clusters (vec clusters)))
                     candidates)]
    (if (empty? scored)
      []
      (let [maximum (apply max (map :log-evidence scored))
            z (reduce + 0.0
                      (map #(Math/exp (- (double (:log-evidence %)) maximum))
                           scored))
            log-z (+ maximum (Math/log z))]
        (mapv (fn [candidate]
                (assoc candidate :log-posterior
                       (- (double (:log-evidence candidate)) log-z)))
              scored)))))

(defn- block-score
  [{:keys [offdiag totals active penalty-weight]} clusters]
  (let [{:keys [kout kin m]} totals]
    (if-not (pos? m)
      {:gain 0.0 :modularity 0.0 :penalty 0.0 :score 0.0}
      (let [part (assignment clusters)
            q (reduce
               + 0.0
               (for [s active
                     t active
                     :when (= (get part s) (get part t))
                     :let [w (double (get-in offdiag [s t] 0.0))
                           expected (/ (* (double (get kout s 0.0))
                                          (double (get kin t 0.0)))
                                       m)]]
                 (- w expected)))
            modularity (/ q m)
            gain (* m modularity)
            k (count clusters)
            penalty (* (double penalty-weight) 0.5 k (dec k)
                       (Math/log (+ 1.0 m)))
            score (- gain penalty)]
        {:gain gain :modularity modularity :penalty penalty :score score}))))

(defn- valid-partition? [clusters opts isolated]
  (let [min-size (long (:min-basin-size opts 2))
        n-total (+ (count clusters) (count isolated))]
    (and (>= n-total (long (:min-clusters opts 2)))
         (or (empty? isolated) (<= min-size 1))
         (every? #(>= (count %) min-size) clusters))))

(defn- cluster-sort-key [c]
  (canon/canonical-key (first (canon/sort-canonical c))))

(defn- merge-clusters [clusters i j]
  (let [[a b] (sort-by cluster-sort-key [(nth clusters i) (nth clusters j)])
        merged (into a b)]
    (vec (sort-by cluster-sort-key
                  (concat [merged]
                          (keep-indexed (fn [idx c]
                                          (when-not (or (= idx i) (= idx j))
                                            c))
                                        clusters))))))

(defn- best-merge [clusters score-fn]
  (let [n (count clusters)
        cands (for [i (range n) j (range (inc i) n)
                    :let [merged (merge-clusters clusters i j)
                          sc (:score (score-fn merged))]]
                {:score sc
                 :tie [(cluster-sort-key (nth clusters i))
                       (cluster-sort-key (nth clusters j))]
                 :merged merged})]
    (when (seq cands)
      (:merged
       (reduce (fn [best c]
                 (if (or (> (double (:score c))
                            (+ (double (:score best)) 1.0e-12))
                         (and (<= (Math/abs (- (double (:score c))
                                              (double (:score best))))
                                  1.0e-12)
                              (neg? (compare (:tie c) (:tie best)))))
                   c best))
               (first cands) (rest cands))))))

(defn- greedy-evidence-clusters
  [offdiag states opts]
  (let [totals (edge-totals offdiag)
        has-degree? (fn [s]
                      (or (some pos? (vals (get offdiag s {})))
                          (some #(pos? (double (get-in offdiag [% s] 0.0)))
                                states)))
        active (vec (filter has-degree? states))
        isolated (vec (remove has-degree? states))
        score-fn (partial block-score
                          {:offdiag offdiag :totals totals :active active
                           :penalty-weight (double (or (:structure-penalty opts)
                                                       structure-penalty-weight))})
        start (vec (sort-by cluster-sort-key (map hash-set active)))
        step (fn [{:keys [clusters best best-score]}]
               (if (> (count clusters) 1)
                 (let [nxt (best-merge clusters score-fn)
                       sc (:score (score-fn nxt))
                       valid? (valid-partition? nxt opts isolated)]
                   {:clusters nxt
                    :best (if (and valid? (> (double sc) (double best-score)))
                            nxt best)
                    :best-score (if (and valid? (> (double sc)
                                                   (double best-score)))
                                  sc best-score)})
                 {:clusters clusters :best best :best-score best-score}))
        init (let [sc (:score (score-fn start))
                   valid? (valid-partition? start opts isolated)]
               {:clusters start
                :best (if valid? start nil)
                :best-score (if valid? sc -1.0e300)})]
    {:init init :step step :active active :isolated isolated
     :score-fn score-fn :totals totals}))

(defn- run-greedy [ctx opts]
  (loop [state (:init ctx)]
    (let [nxt ((:step ctx) state)]
      (if (= (count (:clusters nxt)) 1)
        nxt
        (if (= (:clusters nxt) (:clusters state))
          nxt
          (recur nxt))))))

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
         {:id id :members (vec (sort-by canon/canonical-key members))
          :size (count members)
          :confidence (basin-confidence (:rows ctx) (:pi ctx) members)})))

(defn- partition-map
  [ctx clusters status evidence]
  (let [states (:states ctx)
        basins (build-basins ctx clusters)
        micro->basin (into {} (for [b basins, m (:members b)] [m (:id b)]))
        basin->micros (into {} (map (juxt :id :members) basins))
        basins-map (into {} (map (juxt :id identity) basins))
        adj (basin-adjacency (:counts ctx) micro->basin (keys basin->micros))
        [dwell flux] (dwell-flux (:rows ctx) (:pi ctx) micro->basin)
        gain (double (:score evidence 0.0))]
    {:schema-version schema-version
     :type :partition
     :micro->basin micro->basin
     :basin->micros basin->micros
     :basins basins-map
     :adjacency adj
     :portals {}
     :metrics {:modularity (double (:modularity evidence 0.0))
               :block-null-gain (double (:gain evidence 0.0))
               :complexity-penalty (double (:penalty evidence 0.0))
               :log-evidence-gain gain
               :bayes-factor (Math/exp (max -700.0 (min 700.0 gain)))
               :model-posterior (/ 1.0 (+ 1.0 (Math/exp (- gain))))
               :internal-dwell-ratio (double dwell)
               :boundary-flux (double flux)
               :micro-diameter (graph/shortest-path-diameter (:adjacency ctx))
               :basin-diameter (graph/shortest-path-diameter adj)
               :n-micro (count states)
               :n-basins (count basins)}
     :status status
     :canonical-order (vec states)}))

(defn- empty-partition [states status]
  {:schema-version schema-version :type :partition
   :micro->basin {} :basin->micros {} :basins {} :adjacency {}
   :portals {}
   :metrics {:modularity 0.0 :block-null-gain 0.0 :complexity-penalty 0.0
             :log-evidence-gain 0.0 :bayes-factor 1.0 :model-posterior 0.5
             :internal-dwell-ratio 0.0 :boundary-flux 0.0
             :micro-diameter 0 :basin-diameter 0
             :n-micro (count states) :n-basins 0}
   :status status :canonical-order (vec states)})

(defn- flat-partition [ctx]
  (let [states (:states ctx)
        clusters (if (seq states) [(set states)] [])]
    (partition-map ctx clusters :flat
                   {:score 0.0 :modularity 0.0 :gain 0.0 :penalty 0.0})))

(defn- within-dwell-flux? [cfg metrics]
  (and (>= (double (:internal-dwell-ratio metrics 0.0))
           (double (:min-dwell-ratio cfg 0.75)))
       (<= (double (:boundary-flux metrics 1.0))
           (double (:max-boundary-flux cfg 0.25)))))

(defn discover-partition
  "Discover a deterministic metastable partition from transition-model
  evidence using Bayesian/BIC comparison of degree-corrected block partitions
  against the configuration null. Returns a validated partition map."
  [evidence opts]
  (let [cfg (merge-config opts)
        _ (check-config cfg)
        tg (graph/transition-graph evidence cfg)
        states (:states tg)
        counts (:counts tg)
        rows (:rows tg)
        pi (:stationary tg)]
    (if (empty? states)
      (empty-partition states :no-partition)
      (let [ctx {:states states :counts counts :rows rows :pi pi
                 :adjacency (:adjacency tg)}]
        (if (empty? counts)
          (flat-partition ctx)
          (let [offdiag (offdiag-counts counts)
                greedy (greedy-evidence-clusters offdiag states cfg)
                final (run-greedy greedy cfg)
                clusters (:best final)
                isolated (:isolated greedy)
                min-size (long (:min-basin-size cfg 2))]
            (if (or (nil? clusters)
                    (< (count clusters) 1)
                    (and (seq isolated) (> min-size 1))
                    (<= (double (:best-score final)) 1.0e-12))
              (flat-partition ctx)
              (let [all-clusters (vec (sort-by cluster-sort-key
                                               (concat clusters
                                                       (map hash-set isolated))))
                    ev ((:score-fn greedy) clusters)
                    cand (partition-map ctx all-clusters :partition ev)]
                (cond
                  (> (count all-clusters) (long (:max-basins cfg 8)))
                  (empty-partition states :no-partition)
                  (and (>= (count all-clusters) (long (:min-clusters cfg 2)))
                       (within-dwell-flux? cfg (:metrics cand)))
                  cand
                  :else (flat-partition ctx))))))))))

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
