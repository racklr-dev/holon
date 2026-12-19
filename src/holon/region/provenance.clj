(ns holon.region.provenance
  "Provenance DAG links, SCC condensation/hierarchy levels, recurrent edge
  classification, and spatial/temporal join records.")

(defn add-link [prov from to meta]
  (update prov :links conj
          (merge {:from from :to to :meta (or meta {})} meta)))

(defn make-provenance [& {:keys [links]}]
  {:links (vec (or links [])) :recurrent #{} :levels {} :sccs []})

(defn- finish-order
  "Iterative DFS finishing order over sorted adjacency."
  [adj nodes]
  (loop [roots (seq nodes) seen #{} order []]
    (if-let [r (first roots)]
      (if (contains? seen r)
        (recur (next roots) seen order)
        (let [[seen order]
              (loop [stack [[r false]] seen seen order order]
                (if-let [frame (peek stack)]
                  (let [node (nth frame 0) expanded? (nth frame 1)]
                    (if expanded?
                      (recur (pop stack) seen (conj order node))
                      (if (contains? seen node)
                        (recur (pop stack) seen order)
                        (let [seen (conj seen node)
                              nbrs (get adj node [])
                              frames (-> (pop stack)
                                         (conj [node true])
                                         (into (map (fn [n] [n false]) nbrs)))]
                          (recur frames seen order)))))
                  [seen order]))]
          (recur (next roots) seen order)))
      [seen order])))

(defn- reachable-set
  "Return seen extended with nodes reachable from start, skipping blocked."
  [adj start blocked]
  (loop [stack [start] seen blocked]
    (if-let [x (peek stack)]
      (if (contains? seen x)
        (recur (pop stack) seen)
        (let [nbrs (get adj x [])]
          (recur (into (pop stack) (remove seen nbrs)) (conj seen x))))
      seen)))

(defn analyze-provenance
  "Compute deterministic SCCs, recurrent edge set, and hierarchy levels.
  Level: raw node or node with no region inputs =0; else 1+max(level of
  acyclic predecessor SCCs/regions). Recurrent edges (inside SCC) never
  increase level."
  [prov regions]
  (let [links (:links prov [])
        active (set (or (seq regions) (keys (reduce (fn [m l] (assoc m (:from l) 1 (:to l) 1)) {} links))))
        nodes (vec (sort-by pr-str active))
        adj-sets (reduce (fn [m l]
                           (if (and (contains? active (:from l)) (contains? active (:to l)))
                             (update m (:from l) (fnil conj #{}) (:to l))
                             m))
                         {} links)
        adj (into {} (for [[a bs] adj-sets] [a (vec (sort-by pr-str bs))]))
        radj (reduce (fn [m [a bs]]
                       (reduce (fn [m b]
                                 (update m b (fnil conj []) a))
                               m bs))
                     {} adj)
        [_seen order] (finish-order adj nodes)
        ;; Kosaraju: reverse finishing order on transpose, radj built once
        [_seen2 comps]
        (loop [roots (reverse order) seen #{} comps []]
          (if-let [r (first roots)]
            (if (contains? seen r)
              (recur (rest roots) seen comps)
              (let [seen' (reachable-set radj r seen)
                    comp (set (remove #(contains? seen %) seen'))]
                (recur (rest roots) seen' (conj comps comp))))
            [seen comps]))
        sccs (vec (sort-by (fn [c] (mapv pr-str (sort-by pr-str c))) comps))
        node->scc (into {} (for [[i c] (map-indexed vector sccs) n c] [n i]))
        recurrent (set (for [l links
                             :let [a (:from l) b (:to l)]
                             :when (and (contains? node->scc a) (contains? node->scc b)
                                        (= (get node->scc a) (get node->scc b))
                                        (not= a b))]
                         [a b]))
        ;; condensation edges
        dag (reduce (fn [m l]
                      (let [a (get node->scc (:from l)) b (get node->scc (:to l))]
                        (if (and a b (not= a b))
                          (update m a (fnil conj #{}) b)
                          m)))
                    (into {} (for [i (range (count sccs))] [i #{}]))
                    links)
        ;; topological levels via Kahn longest path
        indeg (reduce (fn [m a]
                        (reduce (fn [m b] (update m b inc)) m (get dag a #{})))
                      (into {} (for [i (range (count sccs))] [i 0]))
                      (keys dag))
        levels-scc (loop [q (vec (sort (filter #(zero? (get indeg %)) (range (count sccs)))))
                          indeg indeg
                          lv (into {} (for [i (range (count sccs))] [i 0]))]
                     (if-let [u (first q)]
                       (let [outs (sort (get dag u #{}))
                             [indeg' lv']
                             (reduce (fn [[ind lv] v]
                                       [(update ind v dec)
                                        (update lv v #(max (long (or % 0)) (inc (long (get lv u 0)))))] )
                                     [indeg lv] outs)
                             q' (into (vec (rest q))
                                      (sort (filter #(zero? (long (get indeg' %))) outs)))]
                         (recur q' indeg' lv'))
                       lv))
        levels (into {} (for [n nodes] [n (get levels-scc (get node->scc n) 0)]))]
    (assoc prov :recurrent recurrent :levels levels :sccs sccs)))

(defn hierarchy-level [prov region-id] (get-in prov [:levels region-id] 0))

(defn join-record
  "Spatial/temporal provenance join record."
  [{:keys [entity-id region-id column-id event-id channel-id spatial-evidence temporal-evidence]}]
  {:entity-id entity-id :region-id region-id :column-id column-id
   :event-id event-id :channel-id channel-id
   :spatial-evidence spatial-evidence :temporal-evidence temporal-evidence})
