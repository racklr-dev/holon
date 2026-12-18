(ns holon.bench.spatial-eval
  "S1 evaluation harness: held-out-edge exclusion, corrected E1 association
  quality and E2 spatial-prior generalization, E3 snapshot dataset builder,
  and shared bootstrap/budget helpers. E4 evaluation lives in the demo
  adapter namespace outside the engine."
  (:require [clojure.string :as str]
            [holon.rng :as rng]
            [holon.spatial :as spatial]))

(def eval-seed 20261219)
(def boot-seed 20261217)
(def boot-reps 10000)

(defn- sorted-ids [ids]
  (vec (sort-by pr-str ids)))

(defn- canonical-pair [a b]
  (let [a (long a) b (long b)]
    [(min a b) (max a b)]))

(defn- pair-index [ids]
  (into {} (map-indexed (fn [i id] [id i]) ids)))

(defn- held-pair-set [ids held]
  (let [idx (pair-index ids)]
    (set (keep (fn [[a b]]
                 (when-let [ia (get idx a)]
                   (when-let [ib (get idx b)]
                     (canonical-pair ia ib))))
               held))))

(defn- edge-key [a b]
  (let [sa (pr-str a) sb (pr-str b)]
    (if (neg? (compare sa sb)) [a b] [b a])))

(defn eval-training-data
  "Build hint/temporal affinity sources with every held-out edge zeroed from
  ALL sources before combining (exclusion applied before normalization).
  Ids are sorted by pr-str so affinity rows always align with layout ids.
  Returns {:ids :sources :combined-sources :combined :held-out}."
  [ids channels held]
  (let [ids (sorted-ids ids)
        held-pairs (held-pair-set ids held)
        hints (or (:hints channels) {})
        hsrc0 (spatial/hint-affinities ids hints)
        hsrc (into {} (for [[k A] hsrc0]
                        [k (spatial/exclude-affinity-pairs A held-pairs)]))
        ts (or (:temporal-steps channels) [])
        tA (when (seq ts)
             (spatial/exclude-affinity-pairs
              (spatial/temporal-affinity ids ts) held-pairs))
        srcs (cond-> hsrc tA (assoc :temporal tA))
        weights (or (:weights channels) spatial/source-weights)
        comb (spatial/combine-affinities ids srcs weights)]
    {:ids ids
     :sources srcs
     :combined-sources (:A comb)
     :combined comb
     :held-out held-pairs}))

(defn eval-layout
  "Layout for an evaluation arm with held-out-edge exclusion.
  mode: :temporal-only :hints-only :combined :random :scrambled."
  ([ids channels held mode] (eval-layout ids channels held mode {}))
  ([ids channels held mode opts]
   (let [ids (sorted-ids ids)]
     (case mode
       :random
       (spatial/random-layout ids (assoc opts :seed (or (:seed opts) eval-seed)))
       :scrambled
       (let [hints (or (:hints channels) {})
             seed (or (:seed opts) eval-seed)
             sh (if (seq hints) (spatial/scramble-hints hints seed) {})
             data (eval-training-data ids {:hints sh
                                           :temporal-steps (:temporal-steps channels)}
                                      held)]
         (spatial/make-layout ids {:sources (:sources data)
                                   :weights spatial/source-weights} opts))
       (let [data (eval-training-data ids channels held)
             srcs (case mode
                    :temporal-only (select-keys (:sources data) [:temporal])
                    :hints-only (dissoc (:sources data) :temporal)
                    :combined (:sources data)
                    (:sources data))]
         (spatial/make-layout ids {:sources srcs
                                   :weights spatial/source-weights} opts))))))

(defn- affinity-zero-on? [A pairs]
  (every? true?
          (for [[i j] pairs]
            (= 0.0 (double (spatial/affinity-value A i j))))))

(defn exclusion-check
  "Mechanical held-out exclusion check for a dataset: verifies every held
  pair is zero in all training sources and combined affinity, in the
  scrambled-hints control, and that the random control carries no hint/
  temporal affinity sources."
  [ids channels held]
  (let [ids (sorted-ids ids)
        held-pairs (held-pair-set ids held)
        data (eval-training-data ids channels held)
        sources-zero? (every? true?
                              (for [A (vals (:sources data))]
                                (affinity-zero-on? A held-pairs)))
        combined-zero? (affinity-zero-on? (:combined-sources data) held-pairs)
        hints (or (:hints channels) {})
        sh (if (seq hints) (spatial/scramble-hints hints eval-seed) {})
        d-scr (eval-training-data ids {:hints sh
                                       :temporal-steps (:temporal-steps channels)}
                                  held)
        scrambled-zero? (and (every? true?
                                     (for [A (vals (:sources d-scr))]
                                       (affinity-zero-on? A held-pairs)))
                             (affinity-zero-on? (:combined-sources d-scr) held-pairs))
        rand-layout (spatial/random-layout ids {:seed eval-seed})
        random-source-free? (and (empty? (:active-sources rand-layout))
                                 (empty? (:source-shares rand-layout)))]
    {:sources-zero? (boolean sources-zero?)
     :combined-zero? (boolean combined-zero?)
     :scrambled-zero? (boolean scrambled-zero?)
     :random-source-free? (boolean random-source-free?)
     :all-ok (boolean (and sources-zero? combined-zero?
                           scrambled-zero? random-source-free?))}))

(defn control-exclusion-check
  "Mechanical check that random/scrambled controls use the same exclusion."
  [ids hints steps held]
  (let [r (exclusion-check ids {:hints hints :temporal-steps steps} held)]
    (assoc r
           :random-same-exclusion? (:random-source-free? r)
           :scrambled-same-exclusion? (:scrambled-zero? r))))

(defn roc-auc
  "Tie-aware Mann-Whitney ROC-AUC using 0-based ascending mid-ranks.
  Sort scores ascending (higher score = better); tied scores share the mean
  of their 0-based sorted positions; AUC =
  (sum(mid-rank positives) - n_pos*(n_pos-1)/2) / (n_pos*n_neg).
  Known answers: positives-first (highest scores) = 1.0, positives-last =
  0.0, all-tied = 0.5; mixed ties hand-computed (0-based mid-ranks)."
  [scores labels]
  (let [scores (vec (map double scores))
        labels (vec (map boolean labels))
        n (count scores)
        npos (count (filter true? labels))
        nneg (- n npos)]
    (if (or (zero? npos) (zero? nneg))
      0.0
      (let [sorted (vec (sort-by first
                                 (map-indexed (fn [i s] [(double s) (long i)])
                                              scores)))
            ranks (double-array n)]
        (loop [i 0]
          (if (< i n)
            (let [s (double (first (nth sorted i)))
                  j (loop [j (inc i)]
                      (if (and (< j n)
                               (= (double (first (nth sorted j))) s))
                        (recur (inc j))
                        j))
                  mid (/ (double (+ i (dec j))) 2.0)]
              (doseq [k (range i j)]
                (aset ranks (long (second (nth sorted k))) mid))
              (recur j))
            nil))
        (let [rank-sum (reduce + 0.0
                               (for [[idx pos?] (map-indexed vector labels)
                                     :when pos?]
                                 (aget ranks (long idx))))]
          (/ (- rank-sum (/ (* (double npos) (double (dec npos))) 2.0))
             (* (double npos) (double nneg))))))))

(defn ranking-metrics
  "AUC (tie-aware) and precision@10 orientation: higher score is better,
  ties for precision@10 resolved by original index order."
  [scores labels]
  (let [scores (vec (map double scores))
        labels (vec (map boolean labels))
        order (vec (sort-by (fn [[i s]] [(- (double s)) (long i)])
                            (map-indexed (fn [i s] [(long i) (double s)]) scores)))
        top (take 10 order)
        hits (count (filter (fn [[i _]] (get labels i false)) top))]
    {:auc (roc-auc scores labels)
     :precision-at-10 (if (seq top)
                        (/ (double hits) (double (count top)))
                        0.0)}))

(defn- mean [xs]
  (if (seq xs)
    (/ (reduce + 0.0 (map double xs)) (double (count xs)))
    0.0))

(defn- heap-used-bytes []
  (let [r (Runtime/getRuntime)]
    (long (- (.totalMemory r) (.freeMemory r)))))

(defn- quantile-doubles [^doubles sorted ^double p]
  (let [n (alength sorted)]
    (aget sorted (max 0 (min (dec n)
                             (long (Math/floor (* p (dec n)))))))))

(defn paired-ci
  "Paired bootstrap CI over per-seed differences (a - b): 10,000 resamples
  seed 20261217, percentile 95% CI."
  [a b]
  (let [diffs (mapv - a b)
        n (count diffs)
        g (rng/make-rng boot-seed)
        boots (double-array boot-reps)]
    (dotimes [i boot-reps]
      (let [s (loop [k 0 acc 0.0]
                (if (< k n)
                  (recur (inc k)
                         (+ acc (double (nth diffs (rng/next-int! g n)))))
                  acc))]
        (aset boots i (/ s (double n)))))
    (java.util.Arrays/sort boots)
    {:mean (mean diffs)
     :lo (quantile-doubles boots 0.025)
     :hi (quantile-doubles boots 0.975)
     :per-seed diffs
     :reps boot-reps
     :seed boot-seed}))

;; --- E1 association quality ---------------------------------------------------

(defn e1-dataset
  "Redesigned E1 ring n=32 benchmark: first-neighbour hints weight 1.0 +
  second-neighbour hints weight 0.5; hold out every 4th first-neighbour edge
  (inferable via alternate paths); seeded random non-edge negatives; seeded
  random walk temporal stream over the training (non-held) graph."
  [seed]
  (let [n 32
        ids (vec (for [i (range n)] (keyword (str "n" i))))
        idx (pair-index ids)
        first-edges (vec (for [i (range n)]
                           [(nth ids i) (nth ids (mod (inc i) n))]))
        second-edges (vec (for [i (range n)]
                            [(nth ids i) (nth ids (mod (+ i 2) n))]))
        full-edges (vec (concat first-edges second-edges))
        held (vec (keep-indexed (fn [i e] (when (zero? (mod i 4)) e)) first-edges))
        held-set (set (map (fn [[a b]] (edge-key a b)) held))
        full-edge-set (set (map (fn [[a b]] (edge-key a b)) full-edges))
        training-first (vec (remove (fn [[a b]]
                                      (contains? held-set (edge-key a b)))
                                    first-edges))
        training-edges (vec (concat training-first second-edges))
        hints {:relations
               (vec (concat
                     (mapv (fn [[a b]]
                             {:a a :b b :weight 1.0 :kind :ring})
                           training-first)
                     (mapv (fn [[a b]]
                             {:a a :b b :weight 0.5 :kind :ring2})
                           second-edges)))}
        full-hints {:relations
                    (vec (concat
                          (mapv (fn [[a b]]
                                  {:a a :b b :weight 1.0 :kind :ring})
                                first-edges)
                          (mapv (fn [[a b]]
                                  {:a a :b b :weight 0.5 :kind :ring2})
                                second-edges)))}
        adj (reduce (fn [m [a b]]
                      (-> m (update a (fnil conj []) b)
                            (update b (fnil conj []) a)))
                    {} training-edges)
        wr (rng/make-rng (+ 3000 seed))
        start (nth ids (rng/next-int! wr n))
        walk (loop [k 0 cur start out [start]]
               (if (< k 239)
                 (let [nbrs (vec (sort-by pr-str (get adj cur [])))]
                   (if (seq nbrs)
                     (let [nx (nth nbrs (rng/next-int! wr (count nbrs)))]
                       (recur (inc k) nx (conj out nx)))
                     out))
                 out))
        non-edge-candidates
        (vec (for [i (range n) j (range (inc i) n)
                   :let [ek (edge-key (nth ids i) (nth ids j))]
                   :when (not (contains? full-edge-set ek))]
               [i j]))
        nr (rng/make-rng (+ 5000 seed))
        neg (loop [out [] selected #{}]
              (if (< (count out) 24)
                (let [cand (nth non-edge-candidates
                                (rng/next-int! nr (count non-edge-candidates)))]
                  (if (contains? selected (edge-key (first cand) (second cand)))
                    (recur out selected)
                    (recur (conj out cand)
                           (conj selected (edge-key (first cand) (second cand))))))
                out))
        pos (mapv (fn [[a b]] [(get idx a) (get idx b)]) held)]
    {:ids ids
     :held held
     :full-edges full-edges
     :training-edges training-edges
     :hints hints
     :full-hints full-hints
     :walk walk
     :steps (mapv vector walk)
     :positives pos
     :negatives neg}))

(defn e1-metrics [layout ids pos neg]
  (let [score (fn [[i j]]
                (- (double (spatial/layout-hop-distance
                            layout (nth ids i) (nth ids j)))))
        ps (mapv score pos)
        ns (mapv score neg)
        scores (vec (concat ps ns))
        labels (vec (concat (repeat (count ps) true)
                            (repeat (count ns) false)))]
    (ranking-metrics scores labels)))

(defn run-e1
  ([] (run-e1 "results/spatial-s1" {}))
  ([_ _]
   (let [arms [:temporal-only :hints-only :combined :random :scrambled]
         seeds [1 2 3 4 5]
         datasets
         (vec
          (for [seed seeds]
            (let [ds (e1-dataset seed)
                  t0 (System/nanoTime)
                  rows
                  (vec
                   (for [arm arms
                         :let [layout (eval-layout
                                       (:ids ds)
                                       {:hints (:hints ds)
                                        :temporal-steps (:steps ds)}
                                       (vec (:held ds)) arm {})
                               metrics (e1-metrics layout (:ids ds)
                                                   (:positives ds)
                                                   (:negatives ds))
                               table-bytes (spatial/runtime-table-bytes layout)]]
                     {:experiment "E1"
                      :seed seed
                      :arm (name arm)
                      :auc (double (:auc metrics))
                      :precision-at-10 (double (:precision-at-10 metrics))
                      :n (:n layout)
                      :L (:L layout)
                      :occupancy (double (:occupancy layout))
                      :collision-displaced (:collision-displaced layout)
                      :source-shares (:source-shares layout)
                      :runtime-table-bytes table-bytes
                      :heap-used-bytes (heap-used-bytes)}))
                  wall-ms (/ (double (- (System/nanoTime) t0)) 1e6)]
              {:seed seed
               :rows rows
               :wall-ms wall-ms
               :max-runtime-table-bytes
               (reduce max 0 (map :runtime-table-bytes rows))
               :peak-heap-used-bytes
               (reduce max 0 (map :heap-used-bytes rows))})))
         rows (vec (mapcat :rows datasets))
         get-sc (fn [arm key]
                  (mapv (fn [seed]
                          (let [row (first (filter #(and (= arm (:arm %))
                                                         (= seed (:seed %)))
                                                   rows))]
                            (double (get row key 0.0))))
                        seeds))
         comb (get-sc "combined" :auc)
         rnd (get-sc "random" :auc)
         temp (get-sc "temporal-only" :auc)
         c-r (paired-ci comb rnd)
         c-t (paired-ci comb temp)
         gates {:combined-beats-random (pos? (double (:lo c-r)))
                :combined-beats-temporal-only (pos? (double (:lo c-t)))}]
     {:experiment "E1"
      :rows rows
      :datasets (vec (for [d datasets]
                       {:seed (:seed d)
                        :wall-ms (:wall-ms d)
                        :max-runtime-table-bytes (:max-runtime-table-bytes d)
                        :peak-heap-used-bytes (:peak-heap-used-bytes d)}))
      :contrasts {:combined-random c-r
                  :combined-temporal c-t}
      :arm-mean-auc (into {}
                          (for [a (map name arms)]
                            [a (mean (for [r rows :when (= a (:arm r))] (:auc r)))]))
      :gates gates
      :all-gates (every? true? (vals gates))})))

;; --- E2 TEM-style structural generalization (spatial-prior probe) -------------

(def e2-families [:ring :torus :clusters])

(defn- norm-edges [raw]
  (vec (sort-by (fn [[a b]] [(pr-str a) (pr-str b)])
                (distinct (map (fn [[a b]] (edge-key a b)) raw)))))

(defn e2-graph-family
  "Redesigned inferable E2 families (tree dropped). Returns base graph edges
  (for held-out selection and training walks) and redundant hint relations."
  [fam]
  (case fam
    :ring
    (let [n 16
          ids (mapv #(keyword (str "t" %)) (range n))]
      {:n n :ids ids
       :base-edges (norm-edges (for [i (range n)]
                                 [(nth ids i) (nth ids (mod (inc i) n))]))
       :redundant-edges (norm-edges (for [i (range n)]
                                      [(nth ids i) (nth ids (mod (+ i 2) n))]))
       :held-every 4})
    :torus
    (let [w 4
          n 16
          ids (mapv #(keyword (str "t" %)) (range n))
          id (fn [r c] (nth ids (+ (* r w) c)))]
      {:n n :ids ids
       :base-edges (norm-edges
                    (concat
                     (for [r (range w) c (range w)]
                       [(id r c) (id r (mod (inc c) w))])
                     (for [r (range w) c (range w)]
                       [(id r c) (id (mod (inc r) w) c)])))
       :redundant-edges (norm-edges
                         (concat
                          (for [r (range w) c (range w)]
                            [(id r c) (id (mod (inc r) w) (mod (inc c) w))])
                          (for [r (range w) c (range w)]
                            [(id r c) (id (mod (inc r) w) (mod (dec c) w))])))
       :held-every 5})
    :clusters
    (let [clusters [[0 1 2 3 4] [5 6 7 8 9] [10 11 12 13 14]]
          n 15
          ids (mapv #(keyword (str "t" %)) (range n))
          id (fn [i] (nth ids i))]
      {:n n :ids ids
       :base-edges (norm-edges
                    (concat
                     (for [cl clusters i (range 5)]
                       [(id (nth cl i)) (id (nth cl (mod (inc i) 5)))])
                     [[(id 0) (id 5)] [(id 5) (id 10)] [(id 0) (id 10)]]))
       :redundant-edges (norm-edges
                         (for [cl clusters i (range 5)]
                           [(id (nth cl i)) (id (nth cl (mod (+ i 2) 5)))]))
       :held-every 5})
    (throw (ex-info "unknown E2 graph family" {:family fam}))))

(defn- graph-distances [ids edges]
  (let [adj (reduce (fn [m [a b]]
                      (-> m (update a (fnil conj []) b)
                            (update b (fnil conj []) a)))
                    {} edges)]
    (into {}
          (for [s ids]
            [s (loop [queue [s] dist {s 0}]
                 (if (empty? queue)
                   dist
                   (let [x (first queue)
                         nxt (vec (distinct
                                   (for [y (get adj x [])
                                         :when (not (contains? dist y))]
                                     y)))
                         d (long (get dist x))
                         dist' (reduce (fn [m y] (assoc m y (inc d)))
                                       dist nxt)]
                     (recur (into (vec (rest queue)) nxt) dist'))))]))))

(defn- components [ids edges]
  (let [adj (reduce (fn [m [a b]]
                      (-> m (update a (fnil conj []) b)
                            (update b (fnil conj []) a)))
                    {} edges)]
    (loop [remaining (set ids) out []]
      (if (seq remaining)
        (let [start (first (sort-by pr-str remaining))
              comp (loop [frontier [start] seen #{start}]
                     (if (seq frontier)
                       (let [x (first frontier)
                             nxt (vec (distinct
                                       (for [y (get adj x [])
                                             :when (not (contains? seen y))]
                                         y)))]
                         (recur (into (vec (rest frontier)) nxt)
                                (into seen nxt)))
                       seen))]
          (recur (reduce disj remaining comp)
                 (conj out (vec (sort-by pr-str comp)))))
        out))))

(defn- bfs-path [adj start goal]
  (if (= start goal)
    [start]
    (loop [queue [start] parent {start nil}]
      (if (empty? queue)
        nil
        (let [x (first queue)
              rst (subvec queue 1)]
          (if (= x goal)
            (loop [n goal path []]
              (if (nil? n)
                (vec (reverse path))
                (recur (get parent n) (conj path n))))
            (let [nbrs (sort-by pr-str (get adj x []))
                  fresh (vec (remove #(contains? parent %) nbrs))
                  parent' (reduce (fn [m y] (assoc m y x)) parent fresh)]
              (recur (into rst fresh) parent'))))))))

(defn e2-dataset
  "Redesigned E2 dataset: held-out base edges absent from training hints and
  walk; redundant relation hints (second-neighbour/diagonal/cluster 2-step)
  make held edges inferable at training-graph distance 2. No arbitrary groups
  hint. Seeded walks restart per component of the non-held base graph plus
  coverage paths visit every node without traversing held-out edges."
  [seed fam]
  (let [{:keys [n ids base-edges redundant-edges held-every]}
        (e2-graph-family fam)
        held (vec (keep-indexed (fn [i e] (when (zero? (mod i held-every)) e))
                                base-edges))
        held-set (set held)
        non-held (vec (remove held-set base-edges))
        adj (reduce (fn [m [a b]]
                      (-> m (update a (fnil conj []) b)
                            (update b (fnil conj []) a)))
                    {} non-held)
        comps (components ids non-held)
        r (rng/make-rng (+ 4000 seed
                             (* 17 (case fam :ring 0 :torus 1 :clusters 2))))
        result
        (loop [cs comps walk [] transitions []]
          (if (seq cs)
            (let [comp (first cs)
                  k (count comp)
                  target (max 1 (long (Math/round
                                       (* 220.0 (/ (double k) (double n))))))
                  start (nth comp (rng/next-int! r k))
                  [lwalk0 ltrans0]
                  (if (<= k 1)
                    [[start] []]
                    (loop [cur start left target lw [start] lt []]
                      (if (pos? left)
                        (let [nbrs (vec (sort-by pr-str (get adj cur [])))]
                          (if (seq nbrs)
                            (let [nx (nth nbrs (rng/next-int! r (count nbrs)))]
                              (recur nx (dec left)
                                     (conj lw nx)
                                     (conj lt [cur nx])))
                            [lw lt]))
                        [lw lt])))
                  [lwalk ltrans]
                  (loop [lw lwalk0 lt ltrans0 visited (set lwalk0)]
                    (let [missing (vec (remove #(contains? visited %) comp))]
                      (if (seq missing)
                        (let [goal (first missing)
                              cur (peek lw)
                              path (bfs-path adj cur goal)
                              rest-path (vec (rest path))
                              new-trans (vec (for [i (range (dec (count path)))]
                                               [(nth path i) (nth path (inc i))]))]
                          (recur (into lw rest-path)
                                 (into lt new-trans)
                                 (into visited rest-path)))
                        [lw lt])))]
              (recur (rest cs)
                     (into walk lwalk)
                     (into transitions ltrans)))
            {:walk walk :transitions transitions}))
        walk (:walk result)
        transitions (:transitions result)
        visits (frequencies walk)
        seen-edges (vec (distinct transitions))
        zero-edges (vec (for [[a b] held
                              [u v] [[a b] [b a]]
                              :when (and (pos? (get visits u 0))
                                         (pos? (get visits v 0)))]
                          [u v]))
        train-counts (reduce (fn [m [u v]]
                               (update m [u v] (fnil inc 0)))
                             {} transitions)
        rel-entry (fn [e w kind]
                    {:a (first e) :b (second e) :weight w :kind kind})
        hints {:relations
               (vec (concat
                     (map #(rel-entry % 1.0 :graph) non-held)
                     (map #(rel-entry % 0.5 :graph-redundant) redundant-edges)))}
        no-info-hints {:relations
                       (vec (map #(rel-entry % 1.0 :graph) non-held))}
        full-hints {:relations
                    (vec (concat
                          (map #(rel-entry % 1.0 :graph) base-edges)
                          (map #(rel-entry % 0.5 :graph-redundant) redundant-edges)))}
        train-hint-edges (norm-edges (concat non-held redundant-edges))
        train-distances (graph-distances ids train-hint-edges)]
    {:experiment "E2"
     :seed seed
     :family fam
     :n n
     :ids ids
     :edges base-edges
     :base-edges base-edges
     :redundant-edges redundant-edges
     :held held
     :non-held non-held
     :components (mapv count comps)
     :hints hints
     :no-info-hints no-info-hints
     :full-hints full-hints
     :train-hint-edges train-hint-edges
     :train-distances train-distances
     :walk walk
     :steps (mapv vector walk)
     :transitions transitions
     :visits visits
     :seen-edges seen-edges
     :zero-edges zero-edges
     :train-counts train-counts}))

(defn jaccard [a b]
  (let [a (or a #{})
        b (or b #{})
        inter (count (filter #(contains? b %) a))
        union (- (+ (count a) (count b)) inter)]
    (if (pos? union)
      (/ (double inter) (double union))
      0.0)))

(defn e2-predict
  "Probabilistic spatial-prior probe (pre-registered before corrected run).
  score(u,v) = log1p(c(u,v)) + 2.0 * Jaccard(S(u),S(v)); hybrid-only passes
  where-support nil so the where term is omitted. Ties broken lexicographically
  by token id. Returns [token score] or nil."
  [token-ids counts where-support u]
  (let [ids (vec (sort-by pr-str token-ids))
        us (if where-support (get where-support u #{}) #{})
        scored (for [v ids
                     :let [c (double (get counts [u v] 0))
                           j (if where-support
                               (jaccard us (get where-support v #{}))
                               0.0)
                           score (+ (Math/log1p c) (* 2.0 j))]
                     :when (and (not= v u) (> score 0.0))]
                 [v score])]
    (when (seq scored)
      (first (sort-by (fn [[v s]] [(- (double s)) (pr-str v)]) scored)))))

(def e2-arms
  [{:name "hybrid-only" :mode :combined :where nil}
   {:name "p1-k0" :mode :combined :where [1 0]}
   {:name "p1-k1" :mode :combined :where [1 1]}
   {:name "p2-k0" :mode :combined :where [2 0]}
   {:name "random-p1-k0" :mode :random :where [1 0]}
   {:name "scrambled-p1-k0" :mode :scrambled :where [1 0]}
   {:name "temporal-only-p1-k0" :mode :temporal-only :where [1 0]}
   {:name "hints-only-p1-k0" :mode :hints-only :where [1 0]}
   {:name "no-info-p1-k0" :mode :combined :where [1 0]
    :hints-key :no-info-hints}])

(defn where-support [layout ids where]
  (when where
    (let [[P k] where]
      (into {}
            (for [t ids]
              [t (set (map first
                           (:support (spatial/where-block
                                      layout [t]
                                      {:parent-resolution P :k k}))))])))))

(defn- edge-acc [predictor edges]
  (if (seq edges)
    (/ (double (count (for [[u v] edges
                            :let [pred (predictor u)]
                            :when (and pred (= v (first pred)))]
                        1)))
       (double (count edges)))
    0.0))

(defn- bfs-neighbor-dists [neighbors ^long start ^long m]
  (let [dists (long-array m -1)
        queue (long-array m)]
    (aset dists start 0)
    (aset queue 0 start)
    (loop [head 0 tail 1]
      (if (< head tail)
        (let [cur (aget queue head)
              d (aget dists cur)
              nbrs (get neighbors cur)
              tail2 (loop [k 0 t tail]
                      (if (< k (alength ^ints nbrs))
                        (let [nb (long (aget ^ints nbrs k))]
                          (if (neg? (aget dists nb))
                            (do (aset dists nb (inc d))
                                (aset queue t nb)
                                (recur (inc k) (inc t)))
                            (recur (inc k) t)))
                        t))]
          (recur (inc head) tail2))
        dists))))

(defn- layout-hop-map [layout ids]
  (let [ids (vec ids)
        n (count ids)
        cells (:cells layout)
        neighbors (:neighbors layout)
        cidx (:cell-index layout)]
    (if (and cells neighbors cidx)
      (let [m (alength ^longs cells)
            starts (mapv (fn [id]
                           (let [addr (spatial/layout-address layout id)
                                 idx (get cidx addr)]
                             (long (or idx
                                       (throw (ex-info "layout address missing from cell index"
                                                       {:id id :address addr}))))))
                         ids)]
        (reduce
         (fn [outer [i id]]
           (let [dists (bfs-neighbor-dists neighbors (nth starts i) m)]
             (assoc outer id
                    (into {} (for [j (range n)]
                               [(nth ids j)
                                (long (aget dists (nth starts j)))])))))
         {} (map-indexed vector ids)))
      (into {}
            (for [a ids]
              [a (into {} (for [b ids]
                            [b (long (spatial/layout-hop-distance layout a b))]))])))))

(defn- harmonic-mean [n]
  (if (pos? (long n))
    (/ (reduce + 0.0 (for [k (range 1 (inc (long n)))]
                        (/ 1.0 (double k))))
       (double n))
    0.0))

(defn- summarize-ranks [entries]
  (let [entries (vec (remove nil? entries))
        n (count entries)]
    (if (zero? n)
      {:n 0 :top1-count 0 :top1 0.0 :mrr 0.0 :hit3 0.0 :hit5 0.0
       :chance-mrr 0.0 :chance-hit3 0.0 :chance-hit5 0.0}
      (let [hits1 (count (filter #(= 1 (long (:rank %))) entries))
            hit3 (count (filter #(<= (long (:rank %)) 3) entries))
            hit5 (count (filter #(<= (long (:rank %)) 5) entries))
            mrr (reduce + 0.0 (map #(/ 1.0 (double (:rank %))) entries))]
        {:n n
         :top1-count hits1
         :top1 (/ (double hits1) (double n))
         :mrr (/ mrr (double n))
         :hit3 (/ (double hit3) (double n))
         :hit5 (/ (double hit5) (double n))
         :chance-mrr (/ (reduce + 0.0 (map #(harmonic-mean (:n %)) entries))
                        (double n))
         :chance-hit3 (/ (reduce + 0.0
                                 (map #(/ (double (min 3 (long (:n %))))
                                          (double (max 1 (long (:n %)))))
                                      entries))
                         (double n))
         :chance-hit5 (/ (reduce + 0.0
                                 (map #(/ (double (min 5 (long (:n %))))
                                          (double (max 1 (long (:n %)))))
                                      entries))
                         (double n))}))))

(defn- rank-of [ranked v]
  (let [idx (first (keep-indexed (fn [i w] (when (= w v) i)) ranked))]
    (if idx (inc (long idx)) (max 1 (count ranked)))))

(defn e2-joint-score
  "Pre-registered joint spatial-prior score: 2.0 * Jaccard(S(u),S(w)) - hop;
  higher is better, ties broken lexicographically by token id. Hybrid-only
  has Jaccard 0 and ranks by -hop."
  [hop jaccard]
  (- (* 2.0 (double jaccard)) (double hop)))

(defn- spatial-metrics-edges [ds where-support hop-map edges]
  (let [ids (:ids ds)
        counts (:train-counts ds)
        tdist (:train-distances ds)
        per-edge
        (for [[u v] edges]
          (let [us (if where-support (get where-support u #{}) #{})
                dm (get tdist u)
                dtrue (get dm v)
                cand-desc (fn [w]
                            (let [hop (long (get (get hop-map u) w 0))
                                  j (if where-support
                                      (jaccard us (get where-support w #{}))
                                      0.0)]
                              {:id w :hop hop :j (double j)}))
                cands (vec (for [w ids
                                 :when (and (not= w u)
                                            (zero? (get counts [u w] 0)))]
                             (cand-desc w)))
                ranked-joint (sort-by (fn [{:keys [id hop j]}]
                                        [(- (e2-joint-score hop j)) (pr-str id)])
                                      cands)
                ranked-hop (sort-by (fn [{:keys [id hop]}]
                                      [(double hop) (pr-str id)])
                                    cands)
                rank-of-desc (fn [ranked]
                               (let [idx (first (keep-indexed
                                                 (fn [i d] (when (= (:id d) v) i))
                                                 ranked))]
                                 (if idx (inc (long idx)) (max 1 (count ranked)))))
                matched-joint (if (some? dtrue)
                                (vec (filter #(= (long dtrue)
                                                 (long (get dm (:id %) 0)))
                                             ranked-joint))
                                [])
                matched-hop (if (some? dtrue)
                              (vec (filter #(= (long dtrue)
                                               (long (get dm (:id %) 0)))
                                           ranked-hop))
                              [])]
            {:all-joint {:rank (rank-of-desc ranked-joint)
                         :n (max 1 (count ranked-joint))}
             :all-hop {:rank (rank-of-desc ranked-hop)
                       :n (max 1 (count ranked-hop))}
             :matched-joint (when (seq matched-joint)
                              {:rank (rank-of-desc matched-joint)
                               :n (count matched-joint)})
             :matched-hop (when (seq matched-hop)
                            {:rank (rank-of-desc matched-hop)
                             :n (count matched-hop)})}))
        all-summary (summarize-ranks (map :all-joint per-edge))
        matched-summary (summarize-ranks (map :matched-joint per-edge))
        hop-all (summarize-ranks (map :all-hop per-edge))
        hop-matched (summarize-ranks (map :matched-hop per-edge))]
    (assoc all-summary
           :matched matched-summary
           :hop-first (assoc hop-all :matched hop-matched))))

(defn e2-spatial-prior-metrics
  "Zero-shot spatial-prior ranking of true unseen successor among unseen
  candidates C(u) = tokens w != u with training transition count 0.
  Ranking ascending by hop distance, higher where-overlap Jaccard (when
  where-support present), lexicographic token id. Reports MRR, hit@3, hit@5,
  top-1, analytic uniform chance, and the training-graph-distance-matched
  candidate subset (same training-graph distance as the true successor)."
  ([ds layout where-support]
   (e2-spatial-prior-metrics ds layout where-support (:zero-edges ds)))
  ([ds layout where-support edges]
   (spatial-metrics-edges ds where-support
                          (layout-hop-map layout (:ids ds))
                          edges)))

(defn e2-seen-edge-acc
  "Count-only next-token predictor over seen transitions for all arms
  (unchanged by where support): argmax_{w : c(u,w)>0} c(u,w), ties
  lexicographic token id."
  [ds]
  (let [ids (:ids ds)
        counts (:train-counts ds)
        best-for (fn [u]
                   (let [cands (vec (for [w ids
                                          :let [c (long (get counts [u w] 0))]
                                          :when (pos? c)]
                                      [w c]))]
                     (when (seq cands)
                       (first (sort-by (fn [[w c]] [(- c) (pr-str w)])
                                       cands)))))
        us (set (map first (:seen-edges ds)))
        best-map (into {} (for [u us] [u (best-for u)]))
        edges (:seen-edges ds)
        n (count edges)]
    (if (pos? n)
      (/ (double (count (for [[u v] edges
                              :let [b (get best-map u)]
                              :when (and b (= v (first b)))]
                          1)))
         (double n))
      0.0)))

(defn- held-path-order [comp adj]
  (if (<= (count comp) 1)
    (vec comp)
    (let [start (or (first (sort-by pr-str
                                    (filter #(<= (count (get adj % [])) 1)
                                            comp)))
                    (first (sort-by pr-str comp)))]
      (loop [cur start out [] seen #{}]
        (if (or (nil? cur) (contains? seen cur))
          out
          (let [nxt (first (sort-by pr-str
                                   (remove seen (get adj cur []))))]
            (recur nxt (conj out cur) (conj seen cur))))))))

(defn e2-oracle-layout
  "Topology-preserving oracle layout for E2 readout ceiling tests only:
  full graph knowledge (held edges included). Each held-edge connected
  component is placed along adjacent dodeca cells at separated anchors;
  isolated nodes occupy other separated anchors. Not used for arm results."
  [ds]
  (let [ids (:ids ds)
        held (:held ds)
        adj (reduce (fn [m [a b]]
                      (-> m (update a (fnil conj []) b)
                            (update b (fnil conj []) a)))
                    {} held)
        comps (vec (sort-by (fn [c] (pr-str (first c)))
                            (components ids held)))
        anchors (vec (distinct
                      (for [lat [-70.0 -35.0 0.0 35.0 70.0]
                            lon [0.0 72.0 144.0 216.0 288.0]]
                        (long (spatial/lon-lat->cell [lon lat] 3)))))
        _ (when (< (count anchors) (count comps))
            (throw (ex-info "not enough oracle anchors" {:anchors (count anchors)
                                                          :groups (count comps)})))
        groups (vec (map-indexed
                     (fn [gi comp]
                       {:nodes (held-path-order comp adj)
                        :anchor (long (nth anchors gi))})
                     comps))
        selected-anchors (set (map :anchor groups))
        used (atom selected-anchors)
        id->cell (atom {})]
    (doseq [{:keys [nodes anchor]} groups]
      (loop [ns nodes cell anchor]
        (when (seq ns)
          (swap! id->cell assoc (first ns) cell)
          (when (seq (rest ns))
            (let [nxt (first (remove @used (spatial/cell-neighbors cell)))]
              (when (nil? nxt)
                (throw (ex-info "oracle path has no free adjacent cell"
                                {:node (first ns) :cell cell})))
              (let [nxt (long nxt)]
                (swap! used conj nxt)
                (recur (rest ns) nxt)))))))
    (let [coords (into {}
                       (for [[id cell] @id->cell]
                         [id (let [[lon lat] (spatial/cell->lon-lat cell)]
                               [lon lat 0.0])]))]
      (spatial/make-layout ids
                           {:hints {:coordinates coords}}
                           {:addressing :coordinate
                            :frame :geo
                            :resolution 3}))))

(defn run-e2
  ([] (run-e2 {}))
  ([_]
   (let [fams e2-families
         seeds [1 2 3 4 5]
         datasets
         (vec
          (for [seed seeds
                fam fams]
            (let [ds (e2-dataset seed fam)
                  _excl (exclusion-check
                         (:ids ds)
                         {:hints (:hints ds)
                          :temporal-steps (:steps ds)}
                         (:held ds))
                  t0 (System/nanoTime)
                  rows
                  (vec
                   (for [arm-def e2-arms
                         :let [arm-name (:name arm-def)
                               mode (:mode arm-def)
                               where (:where arm-def)
                               hints-key (:hints-key arm-def :hints)
                               lt0 (System/nanoTime)
                               layout (eval-layout
                                       (:ids ds)
                                       {:hints (get ds hints-key)
                                        :temporal-steps (:steps ds)}
                                       (:held ds) mode {})
                               ws (where-support layout (:ids ds) where)
                               hop-map (layout-hop-map layout (:ids ds))
                               spatial-metrics
                               (spatial-metrics-edges ds ws hop-map
                                                      (:zero-edges ds))
                               predictor (fn [u]
                                           (e2-predict (:ids ds)
                                                       (:train-counts ds)
                                                       ws u))
                               seen-acc (e2-seen-edge-acc ds)
                               seen-count-zero-acc
                               (edge-acc predictor (:zero-edges ds))
                               bins (into {}
                                          (for [[label lo hi]
                                                [["1" 1 1]
                                                 ["2-3" 2 3]
                                                 ["4-7" 4 7]
                                                 ["8+" 8 999999]]]
                                            (let [es (filter
                                                      (fn [[u _]]
                                                        (let [vv (get (:visits ds) u 0)]
                                                          (and (>= vv lo) (<= vv hi))))
                                                      (:zero-edges ds))
                                                  sm (spatial-metrics-edges
                                                      ds ws hop-map es)]
                                              [label
                                               {:n (count es)
                                                :seen-count-acc (edge-acc predictor es)
                                                :spatial-mrr (:mrr sm)
                                                :spatial-hit3 (:hit3 sm)
                                                :spatial-hit5 (:hit5 sm)
                                                :spatial-top1 (:top1 sm)}])))
                               table-bytes (spatial/runtime-table-bytes layout)
                               wall-ms (/ (double (- (System/nanoTime) lt0)) 1e6)]]
                     {:experiment "E2"
                      :seed seed
                      :family (name fam)
                      :arm arm-name
                      :seen-edge-acc (double seen-acc)
                      :spatial-prior-zero-shot-mrr
                      (double (:mrr spatial-metrics))
                      :spatial-prior-zero-shot-hit3
                      (double (:hit3 spatial-metrics))
                      :spatial-prior-zero-shot-hit5
                      (double (:hit5 spatial-metrics))
                      :spatial-prior-zero-shot-top1
                      (double (:top1 spatial-metrics))
                      :spatial-prior-matched-mrr
                      (double (get-in spatial-metrics [:matched :mrr] 0.0))
                      :spatial-prior-matched-hit3
                      (double (get-in spatial-metrics [:matched :hit3] 0.0))
                      :spatial-prior-matched-hit5
                      (double (get-in spatial-metrics [:matched :hit5] 0.0))
                      :spatial-chance-mrr
                      (double (:chance-mrr spatial-metrics))
                      :spatial-chance-hit3
                      (double (:chance-hit3 spatial-metrics))
                      :spatial-chance-hit5
                      (double (:chance-hit5 spatial-metrics))
                      :spatial-matched-chance-mrr
                      (double (get-in spatial-metrics [:matched :chance-mrr] 0.0))
                      :hop-first-mrr
                      (double (get-in spatial-metrics [:hop-first :mrr] 0.0))
                      :hop-first-hit3
                      (double (get-in spatial-metrics [:hop-first :hit3] 0.0))
                      :hop-first-hit5
                      (double (get-in spatial-metrics [:hop-first :hit5] 0.0))
                      :hop-first-matched-mrr
                      (double (get-in spatial-metrics [:hop-first :matched :mrr] 0.0))
                      :seen-count-zero-shot-acc (double seen-count-zero-acc)
                      :zero-shot-edge-acc (double seen-count-zero-acc)
                      :n-zero-edges (count (:zero-edges ds))
                      :seen-edges (count (:seen-edges ds))
                      :zero-shot-by-revisits bins
                      :n (:n layout)
                      :L (:L layout)
                      :occupancy (double (:occupancy layout))
                      :collision-displaced (:collision-displaced layout)
                      :source-shares (:source-shares layout)
                      :runtime-table-bytes table-bytes
                      :wall-ms wall-ms
                      :heap-used-bytes (heap-used-bytes)}))
                  wall-ms (/ (double (- (System/nanoTime) t0)) 1e6)]
              {:seed seed
               :family fam
               :rows rows
               :wall-ms wall-ms
               :max-runtime-table-bytes
               (reduce max 0 (map :runtime-table-bytes rows))
               :peak-heap-used-bytes
               (reduce max 0 (map :heap-used-bytes rows))
               :exclusion-ok (:all-ok _excl)})))
         rows (vec (mapcat :rows datasets))
         seed-arm-mean
         (fn [arm key]
           (mapv (fn [s]
                   (let [rs (filter #(and (= arm (:arm %)) (= s (:seed %))) rows)]
                     (mean (map key rs))))
                 seeds))
         layout-specs
         (vec
          (for [ctrl ["random-p1-k0" "scrambled-p1-k0" "no-info-p1-k0"]
                [suffix metric-key]
                [["mrr" :spatial-prior-zero-shot-mrr]
                 ["hit3" :spatial-prior-zero-shot-hit3]
                 ["matched-mrr" :spatial-prior-matched-mrr]]
                :let [hints (seed-arm-mean "hints-only-p1-k0" metric-key)
                      ctrl-v (seed-arm-mean ctrl metric-key)
                      ci (paired-ci hints ctrl-v)]]
            {:contrast-key (keyword (str "hints-only-minus-" ctrl "-" suffix))
             :gate-key (keyword (str "hints-only-" suffix "-beats-" ctrl))
             :ci ci}))
         layout-contrasts (into {} (map (juxt :contrast-key :ci) layout-specs))
         layout-gates
         (into {}
               (for [{:keys [gate-key ci]} layout-specs]
                 [gate-key (pos? (double (:lo ci)))]))
         seen-base (seed-arm-mean "hybrid-only" :seen-edge-acc)
         seen-prim (seed-arm-mean "p1-k0" :seen-edge-acc)
         seen-reg (/ (- (reduce + 0.0 seen-base)
                         (reduce + 0.0 seen-prim))
                     (double (count seeds)))
         gates (assoc layout-gates
                      :seen-edge-regression-le-1pp (<= seen-reg 0.01))]
     {:experiment "E2"
      :rows rows
      :datasets (vec (for [d datasets]
                       {:seed (:seed d)
                        :family (name (:family d))
                        :wall-ms (:wall-ms d)
                        :max-runtime-table-bytes (:max-runtime-table-bytes d)
                        :peak-heap-used-bytes (:peak-heap-used-bytes d)
                        :exclusion-ok (:exclusion-ok d)}))
      :contrasts layout-contrasts
      :arm-spatial-mrr-mean
      (into {}
            (for [arm-def e2-arms]
              [(:name arm-def)
               (mean (for [r rows :when (= (:name arm-def) (:arm r))]
                       (:spatial-prior-zero-shot-mrr r)))]))
      :arm-spatial-hit3-mean
      (into {}
            (for [arm-def e2-arms]
              [(:name arm-def)
               (mean (for [r rows :when (= (:name arm-def) (:arm r))]
                       (:spatial-prior-zero-shot-hit3 r)))]))
      :arm-spatial-hit5-mean
      (into {}
            (for [arm-def e2-arms]
              [(:name arm-def)
               (mean (for [r rows :when (= (:name arm-def) (:arm r))]
                       (:spatial-prior-zero-shot-hit5 r)))]))
      :arm-spatial-matched-mrr-mean
      (into {}
            (for [arm-def e2-arms]
              [(:name arm-def)
               (mean (for [r rows :when (= (:name arm-def) (:arm r))]
                       (:spatial-prior-matched-mrr r)))]))
      :arm-hop-first-mrr-mean
      (into {}
            (for [arm-def e2-arms]
              [(:name arm-def)
               (mean (for [r rows :when (= (:name arm-def) (:arm r))]
                       (:hop-first-mrr r)))]))
      :arm-hop-first-matched-mrr-mean
      (into {}
            (for [arm-def e2-arms]
              [(:name arm-def)
               (mean (for [r rows :when (= (:name arm-def) (:arm r))]
                       (:hop-first-matched-mrr r)))]))
      :arm-zero-shot-mean
      (into {}
            (for [arm-def e2-arms]
              [(:name arm-def)
               (mean (for [r rows :when (= (:name arm-def) (:arm r))]
                       (:seen-count-zero-shot-acc r)))]))
      :arm-seen-mean
      (into {}
            (for [arm-def e2-arms]
              [(:name arm-def)
               (mean (for [r rows :when (= (:name arm-def) (:arm r))]
                       (:seen-edge-acc r)))]))
      :seen-edge-regression (double seen-reg)
      :gates gates
      :all-gates (every? true? (vals gates))})))

;; --- E3 single-repository snapshot dataset (exclusion + future case study) ----

(defn- path->ns [path]
  (-> path
      (str/replace #"^src/" "")
      (str/replace #"\.clj$" "")
      (str/replace "/" ".")
      (str/replace "_" "-")))

(defn- parse-defns [path text]
  (let [ns-str (path->ns path)
        lines (str/split text #"\n")
        chunks (reduce (fn [acc line]
                         (if (re-find #"^\s*\(defn-?\s+" line)
                           (conj acc [line])
                           (if (seq acc)
                             (conj (pop acc) (conj (peek acc) line))
                             acc)))
                       [] lines)]
    (for [chunk chunks
          :let [head (first chunk)
                m (re-find #"^\s*\(defn-?\s+([^\s\)\]\[]+)" head)]
          :when m]
      (let [nm (second m)]
        {:id (keyword ns-str nm)
         :ns ns-str
         :name nm
         :text (str/join "\n" chunk)}))))

(defn- e3-alt-distance
  "Shortest alternate path length <=3 between a and b in full canonical call
  graph with edge a-b removed; nil if none <=3."
  [adj a b]
  (loop [frontier [a] visited #{a} d 0]
    (if (>= d 3)
      nil
      (let [nxt (vec (distinct
                      (for [x frontier
                            y (get adj x #{})
                            :when (and (not= x b)
                                       (not (and (= x a) (= y b)))
                                       (not (and (= x b) (= y a)))
                                       (not (contains? visited y)))]
                        y)))]
        (if (some #(= % b) nxt)
          (inc d)
          (if (seq nxt)
            (recur nxt (into visited nxt) (inc d))
            nil))))))

(defn- e3-alt-path
  "Find an alternate witness path of length 2-3 between a and b using only
  edges not in unavailable (and not the direct a-b edge); returns path edges."
  [adj unavailable a b]
  (loop [paths [[a]] visited #{a} depth 0]
    (if (>= depth 3)
      nil
      (let [nexts (vec
                   (for [p paths
                         :let [x (peek p)]
                         y (get adj x #{})
                         :when (and (not= y a)
                                    (not (and (= x a) (= y b)))
                                    (not (and (= x b) (= y a)))
                                    (not (contains? visited y))
                                    (not (contains? unavailable (edge-key x y))))]
                     (conj p y)))
            hit (first (filter #(= (peek %) b) nexts))]
        (if hit
          (vec (for [i (range (dec (count hit)))]
                 (edge-key (nth hit i) (nth hit (inc i)))))
          (if (seq nexts)
            (recur nexts (into visited (map peek nexts)) (inc depth))
            nil))))))

(defn- e3-dfs-walk
  [root seen0 out0 adj-order]
  (loop [stack [[root 0]]
         seen (conj seen0 root)
         walk (conj out0 root)]
    (if (empty? stack)
      [seen walk]
      (let [[node idx] (peek stack)
            nbrs (get adj-order node [])]
        (if (< idx (count nbrs))
          (let [ch (nth nbrs idx)
                stack' (conj (pop stack) [node (inc idx)])]
            (if (contains? seen ch)
              (recur stack' seen walk)
              (recur (conj stack' [ch 0])
                     (conj seen ch)
                     (conj walk ch))))
          (let [stack' (pop stack)]
            (if (seq stack')
              (recur stack' seen (conj walk (first (peek stack'))))
              [seen walk])))))))

(defn e3-dataset
  "Build the frozen holon@567f563 single-repository case-study dataset.
  Held-out call edges are inferable (alternate path 2-3), absent from
  relations hints and from the seeded static DFS temporal walk; groups =
  namespaces; hierarchy = namespaces -> vars."
  ([sources] (e3-dataset sources 1))
  ([sources seed]
   (let [paths (vec (sort (keys sources)))
         defs0 (vec (mapcat (fn [p] (parse-defns p (get sources p))) paths))
         defs (loop [ds defs0 seen #{} out []]
                (if (seq ds)
                  (let [d (first ds)]
                    (if (contains? seen (:id d))
                      (recur (rest ds) seen out)
                      (recur (rest ds) (conj seen (:id d)) (conj out d))))
                  out))
         ids (vec (sort-by pr-str (distinct (map :id defs))))
         sym->ns (into {} (for [d defs] [(:id d) (:ns d)]))
         id-set (set ids)
         by-name (reduce (fn [m {:keys [id name]}]
                           (update m name (fnil conj []) id))
                         {} defs)
         directed-calls
         (vec (sort-by (fn [[a b]] [(pr-str a) (pr-str b)])
                       (distinct
                        (for [{:keys [id text]} defs
                              token (re-seq #"[A-Za-z0-9_!?*+\-<>=./]+" text)
                              :let [parts (str/split token #"/")
                                    bare (last parts)]
                              :when (and (seq bare) (seq parts))
                              callee (get by-name bare [])
                              :when (and (contains? id-set callee)
                                         (not= callee id))]
                          [id callee]))))
         calls (vec (sort-by (fn [[a b]] [(pr-str a) (pr-str b)])
                             (distinct (map (fn [[a b]] (edge-key a b))
                                            directed-calls))))
         adj-full (reduce (fn [m [a b]]
                            (-> m (update a (fnil conj #{}) b)
                                  (update b (fnil conj #{}) a)))
                          {} calls)
         target-held (quot (count calls) 5)
         selected
         (loop [es calls held #{} unavailable #{}]
           (if (or (empty? es) (>= (count held) target-held))
             held
             (let [e (first es)]
               (if (contains? unavailable e)
                 (recur (rest es) held unavailable)
                 (if-let [path (e3-alt-path adj-full unavailable
                                               (first e) (second e))]
                   (recur (rest es)
                          (conj held e)
                          (reduce conj (conj unavailable e) path))
                   (recur (rest es) held unavailable))))))
         held (vec (filter selected calls))
         qualifying held
         held-set (set held)
         non-held (vec (remove held-set calls))
         held-directed (vec (filter (fn [[a b]]
                                      (contains? held-set (edge-key a b)))
                                    directed-calls))
         non-held-directed (vec (remove (fn [[a b]]
                                          (contains? held-set (edge-key a b)))
                                        directed-calls))
         callers (reduce (fn [m [a b]] (update m b (fnil inc 0)))
                         {} non-held-directed)
         entries (vec (sort-by pr-str
                               (filter #(zero? (get callers % 0)) ids)))
         adj (reduce (fn [m [a b]]
                       (-> m (update a (fnil conj []) b)
                             (update b (fnil conj []) a)))
                     {} non-held)
         r (rng/make-rng (+ 20261219 (long seed)))
         adj-order
         (reduce (fn [m node]
                   (let [nbrs (vec (sort-by pr-str (distinct (get adj node []))))
                         p (rng/permutation r (count nbrs))
                         sh (mapv #(nth nbrs (aget p %)) (range (count nbrs)))]
                     (assoc m node sh)))
                 {} ids)
         roots (vec (distinct (concat entries (sort-by pr-str ids))))
         walk
         (loop [rs roots seen #{} out []]
           (let [cands (vec (remove seen rs))]
             (if (empty? cands)
               out
               (let [last-node (peek out)
                     root (or (first (filter
                                      (fn [c]
                                        (or (nil? last-node)
                                            (not (contains? held-set
                                                            (edge-key last-node c)))))
                                      cands))
                              (first cands))
                     [seen2 walk2] (e3-dfs-walk root seen out adj-order)]
                 (recur rs seen2 walk2)))))
         non-held-set (set non-held)
         train-counts
         (reduce (fn [m i]
                   (if (< i (dec (count walk)))
                     (let [u (nth walk i) v (nth walk (inc i))]
                       (if (contains? non-held-set (edge-key u v))
                         (update m [u v] (fnil inc 0))
                         m))
                     m))
                 {} (range (count walk)))
         seen-directed (vec (filter (fn [[u v]]
                                      (pos? (get train-counts [u v] 0)))
                                    directed-calls))
         groups
         (reduce (fn [m {:keys [ns id]}]
                   (update m (keyword (str "ns." ns)) (fnil conj []) id))
                 {} defs)
         hierarchy
         (into {} (for [[k members] groups]
                    [(keyword (str "hier." (name k))) members]))
         hints {:relations (mapv (fn [[a b]]
                                   {:a a :b b :weight 1.0 :kind :call})
                                 non-held)
                :groups groups
                :hierarchy hierarchy}
         full-hints {:relations (mapv (fn [[a b]]
                                        {:a a :b b :weight 1.0 :kind :call})
                                      calls)
                     :groups groups
                     :hierarchy hierarchy}
         train-distances (graph-distances ids non-held)
         pr (rng/make-rng 20261219)
         topo-pairs (vec (for [_ (range 2000)]
                           (let [a (nth ids (rng/next-int! pr (count ids)))
                                 b (nth ids (rng/next-int! pr (count ids)))]
                             [a b])))]
     {:experiment "E3"
      :qualification
      "single-repository case study holon@567f563 src/holon/**/*.clj only; no generalization claim"
      :seed seed
      :ids ids
      :sym->ns sym->ns
      :directed-calls directed-calls
      :calls calls
      :qualifying-calls qualifying
      :held held
      :held-directed held-directed
      :non-held non-held
      :hints hints
      :full-hints full-hints
      :groups groups
      :hierarchy hierarchy
      :entries entries
      :walk walk
      :steps (mapv vector walk)
      :train-counts train-counts
      :seen-directed seen-directed
      :train-distances train-distances
      :topo-pairs topo-pairs})))

(defn- e3-top-k-nearest
  "Top-k nearest layout neighbours excluding u, sorted by [hop pr-str id]."
  [hm ids u k]
  (loop [ws ids best []]
    (if (seq ws)
      (let [w (first ws)]
        (if (= w u)
          (recur (rest ws) best)
          (let [entry [(long (get (get hm u) w 0)) (pr-str w) w]
                best' (if (or (< (count best) (long k))
                              (neg? (compare entry (peek best))))
                        (vec (take (long k) (sort (conj best entry))))
                        best)]
            (recur (rest ws) best'))))
      (mapv #(nth % 2) best))))

(defn e3-retrieval-at-10
  "Held-out retrieval@10 by layout proximity: for each directed held call edge
  (u,v), check v in top10 nearest(u) and u in top10 nearest(v); average both."
  [ds layout]
  (let [ids (:ids ds)
        held-directed (:held-directed ds)
        hm (layout-hop-map layout ids)
        needed (set (mapcat identity held-directed))
        top10 (into {} (for [u needed]
                         [u (set (e3-top-k-nearest hm ids u 10))]))]
    (if (seq held-directed)
      (/ (reduce + 0.0
                 (for [[u v] held-directed]
                   (/ (+ (if (contains? (get top10 u #{}) v) 1.0 0.0)
                         (if (contains? (get top10 v #{}) u) 1.0 0.0))
                      2.0)))
         (double (count held-directed)))
      0.0)))

(defn e3-next-function-metrics
  "Next-function spatial-prior metrics: seen directed call transitions ranked
  among all functions != u; zero-shot held call edges ranked among unseen
  candidates C(u) = {w != u : c(u,w)=0}, with training-graph-distance-matched
  subset and analytic uniform chance. Predictor score =
  2*Jaccard(S(u),S(w)) - hop (where off: Jaccard=0)."
  [ds layout where-support]
  (let [ids (:ids ds)
        counts (:train-counts ds)
        tdist (:train-distances ds)
        hm (layout-hop-map layout ids)
        seen-directed (:seen-directed ds)
        held-directed (:held-directed ds)
        needed (set (concat (map first seen-directed)
                            (map first held-directed)))
        ranked
        (into {}
              (for [u needed]
                [u (vec (sort-by
                         (fn [w]
                           (let [hop (long (get (get hm u) w 0))
                                 j (if where-support
                                     (jaccard (get where-support u #{})
                                              (get where-support w #{}))
                                     0.0)]
                             [(- (e2-joint-score hop j)) (pr-str w)]))
                         (remove #{u} ids)))]))
        seen-entries
        (for [[u v] seen-directed]
          (let [r (get ranked u)
                idx (first (keep-indexed (fn [i w] (when (= w v) i)) r))]
            {:rank (if idx (inc (long idx)) (max 1 (count r)))
             :n (max 1 (count r))}))
        zs
        (for [[u v] held-directed]
          (let [ru (get ranked u)
                unseen (vec (filter #(zero? (get counts [u %] 0)) ru))
                idx (first (keep-indexed (fn [i w] (when (= w v) i)) unseen))
                dtrue (get (get tdist u) v)
                dm (get tdist u)
                matched (if (some? dtrue)
                          (vec (filter #(= (long dtrue)
                                           (long (get dm % 0)))
                                       unseen))
                          [])
                midx (first (keep-indexed (fn [i w] (when (= w v) i)) matched))]
            {:all {:rank (if idx (inc (long idx)) (max 1 (count unseen)))
                   :n (max 1 (count unseen))}
             :matched (when (seq matched)
                        {:rank (if midx (inc (long midx)) (max 1 (count matched)))
                         :n (count matched)})}))]
    {:seen (summarize-ranks seen-entries)
     :zero-shot (summarize-ranks (map :all zs))
     :matched (summarize-ranks (map :matched zs))}))

(defn- e3-spearman [xs ys]
  (let [n (count xs)
        rank (fn [vs]
               (let [idx (sort-by #(nth vs %) (range n))
                     ranks (double-array n)]
                 (doseq [r (range n)]
                   (aset ranks (long (nth idx r)) (double r)))
                 (vec ranks)))
        rx (rank xs) ry (rank ys)
        mx (/ (reduce + 0.0 rx) (double n))
        my (/ (reduce + 0.0 ry) (double n))
        num (reduce + 0.0 (map (fn [a b] (* (- a mx) (- b my))) rx ry))
        dx (Math/sqrt (reduce + 0.0 (map #(* (- % mx) (- % mx)) rx)))
        dy (Math/sqrt (reduce + 0.0 (map #(* (- % my) (- % my)) ry)))]
    (if (and (pos? dx) (pos? dy)) (/ num (* dx dy)) 0.0)))

(defn e3-layout-quality
  "Layout quality: namespace purity@5 (mean fraction of 5 nearest neighbours
  sharing namespace) and topographic error = 1 - Spearman rho between layout
  hop and training call-graph distance on ds :topo-pairs."
  [ds layout]
  (let [ids (:ids ds)
        ns-map (:sym->ns ds)
        hm (layout-hop-map layout ids)
        purity
        (/ (reduce + 0.0
                   (for [u ids
                         :let [nsu (get ns-map u)
                               near (e3-top-k-nearest hm ids u 5)]]
                     (/ (double (count (filter #(= nsu (get ns-map %)) near)))
                        (double (max 1 (count near))))))
           (double (max 1 (count ids))))
        pairs (:topo-pairs ds)
        layout-hops (mapv (fn [[a b]] (long (get (get hm a) b 0))) pairs)
        graph-dists (mapv (fn [[a b]] (long (get (get (:train-distances ds) a) b 0))) pairs)
        rho (e3-spearman layout-hops graph-dists)]
    {:namespace-purity-at-5 (double purity)
     :topographic-rho (double rho)
     :topographic-error (double (- 1.0 rho))}))

(def e3-sources [:temporal-only :hints-only :combined :random :scrambled])

(defn- e3-layout-for [ds source seed]
  (let [ids (:ids ds)
        channels {:hints (:hints ds) :temporal-steps (:steps ds)}
        held (:held ds)]
    (case source
      :random (spatial/random-layout ids {:seed (+ 5000 seed)})
      :scrambled (eval-layout ids channels held :scrambled {:seed (+ 3000 seed)})
      (eval-layout ids channels held source {:seed seed}))))

(defn run-e3
  "Run the single-repository E3 case study across seeds 1-5 for all source x
  where arms plus no-info and oracle full-hints controls."
  ([sources] (run-e3 sources {}))
  ([sources _]
   (let [seeds [1 2 3 4 5]
         rows
         (vec
          (for [seed seeds
                :let [ds (e3-dataset sources seed)]
                source e3-sources
                where [:off :p1-k0]
                :let [t0 (System/nanoTime)
                      layout (e3-layout-for ds source seed)
                      ws (when (= where :p1-k0)
                           (where-support layout (:ids ds) [1 0]))
                      ret (e3-retrieval-at-10 ds layout)
                      nm (e3-next-function-metrics ds layout ws)
                      q (e3-layout-quality ds layout)
                      table-bytes (spatial/runtime-table-bytes layout)
                      wall-ms (/ (double (- (System/nanoTime) t0)) 1e6)]]
            {:experiment "E3" :seed seed
             :source (name source) :where (name where)
             :arm (str (name source) "-" (name where))
             :retrieval-at-10 (double ret)
             :seen-mrr (double (get-in nm [:seen :mrr] 0.0))
             :seen-hit3 (double (get-in nm [:seen :hit3] 0.0))
             :seen-top1 (double (get-in nm [:seen :top1] 0.0))
             :zero-shot-mrr (double (get-in nm [:zero-shot :mrr] 0.0))
             :zero-shot-hit3 (double (get-in nm [:zero-shot :hit3] 0.0))
             :zero-shot-top1 (double (get-in nm [:zero-shot :top1] 0.0))
             :zero-shot-chance-mrr (double (get-in nm [:zero-shot :chance-mrr] 0.0))
             :zero-shot-chance-hit3 (double (get-in nm [:zero-shot :chance-hit3] 0.0))
             :matched-mrr (double (get-in nm [:matched :mrr] 0.0))
             :matched-hit3 (double (get-in nm [:matched :hit3] 0.0))
             :matched-top1 (double (get-in nm [:matched :top1] 0.0))
             :matched-chance-mrr (double (get-in nm [:matched :chance-mrr] 0.0))
             :namespace-purity-at-5 (double (:namespace-purity-at-5 q))
             :topographic-error (double (:topographic-error q))
             :n (:n layout) :L (:L layout)
             :occupancy (double (:occupancy layout))
             :collision-displaced (:collision-displaced layout)
             :source-shares (:source-shares layout)
             :runtime-table-bytes table-bytes
             :wall-ms wall-ms
             :heap-used-bytes (heap-used-bytes)}))
         noinfo-rows
         (vec
          (for [seed seeds
                :let [ds (e3-dataset sources seed)
                      t0 (System/nanoTime)
                      layout (spatial/make-layout (:ids ds) {} {})
                      ret (e3-retrieval-at-10 ds layout)
                      nm (e3-next-function-metrics ds layout nil)
                      q (e3-layout-quality ds layout)]]
            {:experiment "E3" :seed seed :source "no-info" :where "off"
             :arm "no-info"
             :retrieval-at-10 (double ret)
             :seen-mrr (double (get-in nm [:seen :mrr] 0.0))
             :seen-hit3 (double (get-in nm [:seen :hit3] 0.0))
             :seen-top1 (double (get-in nm [:seen :top1] 0.0))
             :zero-shot-mrr (double (get-in nm [:zero-shot :mrr] 0.0))
             :zero-shot-hit3 (double (get-in nm [:zero-shot :hit3] 0.0))
             :zero-shot-top1 (double (get-in nm [:zero-shot :top1] 0.0))
             :zero-shot-chance-mrr (double (get-in nm [:zero-shot :chance-mrr] 0.0))
             :zero-shot-chance-hit3 (double (get-in nm [:zero-shot :chance-hit3] 0.0))
             :matched-mrr (double (get-in nm [:matched :mrr] 0.0))
             :matched-hit3 (double (get-in nm [:matched :hit3] 0.0))
             :namespace-purity-at-5 (double (:namespace-purity-at-5 q))
             :topographic-error (double (:topographic-error q))
             :n (:n layout) :L (:L layout)
             :occupancy (double (:occupancy layout))
             :collision-displaced (:collision-displaced layout)
             :runtime-table-bytes (spatial/runtime-table-bytes layout)}))
         ds1 (e3-dataset sources 1)
         oracle-layout (spatial/make-layout (:ids ds1)
                                            {:hints (:full-hints ds1)
                                             :temporal-steps (:steps ds1)}
                                            {})
         oracle-ret (e3-retrieval-at-10 ds1 oracle-layout)
         oracle-nm (e3-next-function-metrics ds1 oracle-layout nil)
         oracle-quality (e3-layout-quality ds1 oracle-layout)
         oracle-row
         {:experiment "E3" :seed 1 :source "oracle-full-hints" :where "off"
          :arm "oracle-full-hints"
          :retrieval-at-10 (double oracle-ret)
          :seen-mrr (double (get-in oracle-nm [:seen :mrr] 0.0))
          :zero-shot-mrr (double (get-in oracle-nm [:zero-shot :mrr] 0.0))
          :zero-shot-hit3 (double (get-in oracle-nm [:zero-shot :hit3] 0.0))
          :matched-mrr (double (get-in oracle-nm [:matched :mrr] 0.0))
          :zero-shot-chance-mrr (double (get-in oracle-nm [:zero-shot :chance-mrr] 0.0))
          :namespace-purity-at-5 (double (:namespace-purity-at-5 oracle-quality))
          :topographic-error (double (:topographic-error oracle-quality))}
         all-rows (vec (concat rows noinfo-rows [oracle-row]))
         seed-mean (fn [arm key]
                     (mapv (fn [s]
                             (let [rs (filter #(and (= arm (:arm %)) (= s (:seed %))) all-rows)]
                               (mean (map key rs))))
                           seeds))
         contrast-pairs
         (for [a ["combined-p1-k0" "hints-only-p1-k0"]
               b ["random-p1-k0" "scrambled-p1-k0" "no-info"]
               metric ["retrieval-at-10" "zero-shot-mrr" "matched-mrr"]
               :let [k (keyword metric)]]
           (let [ci (paired-ci (seed-mean a k) (seed-mean b k))]
             [(keyword (str a "-minus-" b "-" metric)) ci]))
         contrasts (into {} contrast-pairs)
         noinfo-row (first (filter #(= "no-info" (:arm %)) all-rows))
         ceiling-ok (and (>= (double oracle-ret) 0.10)
                         (>= (double (get-in oracle-nm [:zero-shot :mrr])) 0.05))
         chance-ret (/ 10.0 (double (max 1 (dec (count (:ids ds1))))))
         noinfo-ok (and (<= (double (:retrieval-at-10 noinfo-row))
                            (+ chance-ret 0.05))
                        (<= (double (:zero-shot-mrr noinfo-row))
                            (+ (double (get-in oracle-nm [:zero-shot :chance-mrr])) 0.05)))]
     {:experiment "E3"
      :qualification "single-repository case study holon@567f563 src/holon/**/*.clj only; no generalization claim"
      :rows all-rows
      :oracle {:retrieval-at-10 (double oracle-ret)
               :zero-shot-mrr (double (get-in oracle-nm [:zero-shot :mrr]))
               :matched-mrr (double (get-in oracle-nm [:matched :mrr]))
               :thresholds {:retrieval-at-10 0.10 :zero-shot-mrr 0.05}
               :ceiling-ok ceiling-ok}
      :no-info {:retrieval-at-10 (double (:retrieval-at-10 noinfo-row))
                :zero-shot-mrr (double (:zero-shot-mrr noinfo-row))
                :chance-retrieval-at-10 (double chance-ret)
                :chance-zero-shot-mrr (double (get-in oracle-nm [:zero-shot :chance-mrr]))
                :near-chance-ok noinfo-ok}
      :contrasts contrasts
      :ceiling-ok ceiling-ok
      :no-info-ok noinfo-ok})))
