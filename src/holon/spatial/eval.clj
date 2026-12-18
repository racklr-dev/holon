(ns holon.spatial.eval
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

(defn- e1-dataset [seed]
  (let [n 32
        ids (vec (for [i (range n)] (keyword (str "n" i))))
        idx (pair-index ids)
        ring (vec (for [i (range n)]
                    [(nth ids i) (nth ids (mod (inc i) n))]))
        held (vec (keep-indexed (fn [i e] (when (zero? (mod i 4)) e)) ring))
        held-set (set (map (fn [[a b]] (edge-key a b)) held))
        non-held (vec (remove (fn [[a b]]
                                (contains? held-set (edge-key a b)))
                              ring))
        hints {:relations (mapv (fn [[a b]]
                                  {:a a :b b :weight 1.0 :kind :ring})
                                non-held)}
        r (rng/make-rng (+ 1000 seed))
        perm (rng/permutation (rng/make-rng (+ 2000 seed)) n)
        seq-nodes (vec (for [_ (range 180)]
                         (nth ids (aget perm (rng/next-int! r n)))))
        pos (mapv (fn [[a b]] [(get idx a) (get idx b)]) held)
        neg (vec (for [[ia ib] pos
                       k [1 2 3]]
                   [(mod (+ (long ia) (* k 5)) n)
                    (mod (+ (long ib) (* k 7)) n)]))]
    {:ids ids
     :held held
     :hints hints
     :steps (mapv vector seq-nodes)
     :positives pos
     :negatives neg}))

(defn- e1-metrics [layout ids pos neg]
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

(defn e2-graph-family
  "Pre-registered graph families with canonical undirected edges."
  [fam]
  (let [id (fn [i] (keyword (str "t" i)))
        ids (fn [n] (mapv id (range n)))
        r4 (range 4)
        c5 (range 5)]
    (case fam
      :ring
      (let [n 16]
        {:n n :ids (ids n)
         :edges (vec (sort-by (fn [[a b]] [(pr-str a) (pr-str b)])
                              (distinct
                               (for [i (range n)]
                                 (edge-key (id i) (id (mod (inc i) n)))))))})
      :torus
      (let [n 16
            raw (concat
                 (for [r r4 c r4]
                   [(id (+ (* r 4) c))
                    (id (+ (* r 4) (mod (inc c) 4)))])
                 (for [r r4 c r4]
                   [(id (+ (* r 4) c))
                    (id (+ (* (mod (inc r) 4) 4) c))]))]
        {:n n :ids (ids n)
         :edges (vec (sort-by (fn [[a b]] [(pr-str a) (pr-str b)])
                              (distinct (map (fn [[a b]] (edge-key a b)) raw))))})
      :tree
      (let [n 15
            raw (for [i (range 7)
                      child [(inc (* 2 i)) (+ 2 (* 2 i))]]
                  [(id i) (id child)])]
        {:n n :ids (ids n)
         :edges (vec (sort-by (fn [[a b]] [(pr-str a) (pr-str b)])
                              (distinct (map (fn [[a b]] (edge-key a b)) raw))))})
      :clusters
      (let [n 15
            offsets [0 5 10]
            raw (concat
                 (for [off offsets i c5]
                   [(id (+ off i)) (id (+ off (mod (inc i) 5)))])
                 [[(id 0) (id 5)]
                  [(id 5) (id 10)]
                  [(id 0) (id 10)]])]
        {:n n :ids (ids n)
         :edges (vec (sort-by (fn [[a b]] [(pr-str a) (pr-str b)])
                              (distinct (map (fn [[a b]] (edge-key a b)) raw))))}))))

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
  "Corrected E2 dataset: held-out edges removed from relations hints and
  training walk; seeded walks over each connected component of the non-held
  graph plus deterministic coverage paths guarantee every node (thus both
  endpoints of every held-out edge) is visited without traversing held-out
  edges."
  [seed fam]
  (let [{:keys [n ids edges]} (e2-graph-family fam)
        held (vec (keep-indexed (fn [i e] (when (zero? (mod i 5)) e)) edges))
        held-set (set held)
        non-held (vec (remove held-set edges))
        adj (reduce (fn [m [a b]]
                      (-> m (update a (fnil conj []) b)
                            (update b (fnil conj []) a)))
                    {} non-held)
        comps (components ids non-held)
        r (rng/make-rng (+ 4000 seed
                             (* 17 (case fam :ring 0 :torus 1 :tree 2 :clusters 3))))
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
                  ;; coverage repair: visit every remaining node via BFS path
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
        hints {:relations (mapv (fn [[a b]]
                                  {:a a :b b :weight 1.0 :kind :graph})
                                non-held)
               :groups (into {}
                             (for [g (range 4)]
                               [(keyword (str "g" g))
                                (vec (for [i (range n)
                                           :when (= g (mod i 4))]
                                       (nth ids i)))]))}]
    {:experiment "E2"
     :seed seed
     :family fam
     :n n
     :ids ids
     :edges edges
     :held held
     :non-held non-held
     :components (mapv count comps)
     :hints hints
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
   {:name "hints-only-p1-k0" :mode :hints-only :where [1 0]}])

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

(defn run-e2
  ([] (run-e2 {}))
  ([_]
   (let [fams [:ring :torus :tree :clusters]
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
                               lt0 (System/nanoTime)
                               layout (eval-layout
                                       (:ids ds)
                                       {:hints (:hints ds)
                                        :temporal-steps (:steps ds)}
                                       (:held ds) mode {})
                               ws (where-support layout (:ids ds) where)
                               predictor (fn [u]
                                           (e2-predict (:ids ds)
                                                       (:train-counts ds)
                                                       ws u))
                               seen-acc (edge-acc predictor (:seen-edges ds))
                               zero-acc (edge-acc predictor (:zero-edges ds))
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
                                                      (:zero-edges ds))]
                                              [label {:n (count es)
                                                      :acc (edge-acc predictor es)}])))
                               table-bytes (spatial/runtime-table-bytes layout)
                               wall-ms (/ (double (- (System/nanoTime) lt0)) 1e6)]]
                     {:experiment "E2"
                      :seed seed
                      :family (name fam)
                      :arm arm-name
                      :seen-edge-acc (double seen-acc)
                      :zero-shot-edge-acc (double zero-acc)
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
         base (seed-arm-mean "hybrid-only" :zero-shot-edge-acc)
         prim (seed-arm-mean "p1-k0" :zero-shot-edge-acc)
         ci (paired-ci prim base)
         seen-base (seed-arm-mean "hybrid-only" :seen-edge-acc)
         seen-prim (seed-arm-mean "p1-k0" :seen-edge-acc)
         seen-reg (/ (- (reduce + 0.0 seen-base)
                         (reduce + 0.0 seen-prim))
                     (double (count seeds)))
         gates {:primary-zero-shot-beats-hybrid (pos? (double (:lo ci)))
                :seen-edge-regression-le-1pp (<= seen-reg 0.01)}]
     {:experiment "E2"
      :rows rows
      :datasets (vec (for [d datasets]
                       {:seed (:seed d)
                        :family (name (:family d))
                        :wall-ms (:wall-ms d)
                        :max-runtime-table-bytes (:max-runtime-table-bytes d)
                        :peak-heap-used-bytes (:peak-heap-used-bytes d)
                        :exclusion-ok (:exclusion-ok d)}))
      :contrasts {:p1-k0-minus-hybrid-only ci}
      :arm-zero-shot-mean
      (into {}
            (for [{:keys [name]} e2-arms]
              [name (mean (for [r rows :when (= name (:arm r))]
                            (:zero-shot-edge-acc r)))]))
      :arm-seen-mean
      (into {}
            (for [{:keys [name]} e2-arms]
              [name (mean (for [r rows :when (= name (:arm r))]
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

(defn- dfs-walk-from [root adj-order]
  (loop [stack [[root 0]]
         seen #{root}
         walk [root]]
    (if (empty? stack)
      [seen walk]
      (let [[node idx] (peek stack)
            nbrs (get adj-order node [])]
        (if (< idx (count nbrs))
          (let [child (nth nbrs idx)
                stack' (conj (pop stack) [node (inc idx)])]
            (if (contains? seen child)
              (recur stack' seen walk)
              (recur (conj stack' [child 0])
                     (conj seen child)
                     (conj walk child))))
          (let [stack' (pop stack)]
            (if (seq stack')
              (recur stack' seen (conj walk (first (peek stack'))))
              [seen walk])))))))

(defn e3-dataset
  "Build the frozen holon@567f563 single-repository dataset from a
  {relative-path source-text} snapshot map. Ids are namespace-qualified
  defn/defn- symbols; calls are in-snapshot var references; held-out call
  edges are absent from relations hints and from the DFS temporal stream."
  [sources]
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
        id-set (set ids)
        by-name (reduce (fn [m {:keys [id name]}]
                          (update m name (fnil conj []) id))
                        {} defs)
        directed-calls
        (vec (distinct
              (for [{:keys [id text]} defs
                    token (re-seq #"[A-Za-z0-9_!?*+\-<>=./]+" text)
                    :let [parts (str/split token #"/")
                          bare (last parts)]
                    :when (and (seq bare) (seq parts))
                    callee (get by-name bare [])
                    :when (and (contains? id-set callee)
                               (not= callee id))]
                [id callee])))
        calls (vec (sort-by (fn [[a b]] [(pr-str a) (pr-str b)])
                            (distinct (map (fn [[a b]] (edge-key a b))
                                           directed-calls))))
        held (vec (keep-indexed (fn [i e] (when (zero? (mod i 5)) e)) calls))
        held-set (set held)
        non-held (vec (remove held-set calls))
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
        r (rng/make-rng eval-seed)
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
                    [seen2 walk2] (dfs-walk-from root adj-order)]
                (recur (vec (remove seen2 rs)) (into seen seen2) walk2)))))
        groups
        (reduce (fn [m {:keys [ns id]}]
                  (update m (keyword (str "ns." ns)) (fnil conj []) id))
                {} defs)
        hierarchy
        (into {}
              (for [[k members] groups]
                [(keyword (str "hier." (name k))) members]))
        hints {:relations (mapv (fn [[a b]]
                                  {:a a :b b :weight 1.0 :kind :call})
                                non-held)
               :groups groups
               :hierarchy hierarchy}]
    {:experiment "E3"
     :qualification
     "single-repository case study holon@567f563 src/holon/**/*.clj only; no generalization claim"
     :ids ids
     :directed-calls directed-calls
     :calls calls
     :held held
     :non-held non-held
     :hints hints
     :groups groups
     :hierarchy hierarchy
     :entries entries
     :walk walk
     :steps (mapv vector walk)}))
