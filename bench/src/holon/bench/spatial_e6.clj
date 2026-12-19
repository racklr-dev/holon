(ns holon.bench.spatial-e6
  "S1b E6 evaluation: synthetic graph streams with change events, online /
  batch-end / frozen / random-init / no-repulsion / no-hysteresis arms,
  learning-curve metrics, recovery, churn, collapse diagnostics, latency, and
  pre-registered adoption criteria (docs/SPATIAL-DESIGN.md)."
  (:require [clojure.set :as set]
            [dodeca.utils.unsigned :as u]
            [holon.rng :as rng]
            [holon.spatial :as spatial]
            [holon.bench.spatial-eval :as ev]
            [holon.spatial.online :as online]))

(set! *unchecked-math* true)

(def e6-families [:ring32-rewire :torus4x4-new-items
                  :clusters15-rewire :coords24-move])
(def graph-families [:ring32-rewire :torus4x4-new-items :clusters15-rewire])
(def seeds [1 2 3 4 5])
(def candidate-arms ["online" "S1b-2a" "S1b-2b"])
(def arm-configs
  {"online" {}
   "S1b-2a" {:lambda-sleep 0.5 :sleep-interval 250}
   "S1b-2b" {:eta-rep 0.002 :hysteresis-margin 2}})
(def arms ["online" "S1b-2a" "S1b-2b" "batch-end" "frozen-layout"
           "random-init" "no-repulsion" "no-hysteresis"])
(def control-arms ["batch-end" "frozen-layout" "random-init"
                   "no-repulsion" "no-hysteresis"])
(def frozen-deficit-threshold 0.08)
(def checkpoints [100 200 400 600 800 1000 1050 1100 1200 1300 1400
                  1500 1600 1800 2000])
(def negatives-count 96)
(def stream-events 2000)
(def change-event 1000)
(def boot-seed 20261217)
(def boot-reps 10000)

(def ^:private pi 3.141592653589793)
(def ^:private negative-seed-offset 20261219)
(def ^:private walk-seed-offset 7000)

;; --- small helpers -----------------------------------------------------------

(defn- canonical-pair [a b]
  (if (neg? (compare (pr-str a) (pr-str b))) [a b] [b a]))

(defn- pair-pr [p] (pr-str p))

(defn- norm-edges [raw]
  (vec (sort-by pair-pr (distinct (map (fn [[a b]] (canonical-pair a b)) raw)))))

(defn- edge-set [edges] (set (map (fn [[a b]] (canonical-pair a b)) edges)))

(defn- sort-ids [ids] (vec (sort-by pr-str (distinct ids))))

(defn- mean [xs]
  (if (seq xs)
    (/ (reduce + 0.0 (map double xs)) (double (count xs)))
    0.0))

(defn- median [xs]
  (let [sv (vec (sort (map double xs))) n (count sv)]
    (if (zero? n)
      0.0
      (if (odd? n)
        (double (nth sv (quot n 2)))
        (* 0.5 (+ (double (nth sv (dec (quot n 2))))
                  (double (nth sv (quot n 2)))))))))

(defn- relation-hints [edges weight-kind-fn]
  {:relations
   (vec (sort-by (fn [r] [(pr-str (:a r)) (pr-str (:b r))])
                 (for [[a b] edges
                       :let [[w kind] (weight-kind-fn [a b])]
                       :when (and w (pos? (double w)))]
                   {:a a :b b :weight (double w) :kind kind})))})

;; --- graph family construction ----------------------------------------------

(defn- e2-family-parts [fam]
  (let [g (ev/e2-graph-family fam)
        base (norm-edges (:base-edges g))
        red (norm-edges (:redundant-edges g))
        ids (sort-ids (:ids g))
        base-set (set base)
        red-set (set red)]
    {:ids ids :base base :redundant red
     :weight-kind (fn [[a b]]
                    (let [e (canonical-pair a b)]
                      (cond
                        (contains? base-set e) [1.0 (if (= fam :clusters)
                                                      :graph :graph)]
                        (contains? red-set e) [0.5 :graph-redundant]
                        :else nil)))}))

(defn- id-index [id]
  (parse-long (subs (name id) 1)))

(defn- allowed-add-edges
  "Canonical edges from candidate pairs [a b] skipping self-pairs, edges
  already present in existing-set, and duplicates, sorted by pr-str."
  [pairs existing-set]
  (vec (sort-by pair-pr
                (loop [ps pairs seen #{} out []]
                  (if (seq ps)
                    (let [[a b] (first ps)]
                      (if (= a b)
                        (recur (rest ps) seen out)
                        (let [e (canonical-pair a b)]
                          (if (or (contains? existing-set e)
                                  (contains? seen e))
                            (recur (rest ps) seen out)
                            (recur (rest ps) (conj seen e) (conj out e))))))
                    out)))))

(defn- ring32-parts []
  (let [n 32
        ids (sort-ids (map #(keyword (str "n" %)) (range n)))
        idv (vec (map #(keyword (str "n" %)) (range n)))
        first-edges (norm-edges (for [i (range n)]
                                  [(nth idv i) (nth idv (mod (inc i) n))]))
        second-edges (norm-edges (for [i (range n)]
                                   [(nth idv i) (nth idv (mod (+ i 2) n))]))
        g0 (norm-edges (concat first-edges second-edges))
        first-set (set first-edges)
        second-set (set second-edges)
        rewire-indices [0 4 8 12 16 20 24 28]
        removed-old (norm-edges (for [i rewire-indices]
                                  [(nth idv i) (nth idv (mod (inc i) n))]))
        removed-set (set removed-old)
        remaining (set (remove removed-set g0))
        candidates (for [i rewire-indices]
                     [(nth idv i) (nth idv (mod (+ i 5) n))])
        added (allowed-add-edges candidates remaining)
        added-set (set added)
        removed-first-set (set (remove removed-set first-edges))
        weight-kind
        (fn [e]
          (let [e (canonical-pair (first e) (second e))]
            (cond
              (contains? first-set e) [1.0 :ring]
              (contains? second-set e) [0.5 :ring2]
              :else nil)))]
    {:ids ids :g0 g0
     :first-edges first-edges :second-edges second-edges
     :base first-edges :redundant second-edges
     :weight-kind weight-kind
     :change {:type :rewire
              :removed-edges removed-old
              :added-edges added}
     :post-weight-kind
     (fn [e]
       (let [e (canonical-pair (first e) (second e))]
         (cond
           (contains? added-set e) [1.0 :ring-rewired]
           (contains? removed-first-set e) [1.0 :ring]
           (contains? second-set e) [0.5 :ring2]
           :else nil)))}))

(defn- clusters-parts []
  (let [{:keys [ids base redundant]} (e2-family-parts :clusters)
        g0 (norm-edges (concat base redundant))
        rewire-indices [0 3 6 9 12]
        removed (vec (map #(nth base %) rewire-indices))
        removed-set (set removed)
        existing-set (set g0)
        candidates
        (for [[a _b] removed]
          (let [i (id-index a)
                j (mod (+ i 5) 15)]
            [(keyword (str "t" i)) (keyword (str "t" j))]))
        added (allowed-add-edges candidates existing-set)
        added-set (set added)
        kept-base (norm-edges (remove removed-set base))
        kept-base-set (set kept-base)
        base-set (set base)
        red-set (set redundant)
        weight-kind (fn [e]
                      (let [e (canonical-pair (first e) (second e))]
                        (cond
                          (contains? base-set e) [1.0 :graph]
                          (contains? red-set e) [0.5 :graph-redundant]
                          :else nil)))]
    {:ids ids :g0 g0 :base base :redundant redundant
     :weight-kind weight-kind
     :change {:type :rewire :removed-edges removed :added-edges added}
     :post-weight-kind
     (fn [e]
       (let [e (canonical-pair (first e) (second e))]
         (cond
           (contains? added-set e) [1.0 :graph-rewired]
           (contains? kept-base-set e) [1.0 :graph]
           (contains? red-set e) [0.5 :graph-redundant]
           :else nil)))}))

(defn- coords24-parts []
  (let [n 24
        ids (sort-ids (map #(keyword (str "c" %)) (range n)))
        idv (vec (map #(keyword (str "c" %)) (range n)))
        g0 (norm-edges (for [i (range n)]
                         [(nth idv i) (nth idv (mod (inc i) n))]))
        coords (into {}
                     (for [i (range n)]
                       [(nth idv i)
                        (let [ang (/ (* 2.0 pi (double i)) (double n))]
                          [(Math/cos ang) (Math/sin ang) 0.0])]))
        moved-ids (mapv #(nth idv %) [0 3 6 9 12 15 18 21])
        moved (into {}
                    (for [id moved-ids]
                      [id (mapv (fn [x y] (+ (double x) (double y)))
                                (get coords id) [1.0 0.0 0.0])]))
        coords-post (merge coords moved)
        weight-kind (fn [_] [1.0 :graph])]
    {:ids ids :g0 g0 :base g0 :redundant []
     :coords coords :coords-post coords-post
     :weight-kind weight-kind
     :post-weight-kind weight-kind
     :change {:type :move-coords :moved-coords moved
              :removed-edges [] :added-edges []}}))

(defn- torus-parts []
  (let [{:keys [ids base redundant weight-kind]} (e2-family-parts :torus)
        g0 (norm-edges (concat base redundant))
        new-ids (sort-ids (map #(keyword (str "t" %)) (range 16 24)))
        all-ids (sort-ids (concat ids new-ids))
        added-raw
        (mapcat (fn [m]
                  (let [nid (keyword (str "t" (+ 16 (long m))))
                        a (keyword (str "t" (mod (long m) 16)))
                        b (keyword (str "t" (mod (+ (long m) 4) 16)))]
                    [[nid a] [nid b]]))
                (range 8))
        added (norm-edges added-raw)
        g1 (norm-edges (concat g0 added))]
    {:ids all-ids :initial-ids ids :g0 g0 :g1-pre g1 :base base
     :redundant redundant
     :weight-kind weight-kind
     :new-ids new-ids
     :added added
     :change {:type :new-items :new-ids new-ids
              :added-edges added :removed-edges []}
     :post-weight-kind
     (fn [e]
       (let [e (canonical-pair (first e) (second e))]
         (cond
           (contains? (set added) e) [1.0 :new-item]
           :else (weight-kind e))))}))

;; --- seeded component-coverage walks ----------------------------------------

(defn- undirected-adj [ids edges]
  (let [base (into {} (for [id ids] [id []]))
        adj (reduce (fn [m [a b]]
                      (-> m (update a (fnil conj []) b)
                          (update b (fnil conj []) a)))
                    base edges)]
    (into {} (for [[id ns] adj] [id (vec (sort-by pr-str (distinct ns)))]))))

(defn- components-of [ids edges]
  (let [adj (undirected-adj ids edges)]
    (loop [remaining (set ids) out []]
      (if (seq remaining)
        (let [start (first (sort-by pr-str remaining))
              comp (loop [q [start] seen #{start}]
                     (if (seq q)
                       (let [x (first q)
                             nxt (vec (distinct
                                       (for [y (get adj x [])
                                             :when (not (contains? seen y))]
                                         y)))]
                         (recur (into (vec (rest q)) nxt)
                                (into seen nxt)))
                       seen))
              cs (vec (sort-by pr-str comp))]
          (recur (reduce disj remaining cs) (conj out cs)))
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

(defn- dfs-coverage [adj start]
  (let [nbrs0 (vec (sort-by pr-str (get adj start [])))]
    (loop [stack [[start nbrs0]]
           visited #{start}
           out [start]]
      (if (empty? stack)
        (vec out)
        (let [[node nbrs] (peek stack)
              next-node (first (remove visited nbrs))]
          (if next-node
            (let [rest-nbrs (vec (remove #{next-node} nbrs))
                  stack1 (assoc stack (dec (count stack)) [node rest-nbrs])
                  child-nbrs (vec (sort-by pr-str (get adj next-node [])))]
              (recur (conj stack1 [next-node child-nbrs])
                     (conj visited next-node)
                     (conj out next-node)))
            (let [stack0 (pop stack)]
              (if (empty? stack0)
                (vec out)
                (recur stack0 visited (conj out (first (peek stack0))))))))))))

(defn- generate-walk
  "Length `length` token stream: DFS spanning-tree coverage prefix over the
  training graph components (all tokens including new/priority ids visited
  early), then a seeded random walk continuation on the last component.
  Cross-component segment jumps avoid held-edge traversal."
  [ids edges length seed {:keys [start-id held-set]}]
  (let [ids (sort-ids ids)
        adj (undirected-adj ids edges)
        comps (components-of ids edges)
        r (rng/make-rng (long seed))
        comps (if start-id
                (sort-by (fn [c] (if (some #{start-id} c) 0 1)) comps)
                comps)
        prefix
        (loop [cs comps prev-last nil out []]
          (if (seq cs)
            (let [comp (first cs)
                  ;; choose start: explicit start-id first, else avoid a
                  ;; held-edge jump from previous segment
                  cand-starts (sort-by (fn [id] (if (= id start-id) -1 0))
                                       (sort-by pr-str comp))
                  start (or (first (filter (fn [id]
                                             (if prev-last
                                               (not (contains? held-set
                                                               (canonical-pair prev-last id)))
                                               true))
                                           cand-starts))
                            (first cand-starts))
                  seg (dfs-coverage adj start)]
              (recur (rest cs) (peek seg) (into out seg)))
            out))
        prefix (if (> (count prefix) length)
                 (subvec prefix 0 length)
                 prefix)
        cur (peek prefix)
        walk (loop [out prefix steps (- length (count prefix)) cur cur]
               (if (pos? steps)
                 (let [nbrs (vec (get adj cur []))]
                   (if (seq nbrs)
                     (let [nx (nth nbrs (rng/next-int! r (count nbrs)))]
                       (recur (conj out nx) (dec steps) nx))
                     (recur (conj out cur) (dec steps) cur)))
                 out))]
    (vec walk)))

(defn- sample-negatives
  "Target 96 unique seeded random non-edge pairs over initial vocabulary ids
  (G_union vertex set), excluding G_union edges and H; all available non-edge
  pairs when fewer than 96 exist (clusters15 72, torus old G_union 56)."
  [ids g-union held seed]
  (let [ids (sort-ids ids)
        n (count ids)
        gu (edge-set g-union)
        h (edge-set held)
        all-cands
        (vec (sort-by pair-pr
                      (for [i (range n)
                            j (range (inc (long i)) n)
                            :let [p (canonical-pair (nth ids i) (nth ids j))]
                            :when (and (not (contains? gu p))
                                       (not (contains? h p)))]
                        p)))]
    (if (<= (count all-cands) (long negatives-count))
      all-cands
      (let [r (rng/make-rng (+ (long negative-seed-offset) (long seed)))]
        (loop [out [] selected #{}]
          (if (< (count out) (long negatives-count))
            (let [i (rng/next-int! r n)
                  j (rng/next-int! r n)]
              (if (= i j)
                (recur out selected)
                (let [p (canonical-pair (nth ids i) (nth ids j))]
                  (if (or (contains? gu p)
                          (contains? h p)
                          (contains? selected p))
                    (recur out selected)
                    (recur (conj out p) (conj selected p))))))
            (vec (sort-by pair-pr out))))))))

(defn- build-dataset
  [seed family]
  (let [{:keys [ids initial-ids g0 g1-pre base redundant weight-kind
                post-weight-kind change coords coords-post]}
        (case family
          :ring32-rewire (let [p (ring32-parts)]
                           (assoc p :g1-pre (:g0 p)))
          :torus4x4-new-items (torus-parts)
          :clusters15-rewire (let [p (clusters-parts)]
                               (assoc p :g1-pre (:g0 p)))
          :coords24-move (let [p (coords24-parts)]
                           (assoc p :g1-pre (:g0 p))))
        ;; torus builds g1-pre as post graph; normalize naming:
        g0 (norm-edges g0)
        held (let [sorted (vec (sort-by pair-pr g0))]
               (vec (keep-indexed (fn [i e] (when (zero? (mod i 5)) e))
                                  sorted)))
        held-set (edge-set held)
        initial-ids (sort-ids (or initial-ids ids))
        g-union g0
        post-add (:added-edges change)
        post-rem (:removed-edges change)
        g1 (if (= family :torus4x4-new-items)
             (norm-edges (concat g0 post-add))
             (norm-edges (concat (remove (set (norm-edges post-rem)) g0)
                                 post-add)))
        train-pre (vec (remove held-set g0))
        train-post (vec (remove held-set g1))
        hints-pre0 (relation-hints train-pre weight-kind)
        hints-pre (if coords (assoc hints-pre0 :coordinates coords) hints-pre0)
        hints-post0 (relation-hints train-post post-weight-kind)
        hints-post (if coords-post
                     (assoc hints-post0 :coordinates coords-post)
                     hints-post0)
        fam-idx (case family
                  :ring32-rewire 0 :torus4x4-new-items 1
                  :clusters15-rewire 2 :coords24-move 3)
        new-ids (or (:new-ids change) [])
        priority-start (when (seq new-ids) (first (sort-ids new-ids)))
        walk-pre (generate-walk
                  initial-ids train-pre (long (/ stream-events 2))
                  (+ (long walk-seed-offset) (long seed)
                     (* 101 (long fam-idx)))
                  {:held-set held-set})
        walk-post (generate-walk
                   ids train-post (long (/ stream-events 2))
                   (+ (long walk-seed-offset) 50000 (long seed)
                      (* 101 (long fam-idx)))
                   {:held-set held-set :start-id priority-start})
        walk (vec (concat walk-pre walk-post))
        negatives (sample-negatives initial-ids g-union held seed)
        comps-pre (count (components-of initial-ids train-pre))
        comps-post (count (components-of ids train-post))]
    {:experiment "S6"
     :seed (long seed)
     :family family
     :ids (sort-ids ids)
     :initial-ids initial-ids
     :n-max (count ids)
     :L (long (:L (spatial/choose-resolution (count ids))))
     :change-event change-event
     :stream-events stream-events
     :graph0 g0
     :graph1 g1
     :graph-union g-union
     :held held
     :held-set held-set
     :negatives negatives
     :hints-pre hints-pre
     :hints-post hints-post
     :train-edges-pre train-pre
     :train-edges-post train-post
     :walk-pre walk-pre
     :walk-post walk-post
     :walk walk
     :steps-pre (mapv vector walk-pre)
     :steps-post (mapv vector walk-post)
     :steps (mapv vector walk)
     :change change
     :new-ids new-ids
     :connected-pre? (= 1 comps-pre)
     :connected-post? (= 1 comps-post)
     :components-pre comps-pre
     :components-post comps-post}))

(defn e6-dataset [seed family]
  (build-dataset seed family))

;; --- hop distances and metrics ----------------------------------------------

(defn- bfs-dists-index
  ^longs [tbl start-cell]
  (let [cidx (:cell-index tbl)
        nbrs (:neighbors tbl)
        cells ^longs (:cells tbl)
        m (alength cells)
        start (long (get cidx (long start-cell)))
        dist (long-array m -1)
        queue (long-array m)]
    (aset dist start 0)
    (aset queue 0 start)
    (loop [head 0 tail 1]
      (if (< head tail)
        (let [cur (long (aget queue head))
              d (long (aget dist cur))
              ^ints na (get nbrs cur)
              tail2 (loop [k 0 t tail]
                      (if (< k (alength na))
                        (let [nb (long (aget na k))]
                          (if (neg? (aget dist nb))
                            (do (aset dist nb (inc d))
                                (aset queue t nb)
                                (recur (inc k) (inc t)))
                            (recur (inc k) t)))
                        t))]
          (recur (inc head) tail2))
        dist))))

(def ^:private distance-cache (atom {}))

(defn- hop-lookup [addresses L]
  (let [tbl (spatial/resolution-table (long L))
        cidx (:cell-index tbl)
        cells ^longs (:cells tbl)
        by-cell (into {}
                      (for [[id cell] addresses
                            :when (some? cell)]
                        [id (long cell)]))]
    {:L (long L)
     :cells cells
     :cidx cidx
     :by-cell by-cell}))

(defn- dist-row [lookup cell]
  (let [k [(long (:L lookup)) (long cell)]
        cached (get @distance-cache k)]
    (or cached
        (let [row (bfs-dists-index (spatial/resolution-table (:L lookup))
                                   (long cell))]
          (swap! distance-cache assoc k row)
          row))))

(defn- hop-between
  ^long [lookup a b]
  (let [ca (get (:by-cell lookup) a)
        cb (get (:by-cell lookup) b)]
    (if (or (nil? ca) (nil? cb))
      1000000
      (let [ia (long (get (:cidx lookup) (long ca)))
            ib (long (get (:cidx lookup) (long cb)))
            row (dist-row lookup ca)
            d (long (aget ^longs row ib))]
        (if (neg? d) 1000000 d)))))

(defn- score-pair [lookup graph-edges negatives]
  (let [pos-scores (mapv (fn [[a b]] (- (double (hop-between lookup a b))))
                         graph-edges)
        neg-scores (mapv (fn [[a b]] (- (double (hop-between lookup a b))))
                         negatives)
        scores (vec (concat pos-scores neg-scores))
        labels (vec (concat (repeat (count pos-scores) true)
                            (repeat (count neg-scores) false)))]
    {:scores scores :labels labels}))

(defn association-auc
  "Tie-aware mid-rank AUC on current relation graph positives vs fixed
  negatives using negative hop distance between quantized addresses."
  [ids graph-edges negatives addresses L]
  (let [lookup (hop-lookup addresses L)
        _ ids
        {:keys [scores labels]} (score-pair lookup graph-edges negatives)]
    {:auc (double (ev/roc-auc scores labels))
     :n-pos (count graph-edges)
     :n-neg (count negatives)}))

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
      {:n 0 :top1-count 0 :top1 0.0 :mrr 0.0 :hit3 0.0
       :chance-mrr 0.0 :chance-hit3 0.0}
      (let [hits1 (count (filter #(= 1 (long (:rank %))) entries))
            hit3 (count (filter #(<= (long (:rank %)) 3) entries))
            mrr (reduce + 0.0 (map #(/ 1.0 (double (:rank %))) entries))]
        {:n n
         :top1-count hits1
         :top1 (/ (double hits1) (double n))
         :mrr (/ mrr (double n))
         :hit3 (/ (double hit3) (double n))
         :chance-mrr (/ (reduce + 0.0 (map #(harmonic-mean (:n %)) entries))
                        (double n))
         :chance-hit3 (/ (reduce + 0.0
                                 (map #(/ (double (min 3 (long (:n %))))
                                          (double (max 1 (long (:n %)))))
                                      entries))
                         (double n))}))))

(defn- graph-distance-map
  "BFS distances over training graph (held edges removed) for each id."
  [ids edges]
  (let [adj (reduce (fn [m [a b]]
                      (-> m (update a (fnil conj []) b)
                          (update b (fnil conj []) a)))
                    {} edges)]
    (into {}
          (for [s ids]
            [s (loop [q [s] dist {s 0}]
                 (if (empty? q)
                   dist
                   (let [x (first q)
                         d (long (get dist x))
                         nxt (vec (distinct
                                   (for [y (get adj x [])
                                         :when (not (contains? dist y))]
                                     y)))]
                     (recur (into (vec (rest q)) nxt)
                            (reduce (fn [m y] (assoc m y (inc d)))
                                    dist nxt)))))]))))

(defn zero-shot-metrics
  "E2-style zero-shot readout on held-out edges H by ascending hop distance
  (no where-block), tie lexicographic id. Evaluates both directions of each
  held edge; reports MRR/hit@3, analytic chance, and matched-subset metrics
  where candidates have the same training-graph distance from source."
  [ids graph-edges held addresses L]
  (let [ids (sort-ids ids)
        held-set (if (set? held) held (edge-set held))
        lookup (hop-lookup addresses L)
        training-edges (vec (remove #(contains? held-set (canonical-pair (first %) (second %)))
                                    graph-edges))
        tdist (graph-distance-map ids training-edges)
        directed (vec (mapcat (fn [[a b]] [[a b] [b a]]) held-set))
        entries
        (for [[u v] directed
              :when (and (contains? (set ids) u) (contains? (set ids) v))]
          (let [cands (vec (remove #{u} ids))
                rank-by-hop (fn [cs]
                              (vec (sort-by (fn [w]
                                              [(hop-between lookup u w) (pr-str w)])
                                            cs)))
                ranked (rank-by-hop cands)
                rank-of (fn [ranked-v target]
                          (let [idx (first (keep-indexed
                                            (fn [i w] (when (= w target) i))
                                            ranked-v))]
                            (if idx (inc (long idx)) (max 1 (count ranked-v)))))
                r-all {:rank (rank-of ranked v) :n (max 1 (count ranked))}
                du (get (get tdist u) v)
                matched-cands (if (some? du)
                                (vec (filter #(= (long du)
                                                 (long (get (get tdist u) % -1)))
                                             cands))
                                [])
                r-matched (when (seq matched-cands)
                            {:rank (rank-of (rank-by-hop matched-cands) v)
                             :n (count matched-cands)})]
            {:all r-all :matched r-matched}))
        all-sum (summarize-ranks (map :all entries))
        matched-sum (summarize-ranks (map :matched entries))]
    (assoc all-sum
           :matched matched-sum
           :matched-mrr (:mrr matched-sum)
           :matched-hit3 (:hit3 matched-sum)
           :matched-chance-mrr (:chance-mrr matched-sum))))

(defn recovery-events
  "First post-change checkpoint where online AUC on post-change G is within
  0.05 absolute of final batch-end AUC (>= batch - 0.05) and remains there
  through event 2000. Censored at 1000 events after change (>1000)."
  [checkpoint-auc-map batch-final-auc]
  (let [threshold (- (double batch-final-auc) 0.05)
        cps (vec (sort (filter #(> (long %) (long change-event))
                               (keys checkpoint-auc-map))))
        consistent (fn [from-idx]
                     (every? (fn [cp]
                               (>= (double (get checkpoint-auc-map cp 0.0))
                                   threshold))
                             (subvec cps from-idx)))
        found (first (keep-indexed
                      (fn [i cp]
                        (when (consistent i)
                          {:recovered? true
                           :events (- (long cp) (long change-event))
                           :checkpoint (long cp)
                           :threshold threshold
                           :censored? false}))
                      cps))]
    (or found
        {:recovered? false
         :events 1001
         :checkpoint nil
         :threshold threshold
         :censored? true})))

(defn collapse-metrics
  "Mean pairwise cosine over positions and occupied coarse-cell count (P=1)."
  [positions addresses L]
  (let [ids (sort-ids (keys positions))
        n (count ids)
        mean-cos
        (if (< n 2)
          0.0
          (let [[sum cnt]
                (loop [i 0 sum 0.0 cnt 0]
                  (if (< i n)
                    (let [pi (get positions (nth ids i))
                          [s c]
                          (loop [j (inc i) s sum c cnt]
                            (if (< j n)
                              (let [pj (get positions (nth ids j))
                                    d (reduce + 0.0
                                               (map (fn [x y] (* (double x) (double y)))
                                                    pi pj))]
                                (recur (inc j) (+ s d) (inc c)))
                              [s c]))]
                      (recur (inc i) s c))
                    [sum cnt]))]
            (/ sum (double cnt))))
        occ (count (set (for [[_ a] addresses]
                          (long (spatial/cell-parent (long a) 1)))))]
    {:mean-cosine mean-cos
     :occupied-coarse-cells occ
     :n n}))

(defn identity-persistence
  "Fraction of born IDs retained to end."
  [born retained]
  (let [born (set born) retained (set retained)]
    (if (empty? born)
      1.0
      (/ (double (count (set/intersection born retained)))
         (double (count born))))))

;; --- arm setup ---------------------------------------------------------------

(defn- frozen-baseline-layout
  "S1 batch layout on baseline hints + first 100 events (held H excluded from
  all sources). Returns {:positions {id u} :addresses {id cell} :ids [...]}."
  [ds]
  (let [ids (sort-ids (:initial-ids ds))
        steps (vec (take 100 (:steps-pre ds)))
        held-set (:held-set ds)
        idx (into {} (map-indexed (fn [i id] [id i]) ids))
        held-idx (set (keep (fn [[a b]]
                              (when-let [ia (get idx a)]
                                (when-let [ib (get idx b)]
                                  [(min (long ia) (long ib))
                                   (max (long ia) (long ib))])))
                            held-set))
        hsrc0 (spatial/hint-affinities ids (:hints-pre ds))
        hsrc (into {} (for [[k A] hsrc0]
                        [k (spatial/exclude-affinity-pairs A held-idx)]))
        tA (when (seq steps)
             (spatial/exclude-affinity-pairs
              (spatial/temporal-affinity ids steps) held-idx))
        sources (cond-> hsrc tA (assoc :temporal tA))
        comb (spatial/combine-affinities ids sources spatial/source-weights)
        vecs (spatial/spectral-unit-vectors (:A comb))
        positions (into {} (map-indexed (fn [i id] [id (nth vecs i)]) ids))
        layout (spatial/make-layout ids
                                    {:sources sources
                                     :weights spatial/source-weights}
                                    {})
        addresses (into {} (for [id ids]
                             [id (long (spatial/layout-address layout id))]))]
    {:ids ids :positions positions :addresses addresses}))

(defn make-arm-map
  "Create initial map for an arm (online, S1b-2a, S1b-2b, no-repulsion,
  no-hysteresis, random-init, frozen-layout). Batch-end is built from the
  online final state."
  [ds arm seed]
  (let [arm (name arm)
        base {:n-max (:n-max ds)
              :hints (:hints-pre ds)
              :exclude-pairs (:held-set ds)}]
    (case arm
      "online"
      (online/make-map base)
      "S1b-2a"
      (online/make-map (merge base (get arm-configs "S1b-2a")))
      "S1b-2b"
      (online/make-map (merge base (get arm-configs "S1b-2b")))
      "no-repulsion"
      (online/make-map (assoc base :eta-rep 0.0))
      "no-hysteresis"
      (online/make-map (assoc base :hysteresis-margin 0))
      "random-init"
      (online/make-map (assoc base
                              :init :random
                              :initial-ids (:ids ds)))
      "frozen-layout"
      (let [fl (frozen-baseline-layout ds)
            feats (into {}
                        (for [id (:ids fl)]
                          [id {:u (get (:positions fl) id)
                               :addr (get (:addresses fl) id)
                               :k 1 :version 0 :birth-event 0
                               :anchor? (contains? (:coordinates (:hints-pre ds)) id)}]))]
        (online/make-map (assoc base
                                :frozen? true
                                :initial-features feats)))
      (throw (ex-info "unsupported arm for make-arm-map" {:arm arm})))))

;; --- runner ------------------------------------------------------------------

(defn- state-metrics
  [state ds event graph-edges hints-version]
  (let [ids (online/tracked-ids state)
        addresses (online/addresses state)
        L (:L state)
        negatives (:negatives ds)
        auc (association-auc ids graph-edges negatives addresses L)
        zs (zero-shot-metrics ids graph-edges (:held-set ds) addresses L)
        pos (into {} (for [id ids] [id (:u (online/feature-state state id))]))
        coll (collapse-metrics pos addresses L)
        cp (online/snapshot state)]
    {:arm nil
     :family (:family ds)
     :seed (:seed ds)
     :checkpoint (long event)
     :hints-version hints-version
     :consolidations (long (:consolidations cp))
     :auc (double (:auc auc))
     :n-pos (:n-pos auc)
     :n-neg (:n-neg auc)
     :zero-shot-mrr (double (:mrr zs))
     :zero-shot-hit3 (double (:hit3 zs))
     :zero-shot-matched-mrr (double (:matched-mrr zs))
     :zero-shot-chance-mrr (double (:chance-mrr zs))
     :zero-shot-chance-hit3 (double (:chance-hit3 zs))
     :identity-persistence (double (identity-persistence (:ids ds) ids))
     :churn-per-1000 (double (online/churn-per-1000 state))
     :address-persistence (double (online/address-persistence state))
     :mean-pairwise-cosine (double (:mean-cosine coll))
     :occupied-coarse-cells (long (:occupied-coarse-cells coll))
     :address-epoch (long (:address-epoch cp))
     :stream-event-count (long (:stream-event-count cp))
     :address-change-count (long (:address-change-count cp))}))

(defn- batch-end-row
  [ds seed layout event]
  (let [ids (:ids layout)
        addresses (:addresses layout)
        positions (:positions layout)
        L (:L ds)
        graph-edges (if (> (long event) (long change-event))
                      (:graph1 ds) (:graph0 ds))
        auc (association-auc ids graph-edges (:negatives ds) addresses L)
        zs (zero-shot-metrics ids graph-edges (:held-set ds) addresses L)
        coll (collapse-metrics positions addresses L)]
    {:arm "batch-end"
     :family (:family ds)
     :seed (:seed ds)
     :checkpoint (long event)
     :hints-version (if (> (long event) (long change-event)) :post :pre)
     :consolidations 0
     :auc (double (:auc auc))
     :n-pos (:n-pos auc) :n-neg (:n-neg auc)
     :zero-shot-mrr (double (:mrr zs))
     :zero-shot-hit3 (double (:hit3 zs))
     :zero-shot-matched-mrr (double (:matched-mrr zs))
     :zero-shot-chance-mrr (double (:chance-mrr zs))
     :zero-shot-chance-hit3 (double (:chance-hit3 zs))
     :identity-persistence 1.0
     :churn-per-1000 0.0
     :address-persistence 1.0
     :mean-pairwise-cosine (double (:mean-cosine coll))
     :occupied-coarse-cells (long (:occupied-coarse-cells coll))
     :address-epoch 0 :stream-event-count (long event)
     :address-change-count 0}))

(defn run-dataset-arm
  "Run one arm on a dataset with checkpoint/change/sleep ordering. For
  batch-end use opts :online-final-state (or run-e6); online-final-state is
  the online arm final state used to build the end-of-stream batch layout."
  ([ds arm seed] (run-dataset-arm ds arm seed {}))
  ([ds arm seed opts]
   (let [arm (name arm)
         events (long (or (:events opts) (:stream-events ds)))
         cps (vec (or (:checkpoints opts)
                      (filterv #(<= (long %) events) checkpoints)))
         cp-set (set cps)
         walk (:walk ds)
         initial-state (cond
                         (= arm "batch-end")
                         (or (:online-final-state opts)
                             (throw (ex-info "batch-end requires :online-final-state" {})))
                         :else (make-arm-map ds arm seed))
         frozen? (:frozen? (online/snapshot initial-state))
         state0 initial-state]
     (loop [event 1
            state state0
            rows []
            change-applied? 0]
       (if (<= event events)
         (let [active (nth walk (dec event))
               state1 (online/step state [active])
               ;; event 1000 pre-change checkpoint, then change + sleep
               [state2 rows2 change2]
               (if (= event (long change-event))
                 (let [rows-pre (if (contains? cp-set event)
                                  (conj rows
                                        (assoc (state-metrics
                                                state1 ds event
                                                (:graph0 ds) :pre)
                                               :arm arm))
                                  rows)
                       hints-version (:hints-version
                                      (first (filter #(= event (:checkpoint %))
                                                     rows-pre)))]
                   (if (or (= arm "batch-end")) ; not used here
                     [state1 rows-pre change-applied?]
                     (let [state-c (online/change-hints state1 (:hints-post ds))
                           sleep-now? (and (not frozen?)
                                           (online/sleep-scheduled?
                                            event false (:sleep-interval state1)))
                           state-s (if sleep-now?
                                     (online/consolidate state-c)
                                     state-c)]
                       [state-s rows-pre 1])))
                 (let [sleep-now? (and (not frozen?)
                                       (online/sleep-scheduled?
                                        event false (:sleep-interval state1)))
                       state-s (if sleep-now?
                                 (online/consolidate state1)
                                 state1)
                       rows2 (if (contains? cp-set event)
                               (let [graph-edges (if (< event 1000)
                                                   (:graph0 ds)
                                                   (:graph1 ds))
                                     hv (if (> event 1000) :post :pre)]
                                 (conj rows
                                       (assoc (state-metrics
                                               state-s ds event graph-edges hv)
                                              :arm arm)))
                               rows)]
                   [state-s rows2 change-applied?]))]
           (recur (inc event) state2 rows2 change2))
         (let [state-final state
               graph-final (if (>= event 1000) (:graph1 ds) (:graph0 ds))
               hv-final (if (and change-applied? (pos? (long change-applied?)))
                          :post :pre)
               final-row (assoc (state-metrics state-final ds events
                                               graph-final hv-final)
                                :arm arm)
               _ (when (= arm "batch-end")
                   nil)]
           {:family (:family ds)
            :seed (:seed ds)
            :arm arm
            :events-run events
            :change-applied-after-1000? (long change-applied?)
            :rows rows
            :final-row final-row
            :final-state state-final}))))))

;; --- latency -----------------------------------------------------------------

(defn- quantile [xs p]
  (let [sv (vec (sort (map double xs))) n (count sv)]
    (if (pos? n)
      (double (nth sv (max 0 (min (dec n)
                                  (long (Math/floor (* (double p) (dec n))))))))
      0.0)))

(defn measure-latency
  "Measure singleton E6 stream step latency (target <=0.1 ms mean/median),
  sleep sweep separately, and a separate k=16 active-set stress row (not
  gated by 0.1 ms; O(n) memory only)."
  ([ds] (measure-latency ds {}))
  ([ds opts]
   (let [steps (long (or (:steps opts) 300))
         warmup (long (or (:warmup opts) 100))
         walk (:walk ds)
         nwalk (count walk)
         tokens (fn [i] (nth walk (mod (long i) nwalk)))
         m0 (make-arm-map ds "online" 1)
         mw (reduce (fn [s i] (online/step s [(tokens i)]))
                    m0 (range warmup))
         times (double-array steps)
         mend
         (loop [s mw i 0]
           (if (< i steps)
             (let [tok (tokens (+ warmup i))
                   t0 (System/nanoTime)
                   s1 (online/step s [tok])
                   dt (/ (double (- (System/nanoTime) t0)) 1e6)]
               (aset times i dt)
               (recur s1 (inc i)))
             s))
         tvec (vec (map #(aget times %) (range steps)))
         mean-ms (mean tvec)
         median-ms (median tvec)
         p99-ms (quantile tvec 0.99)
         ;; sleep sweep timing (two consolidations on separate state)
         [sleep-count sleep-total-ms]
         (loop [i 0 s mend total 0.0]
           (if (< i 2)
             (let [t0 (System/nanoTime)
                   s1 (online/consolidate s)
                   dt (/ (double (- (System/nanoTime) t0)) 1e6)]
               (recur (inc i) s1 (+ total dt)))
             [2 total]))
         sleep-mean-ms (/ sleep-total-ms (double (max 1 sleep-count)))
         amortized (+ mean-ms (/ sleep-mean-ms
                                (double (:sleep-interval mend 500))))
         ;; k=16 active-set stress row
         ids16 (vec (take 16 (:ids ds)))
         sm0 (online/make-map {:n-max (:n-max ds)
                               :hints (:hints-pre ds)})
         smw (reduce (fn [s _] (online/step s ids16)) sm0 (range 8))
         before (online/snapshot smw)
         t0 (System/nanoTime)
         sm1 (online/step smw ids16)
         stress-ms (/ (double (- (System/nanoTime) t0)) 1e6)
         after (online/snapshot sm1)
         pair-updates (- (long (:pair-event-count after))
                         (long (:pair-event-count before)))]
     {:singleton {:mean-ms mean-ms :median-ms median-ms :p99-ms p99-ms
                  :steps steps :warmup warmup}
      :sleep {:count sleep-count :total-ms sleep-total-ms
              :mean-ms sleep-mean-ms :amortized-ms amortized}
      :stress-k16 {:runtime-ms stress-ms
                   :pair-updates pair-updates
                   :repulsion-samples online/repulsion-samples
                   :active-k 16
                   :n (count (:features after))}
      :memory {:n-max (:n-max ds)
               :checked "O(n): positions/k/addrs/versions/birth/anchors + capped 8n affinity; no M^2 hop table"}})))

;; --- adoption criteria -------------------------------------------------------

(defn- graph-family? [fam]
  (contains? (set graph-families) fam))

(defn- rows-at-end [rows]
  (filterv #(and (= 2000 (long (:checkpoint %)))
                 (= "batch-end" "batch-end"))
           rows))

(defn adoption-criteria
  "Evaluate pre-registered adoption criteria from E6 rows. Graph families
  drive (a)-(e) with coords24 reported separately. Returns detailed gates
  map with :all-gates and :adopt?."
  [rows]
  (let [end-rows (filterv #(= 2000 (long (:checkpoint %))) rows)
        gf graph-families
        get-rows (fn [arm fam]
                   (filterv #(and (= arm (:arm %))
                                  (= fam (:family %))
                                  (= 2000 (long (:checkpoint %))))
                            end-rows))
        get-mean (fn [arm fam field]
                   (mean (map field (get-rows arm fam))))
        paired-diffs (fn [field arm-a arm-b]
                       (vec (for [fam gf seed seeds]
                              (- (double (get-mean arm-a fam field))
                                 (double (get-mean arm-b fam field))))))
        paired-diffs-seed (fn [field arm-a arm-b]
                            (vec
                             (for [fam gf seed seeds
                                   :let [ra (first (filter #(and (= arm-a (:arm %))
                                                                 (= fam (:family %))
                                                                 (= seed (:seed %)))
                                                           end-rows))
                                         rb (first (filter #(and (= arm-b (:arm %))
                                                                 (= fam (:family %))
                                                                 (= seed (:seed %)))
                                                           end-rows))]
                                   :when (and ra rb)]
                               (- (double (field ra)) (double (field rb))))))
        auc-boot (let [diffs (paired-diffs-seed :auc "online" "batch-end")
                       z (vec (repeat (count diffs) 0.0))]
                   (ev/paired-ci diffs z))
        mrr-boot (let [diffs (paired-diffs-seed :zero-shot-mrr "online" "batch-end")
                       z (vec (repeat (count diffs) 0.0))]
                   (ev/paired-ci diffs z))
        a-pass (and (> (double (:lo auc-boot)) -0.02)
                    (> (double (:lo mrr-boot)) -0.02))
        online-recovery-rows
        (vec (for [fam gf seed seeds]
               (first (filter #(and (= "online" (:arm %))
                                    (= fam (:family %))
                                    (= seed (:seed %))
                                    (= 2000 (long (:checkpoint %))))
                              end-rows))))
        rec-vals (vec (keep :recovery-events online-recovery-rows))
        rec-censored (filter :recovery-censored? online-recovery-rows)
        rec-all (and (= (count online-recovery-rows) (count rec-vals))
                     (every? #(<= (long (:recovery-events %)) 500)
                             online-recovery-rows))
        rec-med (if (seq rec-vals) (median rec-vals) 1001.0)
        frozen-censored-rows
        (vec (for [fam e6-families seed seeds]
               (first (filter #(and (= "frozen-layout" (:arm %))
                                    (= fam (:family %))
                                    (= seed (:seed %))
                                    (= 2000 (long (:checkpoint %))))
                              end-rows))))
        fam-censored? (fn [fam]
                        (let [rs (filter #(= fam (:family %)) frozen-censored-rows)]
                          (and (seq rs)
                               (every? (fn [r]
                                         (or (:recovery-censored? r)
                                             (> (long (or (:recovery-events r) 1001))
                                                1000)))
                                       rs))))
        censored-fams (vec (filter fam-censored? e6-families))
        b-pass (and rec-all
                    (empty? rec-censored)
                    (<= (double rec-med) 500.0)
                    (>= (count censored-fams) 3))
        churn-by-fam (into {} (for [fam gf]
                                [fam (get-mean "online" fam :churn-per-1000)]))
        nhy-by-fam (into {} (for [fam gf]
                              [fam (get-mean "no-hysteresis" fam :churn-per-1000)]))
        mean-pers (mean (for [fam gf seed seeds
                              :let [r (first (filter #(and (= "online" (:arm %))
                                                           (= fam (:family %))
                                                           (= seed (:seed %))
                                                           (= 2000 (long (:checkpoint %))))
                                                     end-rows))]
                              :when r]
                          (:address-persistence r)))
        churn-bounded (every? #(<= (double (get churn-by-fam %)) 100.0) gf)
        pers-ok (>= (double mean-pers) 0.99)
        hyst-sep (every? (fn [fam]
                           (>= (double (get nhy-by-fam fam))
                               (* 2.0 (double (get churn-by-fam fam)))))
                         gf)
        hyst-unsupported (not hyst-sep)
        c-pass (and churn-bounded pers-ok hyst-sep)
        online-cos (mean (for [fam gf seed seeds
                               :let [r (first (filter #(and (= "online" (:arm %))
                                                            (= fam (:family %))
                                                            (= seed (:seed %))
                                                            (= 2000 (long (:checkpoint %))))
                                                      end-rows))]
                               :when r]
                           (:mean-pairwise-cosine r)))
        norep-cos (mean (for [fam gf seed seeds
                              :let [r (first (filter #(and (= "no-repulsion" (:arm %))
                                                           (= fam (:family %))
                                                           (= seed (:seed %))
                                                           (= 2000 (long (:checkpoint %))))
                                                     end-rows))]
                              :when r]
                          (:mean-pairwise-cosine r)))
        online-occ (mean (for [fam gf seed seeds
                               :let [r (first (filter #(and (= "online" (:arm %))
                                                            (= fam (:family %))
                                                            (= seed (:seed %))
                                                            (= 2000 (long (:checkpoint %))))
                                                      end-rows))]
                               :when r]
                           (:occupied-coarse-cells r)))
        norep-occ (mean (for [fam gf seed seeds
                              :let [r (first (filter #(and (= "no-repulsion" (:arm %))
                                                           (= fam (:family %))
                                                           (= seed (:seed %))
                                                           (= 2000 (long (:checkpoint %))))
                                                     end-rows))]
                              :when r]
                          (:occupied-coarse-cells r)))
        d-pass (and (>= (double norep-cos) (+ (double online-cos) 0.20))
                    (<= (double norep-occ) (* 0.5 (double online-occ))))
        arms-present (every? (fn [arm]
                               (some #(= arm (:arm %)) end-rows))
                             arms)
        e-pass (boolean arms-present)
        gates {:a {:passed? (boolean a-pass)
                   :auc-ci auc-boot :mrr-ci mrr-boot
                   :threshold -0.02}
               :b {:passed? (boolean b-pass)
                   :online-all-le500? (boolean rec-all)
                   :online-censored-count (count rec-censored)
                   :online-recovery-median (double rec-med)
                   :frozen-censored-families censored-fams
                   :frozen-censored-family-count (count censored-fams)}
               :c {:passed? (boolean c-pass)
                   :online-churn-by-family churn-by-fam
                   :no-hysteresis-churn-by-family nhy-by-fam
                   :mean-address-persistence (double mean-pers)
                   :churn-bounded? (boolean churn-bounded)
                   :persistence-ok? (boolean pers-ok)
                   :hysteresis-separated? (boolean hyst-sep)
                   :hysteresis-benefit-unsupported? (boolean hyst-unsupported)}
               :d {:passed? (boolean d-pass)
                   :online-mean-cosine (double online-cos)
                   :no-repulsion-mean-cosine (double norep-cos)
                   :online-occupied (double online-occ)
                   :no-repulsion-occupied (double norep-occ)}
               :e {:passed? e-pass :all-arms-reported? (boolean arms-present)}}
        all-gates (every? true? (map :passed? (vals gates)))]
    (assoc gates :all-gates all-gates :adopt? all-gates)))

;; --- full run ----------------------------------------------------------------

(defn- attach-recovery
  [rows ds batch-final-auc]
  (let [rec-arms (into ["frozen-layout"] candidate-arms)
        curve (fn [arm]
                (into {}
                      (for [r rows
                            :when (and (= arm (:arm r))
                                       (= (:seed r) (:seed ds))
                                       (= (:family r) (:family ds))
                                       (> (long (:checkpoint r)) 1000))]
                        [(long (:checkpoint r)) (double (:auc r))])))
        recs (into {} (for [arm rec-arms]
                        [arm (recovery-events (curve arm) batch-final-auc)]))]
    (mapv (fn [r]
            (if (and (= 2000 (long (:checkpoint r)))
                     (contains? recs (:arm r))
                     (= (:seed r) (:seed ds))
                     (= (:family r) (:family ds)))
              (let [rec (get recs (:arm r))]
                (assoc r :recovery-events (:events rec)
                         :recovery-censored? (:censored? rec)))
              r))
          rows)))

(defn- arm-end-row
  [end-rows arm fam seed]
  (first (filter #(and (= arm (:arm %))
                       (= fam (:family %))
                       (= seed (:seed %)))
                 end-rows)))

(defn adoption-criteria-for-arm
  "Evaluate pre-registered S1b-2 adoption criteria for one candidate online
  rule arm (online, S1b-2a, or S1b-2b). Graph families drive (a)-(e) with
  coords24 reported separately. Criterion (d) is cosine-separation only;
  occupied coarse cells are diagnostic only."
  [rows candidate]
  (let [end-rows (filterv #(= 2000 (long (:checkpoint %))) rows)
        gf graph-families
        get-rows (fn [arm fam]
                   (filterv #(and (= arm (:arm %))
                                  (= fam (:family %))
                                  (= 2000 (long (:checkpoint %))))
                            end-rows))
        get-mean (fn [arm fam field]
                   (mean (map field (get-rows arm fam))))
        paired-diffs-seed (fn [field arm-a arm-b]
                            (vec
                             (for [fam gf seed seeds
                                   :let [ra (arm-end-row end-rows arm-a fam seed)
                                         rb (arm-end-row end-rows arm-b fam seed)]
                                   :when (and ra rb)]
                               (- (double (field ra)) (double (field rb))))))
        auc-boot (let [diffs (paired-diffs-seed :auc candidate "batch-end")
                       z (vec (repeat (count diffs) 0.0))]
                   (ev/paired-ci diffs z))
        mrr-boot (let [diffs (paired-diffs-seed :zero-shot-mrr candidate "batch-end")
                       z (vec (repeat (count diffs) 0.0))]
                   (ev/paired-ci diffs z))
        a-pass (and (> (double (:lo auc-boot)) -0.02)
                    (> (double (:lo mrr-boot)) -0.02))
        candidate-recovery-rows
        (vec (for [fam gf seed seeds]
               (arm-end-row end-rows candidate fam seed)))
        rec-vals (vec (keep :recovery-events candidate-recovery-rows))
        rec-censored (filter :recovery-censored? candidate-recovery-rows)
        rec-all (and (= (count candidate-recovery-rows) (count rec-vals))
                     (every? #(<= (long (:recovery-events %)) 500)
                             candidate-recovery-rows))
        rec-med (if (seq rec-vals) (median rec-vals) 1001.0)
        frozen-censored-rows
        (vec (for [fam e6-families seed seeds]
               (arm-end-row end-rows "frozen-layout" fam seed)))
        fam-censored? (fn [fam]
                        (let [rs (filter #(= fam (:family %)) frozen-censored-rows)]
                          (and (seq rs)
                               (every? (fn [r]
                                         (or (:recovery-censored? r)
                                             (> (long (or (:recovery-events r) 1001))
                                                1000)))
                                       rs))))
        censored-fams (vec (filter fam-censored? e6-families))
        b-pass (and rec-all
                    (empty? rec-censored)
                    (<= (double rec-med) 500.0)
                    (>= (count censored-fams) 3))
        churn-by-fam (into {} (for [fam gf]
                                [fam (get-mean candidate fam :churn-per-1000)]))
        nhy-by-fam (into {} (for [fam gf]
                              [fam (get-mean "no-hysteresis" fam :churn-per-1000)]))
        mean-pers (mean (for [fam gf seed seeds
                              :let [r (arm-end-row end-rows candidate fam seed)]
                              :when r]
                          (:address-persistence r)))
        churn-bounded (every? #(<= (double (get churn-by-fam %)) 100.0) gf)
        pers-ok (>= (double mean-pers) 0.99)
        hyst-sep (every? (fn [fam]
                           (>= (double (get nhy-by-fam fam))
                               (* 2.0 (double (get churn-by-fam fam)))))
                         gf)
        hyst-unsupported (not hyst-sep)
        c-pass (and churn-bounded pers-ok hyst-sep)
        online-cos (mean (for [fam gf seed seeds
                               :let [r (arm-end-row end-rows candidate fam seed)]
                               :when r]
                           (:mean-pairwise-cosine r)))
        norep-cos (mean (for [fam gf seed seeds
                              :let [r (arm-end-row end-rows "no-repulsion" fam seed)]
                              :when r]
                          (:mean-pairwise-cosine r)))
        online-occ (mean (for [fam gf seed seeds
                               :let [r (arm-end-row end-rows candidate fam seed)]
                               :when r]
                           (:occupied-coarse-cells r)))
        norep-occ (mean (for [fam gf seed seeds
                              :let [r (arm-end-row end-rows "no-repulsion" fam seed)]
                              :when r]
                          (:occupied-coarse-cells r)))
        cosine-sep (- (double norep-cos) (double online-cos))
        d-pass (>= cosine-sep 0.20)
        arms-present (every? (fn [arm]
                               (some #(= arm (:arm %)) end-rows))
                             arms)
        e-pass (boolean arms-present)
        gates {:candidate candidate
               :a {:passed? (boolean a-pass)
                   :auc-ci auc-boot :mrr-ci mrr-boot
                   :threshold -0.02}
               :b {:passed? (boolean b-pass)
                   :online-all-le500? (boolean rec-all)
                   :online-censored-count (count rec-censored)
                   :online-recovery-median (double rec-med)
                   :frozen-censored-families censored-fams
                   :frozen-censored-family-count (count censored-fams)}
               :c {:passed? (boolean c-pass)
                   :online-churn-by-family churn-by-fam
                   :no-hysteresis-churn-by-family nhy-by-fam
                   :mean-address-persistence (double mean-pers)
                   :churn-bounded? (boolean churn-bounded)
                   :persistence-ok? (boolean pers-ok)
                   :hysteresis-separated? (boolean hyst-sep)
                   :hysteresis-benefit-unsupported? (boolean hyst-unsupported)}
               :d {:passed? (boolean d-pass)
                   :cosine-passed? (boolean d-pass)
                   :cosine-separation (double cosine-sep)
                   :cosine-threshold-delta 0.20
                   :online-mean-cosine (double online-cos)
                   :no-repulsion-mean-cosine (double norep-cos)
                   :online-occupied (double online-occ)
                   :no-repulsion-occupied (double norep-occ)
                   :occupancy-diagnostic
                   {:online-occupied (double online-occ)
                    :no-repulsion-occupied (double norep-occ)
                    :gate? false}}
               :e {:passed? e-pass :all-arms-reported? (boolean arms-present)}}
        all-gates (every? true? (map :passed? (vals (select-keys gates [:a :b :c :d :e]))))]
    (assoc gates :all-gates (boolean all-gates) :adopt? (boolean all-gates))))

(defn adoption-criteria
  "Evaluate S1b-2 adoption criteria for every candidate arm present in rows.
  Top-level :a..:e keep the online arm's gates for continuity; per-candidate
  gates are in :candidates; :adopt? is true when any candidate passes all
  gates."
  [rows]
  (let [end-rows (filterv #(= 2000 (long (:checkpoint %))) rows)
        present (filterv (fn [arm]
                           (some #(= arm (:arm %)) end-rows))
                         candidate-arms)
        candidates (if (seq present) present ["online"])
        by (into {} (for [arm candidates]
                      [arm (adoption-criteria-for-arm rows arm)]))
        adopted (vec (filter #(get-in by [% :adopt?]) candidates))]
    (assoc (or (get by "online") (get by (first candidates)))
           :candidate-arms candidates
           :candidates by
           :adopted-arms adopted
           :adopt? (boolean (seq adopted))
           :all-gates (boolean (seq adopted)))))

;; --- frozen-deficit preflight stop rule -------------------------------------

(defn frozen-deficit-check
  "S1b-2 harness stop rule: on every graph-family/seed entry,
  batch-end end-of-stream post-change AUC - frozen-layout end-of-stream AUC
  must be >= 0.08."
  [entries]
  (let [rows (vec entries)
        details (mapv (fn [{:keys [family seed batch-auc frozen-auc]}]
                        (let [deficit (- (double batch-auc) (double frozen-auc))]
                          {:family family :seed seed
                           :batch-end-auc (double batch-auc)
                           :frozen-layout-auc (double frozen-auc)
                           :deficit deficit
                           :passed? (>= deficit (double frozen-deficit-threshold))}))
                      rows)
        failures (vec (remove :passed? details))
        deficits (into {}
                       (for [fam (distinct (map :family details))]
                         [fam (into {} (for [d details :when (= fam (:family d))]
                                         [(:seed d) d]))]))]
    {:threshold frozen-deficit-threshold
     :entries details
     :deficits deficits
     :failures failures
     :pass? (boolean (and (seq details) (empty? failures)))}))

(defn assert-frozen-deficit!
  "Throw before recovery scoring/reporting when any graph-family/seed frozen
  deficit is below 0.08."
  [entries]
  (let [res (frozen-deficit-check entries)]
    (when-not (:pass? res)
      (throw (ex-info
              "E6 frozen-layout end-of-stream AUC deficit below 0.08; stopping before recovery scoring/reporting"
              {:frozen-deficit res})))
    res))

(defn frozen-deficit-entry
  "Compute batch-end and frozen-layout end-of-stream post-change AUC for one
  seed/family dataset (used by the pre-rerun harness test)."
  [seed family]
  (let [ds (e6-dataset seed family)
        online-res (run-dataset-arm ds "online" seed {:events stream-events})
        batch-layout (online/batch-layout (:final-state online-res)
                                          {:include-coordinates? true})
        batch-row (batch-end-row ds seed batch-layout stream-events)
        frozen-res (run-dataset-arm ds "frozen-layout" seed
                                    {:events stream-events})
        frozen-auc (double (:auc (:final-row frozen-res)))]
    {:family family :seed seed
     :batch-auc (double (:auc batch-row))
     :frozen-auc frozen-auc}))

;; --- full run ----------------------------------------------------------------

(defn run-e6
  "Run full E6 over seeds/families/arms with checkpoints and return rows,
  candidate adoption criteria, preflight frozen-deficit check, latency, and
  per-family summaries."
  ([] (run-e6 {}))
  ([opts]
   (let [seeds* (vec (or (:seeds opts) seeds))
         fams* (vec (or (:families opts) e6-families))
         events (long (or (:events opts) stream-events))
         arms* (mapv name (or (:arms opts) arms))
         preflight-data
         (vec (for [seed seeds* fam fams*]
                (let [ds (e6-dataset seed fam)
                      online-res (run-dataset-arm ds "online" seed
                                                  {:events events})
                      online-final-state (:final-state online-res)
                      batch-layout (online/batch-layout
                                    online-final-state
                                    {:include-coordinates? true})
                      batch-row (batch-end-row ds seed batch-layout events)
                      frozen-res (run-dataset-arm ds "frozen-layout" seed
                                                  {:events events})]
                  {:dataset ds
                   :online-res online-res
                   :online-final-state online-final-state
                   :batch-layout batch-layout
                   :batch-row batch-row
                   :frozen-res frozen-res
                   :frozen-final-row (:final-row frozen-res)})))
         preflight-entries
         (vec (for [d preflight-data
                    :let [ds (:dataset d)]
                    :when (graph-family? (:family ds))]
                {:family (:family ds)
                 :seed (:seed ds)
                 :batch-auc (double (:auc (:batch-row d)))
                 :frozen-auc (double (:auc (:frozen-final-row d)))}))
         preflight (assert-frozen-deficit! preflight-entries)
         datasets
         (vec
          (for [{:keys [dataset online-res batch-layout batch-row frozen-res]}
                preflight-data
                :let [ds dataset
                      seed (:seed ds)
                      extra-results
                      (into {}
                            (for [arm arms*
                                  :when (not (contains? #{"online" "batch-end"
                                                          "frozen-layout"}
                                                        arm))]
                              [arm (run-dataset-arm ds arm seed {:events events})]))
                      arm-rows
                      (fn [arm]
                        (cond
                          (= arm "online") (:rows online-res)
                          (= arm "frozen-layout") (:rows frozen-res)
                          (= arm "batch-end") (when batch-row [batch-row])
                          :else (:rows (get extra-results arm))))
                      arm-final-rows
                      (fn [arm]
                        (cond
                          (= arm "online") [(:final-row online-res)]
                          (= arm "frozen-layout") [(:final-row frozen-res)]
                          (= arm "batch-end") (when batch-row [batch-row])
                          :else [(:final-row (get extra-results arm))]))
                      batch-final-auc (:auc batch-row)
                      all-rows (vec (mapcat arm-rows arms*))
                      all-rows (if batch-final-auc
                                 (attach-recovery all-rows ds batch-final-auc)
                                 all-rows)
                      final-rows (vec (mapcat arm-final-rows arms*))
                      final-rows (if batch-final-auc
                                   (attach-recovery final-rows ds batch-final-auc)
                                   final-rows)]]
            {:dataset ds
             :rows all-rows
             :final-rows final-rows
             :batch-layout batch-layout
             :online-final-state (:online-final-state
                                  (first (filter #(= ds (:dataset %))
                                                 preflight-data)))}))
         all-rows (vec (mapcat :rows datasets))
         criteria (adoption-criteria all-rows)
         latency (when (seq fams*)
                   (measure-latency (e6-dataset (first seeds*) (first fams*))
                                    {:steps (long (or (:latency-steps opts) 300))}))
         family-summary
         (into {}
               (for [fam fams*]
                 [fam
                  (into {}
                        (for [arm arms*]
                          [arm
                           {:mean-auc-end (mean (for [r all-rows
                                                      :when (and (= arm (:arm r))
                                                                 (= fam (:family r))
                                                                 (= 2000 (long (:checkpoint r))))]
                                                  (:auc r)))
                            :mean-mrr-end (mean (for [r all-rows
                                                      :when (and (= arm (:arm r))
                                                                 (= fam (:family r))
                                                                 (= 2000 (long (:checkpoint r))))]
                                                  (:zero-shot-mrr r)))
                            :mean-churn (mean (for [r all-rows
                                                    :when (and (= arm (:arm r))
                                                               (= fam (:family r))
                                                               (= 2000 (long (:checkpoint r))))]
                                                (:churn-per-1000 r)))
                            :mean-persistence (mean (for [r all-rows
                                                          :when (and (= arm (:arm r))
                                                                     (= fam (:family r))
                                                                     (= 2000 (long (:checkpoint r))))]
                                                      (:address-persistence r)))
                            :mean-cosine (mean (for [r all-rows
                                                     :when (and (= arm (:arm r))
                                                                (= fam (:family r))
                                                                (= 2000 (long (:checkpoint r))))]
                                                 (:mean-pairwise-cosine r)))
                            :mean-occupied (mean (for [r all-rows
                                                       :when (and (= arm (:arm r))
                                                                  (= fam (:family r))
                                                                  (= 2000 (long (:checkpoint r))))]
                                                   (:occupied-coarse-cells r)))}]))]))]
     {:experiment "E6"
      :rows all-rows
      :datasets (vec (for [d datasets]
                       {:family (:family (:dataset d))
                        :seed (:seed (:dataset d))
                        :n-rows (count (:rows d))
                        :batch-layout-ids (count (:ids (:batch-layout d)))}))
      :summary {:family-summary family-summary
                :adoption criteria
                :latency latency
                :preflight preflight
                :arm-configs arm-configs
                :seeds seeds*
                :families fams*
                :arms arms*
                :checkpoint-list checkpoints}
      :gates criteria
      :all-gates (:all-gates criteria)
      :adopt? (:adopt? criteria)
      :adopted-arms (:adopted-arms criteria)})))
