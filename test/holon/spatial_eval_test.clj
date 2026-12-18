(ns holon.spatial-eval-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.spatial :as spatial]
            [holon.spatial.eval :as ev]))

(defn- canonical-pair [a b]
  (if (neg? (compare (pr-str a) (pr-str b)))
    [a b]
    [b a]))

(defn- approx? [a b]
  (< (Math/abs (- (double a) (double b))) 1e-9))

(defn- undirected-adj [edges]
  (reduce (fn [m [a b]]
            (-> m (update a (fnil conj #{}) b)
                  (update b (fnil conj #{}) a)))
          {} edges))

(deftest held-out-edges-excluded-from-temporal-and-all-hint-affinities
  (let [ids [:a :b :c :d :e]
        held #{[:a :b]}
        hints {:relations [{:a :a :b :b :weight 1.0 :kind :call}
                           {:a :b :b :c :weight 1.0 :kind :call}]
               :groups {:g [:a :b :c]}
               :hierarchy {:root [:a :b] :b [:c]}
               :coordinates {:a [0.0 0.0 0.0] :b [1.0 0.0 0.0]}}
        steps [[:a :b] [:b :c] [:a :c]]
        data (ev/eval-training-data ids {:hints hints :temporal-steps steps}
                                    held)
        srcs (:sources data)]
    (testing "held-out pair absent from temporal affinity"
      (is (= 0.0 (double (spatial/affinity-value (:temporal srcs) 0 1)))))
    (testing "held-out pair absent from every hint affinity used for layout"
      (doseq [k [:relations :groups :hierarchy]]
        (is (= 0.0 (double (spatial/affinity-value (get srcs k) 0 1)))
            (str "held-out pair leaked into " k)))
      (is (= 0.0 (double (spatial/affinity-value (:combined-sources data) 0 1)))
          "held-out pair absent from combined affinity"))
    (testing "non-held-out edges retained"
      (is (pos? (double (spatial/affinity-value (:relations srcs) 1 2))))
      (is (pos? (double (spatial/affinity-value (:temporal srcs) 1 2)))))
    (testing "random and scrambled controls use the same exclusion"
      (let [rand (ev/eval-layout ids {:hints hints :temporal-steps steps} held
                                 :random {})
            scr (ev/eval-layout ids {:hints hints :temporal-steps steps} held
                                :scrambled {})
            check (ev/control-exclusion-check ids hints steps held)]
        (is (true? (:random-same-exclusion? check)))
        (is (true? (:scrambled-same-exclusion? check)))
        (is (some? (spatial/layout-address rand :a)))
        (is (some? (spatial/layout-address scr :a)))))))

(deftest auc-known-answers
  (testing "positives ranked first = 1.0"
    (is (approx? 1.0 (ev/roc-auc [4.0 3.0 2.0 1.0] [true true false false]))))
  (testing "positives ranked last = 0.0"
    (is (approx? 0.0 (ev/roc-auc [4.0 3.0 2.0 1.0] [false false true true]))))
  (testing "all tied = 0.5"
    (is (approx? 0.5 (ev/roc-auc [1.0 1.0 1.0 1.0] [true true false false]))))
  (testing "mixed ties hand-computed 0.875 (0-based mid-ranks)"
    (is (approx? 0.875 (ev/roc-auc [3.0 2.0 2.0 1.0] [true false true false]))))
  (testing "precision@10 orientation unchanged (higher score better)"
    (let [scores (vec (concat (range 100.0 110.0)
                              (range 0.0 10.0)))
          labels (vec (concat (repeat 10 true)
                              (repeat 10 false)))]
      (is (approx? 1.0 (:precision-at-10 (ev/ranking-metrics scores labels))))
      (is (approx? 0.0 (:precision-at-10
                       (ev/ranking-metrics scores (vec (reverse labels)))))))))

(deftest e2-binary-tree-has-both-children
  (let [{:keys [n ids edges]} (ev/e2-graph-family :tree)
        adj (undirected-adj edges)]
    (is (= 15 n))
    (is (= 15 (count ids)))
    (is (= 14 (count edges)))
    (is (= n (count (undirected-adj edges))) "all 15 nodes appear")
    (doseq [i (range 7)]
      (let [children [(nth ids (+ (* 2 i) 1))
                      (nth ids (+ (* 2 i) 2))]]
        (is (= 2 (count (filter #(contains? (get adj (nth ids i)) %) children)))
            (str "internal node " i " must have both children"))))))

(deftest e2-dataset-coverage-and-nonzero-zero-shot
  (doseq [fam [:ring :torus :tree :clusters]
          seed [1 2 3 4 5]]
    (let [{:keys [ids held walk steps visits transitions zero-edges
                  seen-edges]} (ev/e2-dataset seed fam)
          held-set (set held)
          visited? (fn [t] (pos? (get visits t 0)))]
      (testing (str fam " seed " seed)
        (is (= (count ids) (count (set ids))))
        (is (seq held))
        (is (every? (fn [[u v]] (and (visited? u) (visited? v))) held)
            "both endpoints of every held-out edge visited")
        (is (pos? (count zero-edges)))
        (is (every? (fn [[u v]] (and (visited? u) (visited? v))) zero-edges))
        (is (= (count steps) (count walk)))
        (is (every? (fn [[u v]] (not (contains? held-set (canonical-pair u v))))
                    transitions)
            "held-out edges never traversed")
        (is (empty? (filter (fn [[u v]]
                              (contains? held-set (canonical-pair u v)))
                            seen-edges)))))))

(deftest e2-primary-predictor-can-select-unseen-successor
  (let [ids [:a :b :c]
        counts {[:a :b] 1}
        where-support {:a #{1 2 3}
                       :b #{9}
                       :c #{1 2 3}}]
    (testing "unseen successor with strong spatial support beats weak seen successor"
      (is (= :c (first (ev/e2-predict ids counts where-support :a)))))
    (testing "hybrid-only (no where) selects the seen successor"
      (is (= :b (first (ev/e2-predict ids counts nil :a)))))))

(deftest actual-e2-datasets-exclude-held-out-edges
  (doseq [fam [:ring :torus :tree :clusters]
          :let [ds (ev/e2-dataset 1 fam)
                ids (:ids ds)
                held (:held ds)
                channels {:hints (:hints ds)
                          :temporal-steps (:steps ds)}
                sorted-ids (vec (sort-by pr-str ids))
                idx (into {} (for [i (range (count sorted-ids))]
                               [(nth sorted-ids i) i]))
                data (ev/eval-training-data ids channels held)
                report (ev/exclusion-check ids channels held)
                held-paths (map (fn [[a b]] [(get idx a) (get idx b)]) held)]]
    (testing (str "actual E2 dataset " fam)
      (is (seq held))
      (is (= (count held) (count (:held-out data))))
      (doseq [k (keys (:sources data)) [i j] held-paths]
        (is (= 0.0 (double (spatial/affinity-value (get (:sources data) k) i j)))
            (str fam " leaked held pair into source " k)))
      (doseq [[i j] held-paths]
        (is (= 0.0 (double (spatial/affinity-value (:combined-sources data) i j)))
            (str fam " leaked held pair into combined")))
      (is (true? (:all-ok report)))
      (is (true? (:sources-zero? report)))
      (is (true? (:combined-zero? report)))
      (is (true? (:scrambled-zero? report)))
      (is (true? (:random-source-free? report))))))

(deftest actual-e3-dataset-excludes-held-out-call-edges
  (let [sources (edn/read-string
                 (slurp "test/fixtures/holon_567f563_src_holon.edn"))
        ds (ev/e3-dataset sources)
        ids (:ids ds)
        held (:held ds)
        channels {:hints (:hints ds)
                  :temporal-steps (:steps ds)}
        sorted-ids (vec (sort-by pr-str ids))
        idx (into {} (for [i (range (count sorted-ids))]
                       [(nth sorted-ids i) i]))
        data (ev/eval-training-data ids channels held)
        report (ev/exclusion-check ids channels held)
        held-paths (map (fn [[a b]] [(get idx a) (get idx b)]) held)
        held-set (set held)
        walk (:walk ds)]
    (testing "frozen holon@567f563 snapshot dataset"
      (is (> (count ids) 100))
      (is (seq held))
      (is (seq (:steps ds)))
      (is (every? (fn [[u v]]
                    (not (contains? held-set (canonical-pair u v))))
                  (map vector walk (rest walk)))
          "DFS stream never traverses held-out call edges")
      (is (empty? (filter (fn [[a b]]
                            (contains? held-set (canonical-pair a b)))
                          (map (juxt :a :b)
                               (get-in ds [:hints :relations]))))
          "held-out call edges absent from relations hints")
      (doseq [k (keys (:sources data)) [i j] held-paths]
        (is (= 0.0 (double (spatial/affinity-value (get (:sources data) k) i j)))
            (str "E3 leaked held pair into source " k)))
      (doseq [[i j] held-paths]
        (is (= 0.0 (double (spatial/affinity-value (:combined-sources data) i j)))
            "E3 leaked held pair into combined"))
      (is (true? (:all-ok report)))
      (is (true? (:scrambled-zero? report)))
      (is (true? (:random-source-free? report))))))

;; --- second corrected run: spectral primary learner + redesigned benchmarks ---

(defn- rel-edge [a b w kind]
  {:a a :b b :weight w :kind kind})

(defn- id-key [i] (keyword (str "s" i)))

(defn- full-ring-hints [n]
  {:relations (vec (concat
                    (for [i (range n)]
                      (rel-edge (id-key i) (id-key (mod (inc i) n)) 1.0 :ring))
                    (for [i (range n)]
                      (rel-edge (id-key i) (id-key (mod (+ i 2) n)) 0.5 :ring2))))})

(defn- torus-edges [w h]
  (let [id (fn [r c] (keyword (str "t" (+ (* r w) c))))]
    (vec (distinct
          (concat
           (for [r (range h) c (range w)]
             [(id r c) (id r (mod (inc c) w))])
           (for [r (range h) c (range w)]
             [(id r c) (id (mod (inc r) h) c)]))))))

(defn- binary-tree-edges []
  (let [id (fn [i] (keyword (str "b" i)))]
    (vec (for [i (range 7)
               child [(inc (* 2 i)) (+ 2 (* 2 i))]]
           [(id i) (id child)]))))

(defn- undirected-edge-key [a b]
  (if (neg? (compare (pr-str a) (pr-str b))) [a b] [b a]))

(defn- mean-layout-hop [layout ids pairs]
  (let [hs (for [[a b] pairs]
             (double (spatial/layout-hop-distance layout a b)))]
    (/ (reduce + 0.0 hs) (double (count hs)))))

(defn- all-pair-mean-hop [layout ids]
  (mean-layout-hop layout ids
                   (for [i (range (count ids))
                         j (range (inc i) (count ids))]
                     [(nth ids i) (nth ids j)])))

(defn- coordinate-rank-corr [layout ids coords]
  (let [euclid (fn [[x1 y1 z1] [x2 y2 z2]]
                 (Math/sqrt (+ (* (- x1 x2) (- x1 x2))
                               (* (- y1 y2) (- y1 y2))
                               (* (- z1 z2) (- z1 z2)))))
        sph-dist (fn [id1 id2]
                   (let [[lon1 lat1] (spatial/cell->lon-lat
                                      (spatial/layout-address layout id1))
                         [lon2 lat2] (spatial/cell->lon-lat
                                      (spatial/layout-address layout id2))
                         r (fn [x] (Math/toRadians x))
                         a1 (r lat1) b1 (r lon1) a2 (r lat2) b2 (r lon2)
                         dlat (- a2 a1) dlon (- b2 b1)
                         h (+ (* (Math/sin (/ dlat 2.0)) (Math/sin (/ dlat 2.0)))
                              (* (Math/cos a1) (Math/cos a2)
                                 (Math/sin (/ dlon 2.0)) (Math/sin (/ dlon 2.0))))]
                     (* 2.0 (Math/asin (Math/min 1.0 (Math/sqrt h))))))
        pairs (for [i (range (count ids))
                    j (range (inc i) (count ids))]
                [(nth ids i) (nth ids j)])
        xs (mapv #(euclid (get coords (first %)) (get coords (second %))) pairs)
        ys (mapv #(sph-dist (first %) (second %)) pairs)
        rank (fn [vs]
               (let [idx (sort-by #(nth vs %) (range (count vs)))
                     ranks (double-array (count vs))]
                 (doseq [r (range (count idx))]
                   (aset ranks (long (nth idx r)) (double r)))
                 (vec ranks)))
        rx (rank xs) ry (rank ys)
        mx (/ (reduce + 0.0 rx) (count rx))
        my (/ (reduce + 0.0 ry) (count ry))
        num (reduce + 0.0 (map (fn [a b] (* (- a mx) (- b my))) rx ry))
        den (Math/sqrt (* (reduce + 0.0 (map #(* (- % mx) (- % mx)) rx))
                          (reduce + 0.0 (map #(* (- % my) (- % my)) ry))))]
    (/ num den)))

(deftest spectral-primary-learner-absolute-topology
  (testing "default trained addressing is spectral eigenmap"
    (let [ids (mapv id-key (range 16))
          l (spatial/make-layout ids {:hints (full-ring-hints 16)} {})]
      (is (= :spectral (:addressing l)))))
  (testing "ring n=16 absolute topology"
    (let [ids (mapv id-key (range 16))
          hints (full-ring-hints 16)
          l (spatial/make-layout ids {:hints hints} {})
          rl (spatial/random-layout ids {:seed spatial/seed})
          ring-pairs (for [i (range 16)]
                       [(nth ids i) (nth ids (mod (inc i) 16))])
          neigh (mean-layout-hop l ids ring-pairs)
          allm (all-pair-mean-hop l ids)
          randm (all-pair-mean-hop rl ids)]
      (is (<= neigh 3.0) (str "ring neighbour mean hop " neigh))
      (is (>= allm (* 0.5 randm))
          (str "ring all-pair mean " allm " random " randm))))
  (testing "torus 4x4 absolute topology"
    (let [edges (torus-edges 4 4)
          ids (vec (sort-by pr-str (set (mapcat identity edges))))
          hints {:relations (mapv (fn [[a b]] (rel-edge a b 1.0 :torus)) edges)}
          l (spatial/make-layout ids {:hints hints} {})
          rl (spatial/random-layout ids {:seed spatial/seed})
          neigh (mean-layout-hop l ids edges)
          allm (all-pair-mean-hop l ids)
          randm (all-pair-mean-hop rl ids)]
      (is (<= neigh 3.0) (str "torus neighbour mean hop " neigh))
      (is (>= allm (* 0.5 randm))
          (str "torus all-pair mean " allm " random " randm))))
  (testing "binary tree 15-node absolute topology"
    (let [edges (binary-tree-edges)
          ids (vec (sort-by pr-str (set (mapcat identity edges))))
          hierarchy (into {}
                          (for [i (range 7)]
                            [(keyword (str "b" i))
                             [(keyword (str "b" (inc (* 2 i))))
                              (keyword (str "b" (+ 2 (* 2 i))))]]))
          hints {:relations (mapv (fn [[a b]] (rel-edge a b 1.0 :tree)) edges)
                 :hierarchy hierarchy}
          l (spatial/make-layout ids {:hints hints} {})
          rl (spatial/random-layout ids {:seed spatial/seed})
          neigh (mean-layout-hop l ids edges)
          allm (all-pair-mean-hop l ids)
          randm (all-pair-mean-hop rl ids)]
      (is (= 15 (count ids)))
      (is (= 14 (count edges)))
      (is (<= neigh 3.0) (str "tree parent-child mean hop " neigh))
      (is (>= allm (* 0.5 randm))
          (str "tree all-pair mean " allm " random " randm))))
  (testing "hinted-coordinate rank correlation > 0.8"
    (let [coords {:c0 [0.0 0.0 0.0] :c1 [1.0 0.0 0.0] :c2 [2.0 0.0 0.0]
                  :c3 [3.0 0.0 0.0] :c4 [4.0 1.0 0.0] :c5 [5.0 1.0 0.0]
                  :c6 [6.0 2.0 0.0] :c7 [7.0 2.0 0.0] :c8 [8.0 3.0 0.0]
                  :c9 [9.0 3.0 0.0] :c10 [10.0 4.0 0.0] :c11 [11.0 4.0 0.0]}
          ids (vec (sort-by pr-str (keys coords)))
          l (spatial/make-layout ids {:hints {:coordinates coords}} {})
          corr (coordinate-rank-corr l ids coords)]
      (is (> corr 0.8) (str "coordinate rank correlation " corr)))))

(deftest e1-redesigned-fixtures-and-oracle-ceiling
  (doseq [seed [1 2 3 4 5]]
    (testing (str "E1 redesigned seed " seed)
      (let [ds (ev/e1-dataset seed)
            ids (:ids ds)
            n (count ids)
            held (:held ds)
            held-keys (set (map (fn [[a b]] (undirected-edge-key a b)) held))
            training-edge-keys
            (set (map (fn [[a b]] (undirected-edge-key a b))
                      (:training-edges ds)))
            full-edge-keys
            (set (map (fn [[a b]] (undirected-edge-key a b)) (:full-edges ds)))
            rel-keys (set (map (fn [r]
                                 (undirected-edge-key (:a r) (:b r)))
                               (get-in ds [:hints :relations])))
            walk (:walk ds)]
        (is (= 32 n))
        (is (= 8 (count held)))
        (is (= 24 (count (:negatives ds))))
        (is (= 24 (count (set (map (fn [[i j]]
                                     (undirected-edge-key (nth ids i) (nth ids j)))
                                   (:negatives ds))))))
        (is (every? (fn [[i j]]
                      (not (contains? full-edge-keys
                                      (undirected-edge-key (nth ids i)
                                                           (nth ids j)))))
                    (:negatives ds))
            "negatives are seeded random non-edges of full hint graph")
        (is (empty? (filter held-keys rel-keys))
            "held-out relations absent from training hints")
        (is (every? (fn [i]
                      (contains? rel-keys
                                 (undirected-edge-key
                                  (nth ids i)
                                  (nth ids (mod (+ i 2) 32)))))
                    (range 32))
            "second-neighbour relations retained for inferability")
        (is (= 240 (count walk)))
        (is (every? (fn [[u v]]
                      (and (contains? training-edge-keys
                                      (undirected-edge-key u v))
                           (not (contains? held-keys
                                           (undirected-edge-key u v)))))
                    (map vector walk (rest walk)))
            "temporal walk traverses only training non-held edges")
        (let [oracle-layout
              (spatial/make-layout ids
                                   {:hints (:full-hints ds)
                                    :temporal-steps (:steps ds)}
                                   {})
              metrics (ev/e1-metrics oracle-layout ids
                                     (:positives ds) (:negatives ds))]
          (is (>= (double (:auc metrics)) 0.95)
              (str "oracle full-hints E1 AUC " (:auc metrics)
                   " must reach >= 0.95")))))))

(deftest e2-spatial-prior-oracle-top1
  (let [fams [:ring :torus :tree :clusters]
        metrics
        (for [fam fams
              :let [ds (ev/e2-dataset 1 fam)
                    layout (spatial/make-layout
                            (:ids ds)
                            {:hints (:full-hints ds)
                             :temporal-steps (:steps ds)}
                            {})
                    ws (ev/where-support layout (:ids ds) [1 0])]]
          (ev/e2-spatial-prior-metrics ds layout ws))
        total-n (reduce + 0 (map :n metrics))
        total-hits (reduce + 0 (map :top1-count metrics))]
    (is (pos? total-n))
    (is (>= (/ (double total-hits) (double total-n)) 0.9)
        (str "oracle spatial-prior zero-shot top-1 " total-hits "/" total-n
             " must reach >= 0.9"))))
