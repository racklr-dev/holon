(ns holon.bench.spatial-e6-test
  (:require [clojure.set :as set]
            [clojure.test :refer [deftest is testing]]
            [holon.spatial :as spatial]
            [holon.bench.spatial-e6 :as e6]
            [holon.bench.spatial-eval :as ev]
            [holon.spatial.online :as online]))

(defn- approx?
  ([a b] (approx? a b 1e-9))
  ([a b tol] (< (Math/abs (- (double a) (double b))) (double tol))))

(defn- canonical-pair [a b]
  (if (neg? (compare (pr-str a) (pr-str b))) [a b] [b a]))

(defn- edge-set [edges]
  (set (map (fn [[a b]] (canonical-pair a b)) edges)))

(defn- relation-edge-set [hints]
  (edge-set (map (fn [r] [(:a r) (:b r)]) (:relations hints))))

(defn- unit-length [v]
  (Math/sqrt (reduce + 0.0 (map (fn [x] (* (double x) (double x))) v))))

(defn- norm [v]
  (let [l (unit-length v)]
    (if (> l 1.0e-12) (mapv #(/ (double %) l) v) [1.0 0.0 0.0])))

(defn- pick-cells []
  (let [c0 (long (first (spatial/all-cells 3)))
        n0 (vec (spatial/cell-neighbors c0))
        c1 (long (first n0))
        n1 (vec (spatial/cell-neighbors c1))
        n0set (set n0)
        c2 (long (first (remove #(or (= (long %) c0)
                                      (contains? n0set (long %))
                                      (= (long %) c1))
                                  n1)))]
    [c0 c1 c2]))

(defn- dataset-families []
  e6/e6-families)

(deftest e6-fixtures-families-held-out-negatives-and-change-events
  (is (= [:ring32-rewire :torus4x4-new-items
          :clusters15-rewire :coords24-move]
         e6/e6-families))
  (is (= [:ring32-rewire :torus4x4-new-items :clusters15-rewire]
         e6/graph-families))
  (is (= [1 2 3 4 5] e6/seeds))
  (is (= 2000 e6/stream-events))
  (is (= 1000 e6/change-event))
  (is (= 96 e6/negatives-count))
  (is (= [100 200 400 600 800 1000 1050 1100 1200 1300 1400 1500 1600 1800 2000]
         e6/checkpoints))
  (doseq [fam e6/e6-families
          seed [1 2 3]]
    (testing (str "family " fam " seed " seed)
      (let [ds (e6/e6-dataset seed fam)
            h (edge-set (:held ds))
            gu (edge-set (:graph-union ds))
            g0 (edge-set (:graph0 ds))
            g1 (edge-set (:graph1 ds))
            negset (edge-set (:negatives ds))
            walk (:walk ds)
            pre (subvec walk 0 1000)
            post (subvec walk 1000 2000)
            held-set (:held-set ds)
            n-init (count (:initial-ids ds))
            n-expected (min 96 (- (/ (* n-init (dec n-init)) 2)
                                  (count gu)))
            train-pre (edge-set (:train-edges-pre ds))
            train-post (edge-set (:train-edges-post ds))]
        (is (= 2000 (count walk)))
        (is (= 1000 (count pre)))
        (is (= 1000 (count post)))
        (is (= 1000 (:change-event ds)))
        (is (= held-set h))
        (is (= (count (:negatives ds)) (count negset))
            "negatives unique")
        (is (or (= 96 (count negset))
                (and (= fam :torus4x4-new-items) (= 56 (count negset)))
                (and (= fam :clusters15-rewire) (= 72 (count negset))))
            "96 negatives or all available (torus old G_union 56, clusters15 72)")
        (is (empty? (set/intersection negset gu)))
        (is (empty? (set/intersection negset h)))
        (is (every? #(= [% (canonical-pair (first %) (second %))] [% %])
                    (:negatives ds))
            "canonical negatives")
        (is (= (:negatives ds)
               (vec (sort-by pr-str (:negatives ds))))
            "negatives stored sorted by pr-str")
        (is (= n-expected (count negset)))
        ;; H absent from relation hints and training walks
        (is (empty? (set/intersection
                     h (relation-edge-set (:hints-pre ds)))))
        (is (empty? (set/intersection
                     h (relation-edge-set (:hints-post ds)))))
        (let [pre-pairs (mapv (fn [[u v]] (canonical-pair u v))
                              (map vector pre (rest pre)))]
          (is (every? #(not (contains? h %)) pre-pairs)
              "pre-change walk never traverses held edge")
          (is (= (dec (long (:components-pre ds)))
                 (count (remove #(contains? train-pre %) pre-pairs)))
              "only component-coverage segment jumps leave training graph"))
        (let [post-pairs (mapv (fn [[u v]] (canonical-pair u v))
                               (map vector post (rest post)))]
          (is (every? #(not (contains? h %)) post-pairs)
              "post-change walk never traverses held edge")
          (is (= (dec (long (:components-post ds)))
                 (count (remove #(contains? train-post %) post-pairs)))
              "only component-coverage segment jumps leave post graph"))
        ;; change is between stream events 1000 and 1001
        (is (= 1000 (count (:steps-pre ds))))
        (is (= 1000 (count (:steps-post ds))))
        (is (= fam (:family ds)))
        (is (= seed (:seed ds)))
        (if (= fam :ring32-rewire)
          (do
            (is (= 32 (:n-max ds)))
            (is (= 32 (count (set pre))))
            (is (= 8 (count (:removed-edges (:change ds)))))
            (is (= 8 (count (:added-edges (:change ds)))))
            (is (= 64 (count g0)))
            (is (= 64 (count g1)))
            (is (not= g0 g1)))
          (if (= fam :torus4x4-new-items)
            (do
              (is (= 24 (:n-max ds)))
              (is (= 16 (count (set pre))))
              (is (= 8 (count (:new-ids (:change ds)))))
              (is (= 16 (count (:added-edges (:change ds)))))
              (is (every? (set post) (:new-ids (:change ds)))
                  "new items included in post-change stream"))
            (if (= fam :clusters15-rewire)
              (do
                (is (= 15 (:n-max ds)))
                (is (= 5 (count (:removed-edges (:change ds)))))
                (is (= 2 (count (:added-edges (:change ds)))))
                (is (= 30 (count g1))))
              (do
                (is (= 24 (:n-max ds)))
                (is (= 24 (count (:coordinates (:hints-pre ds)))))
                (is (not= (:coordinates (:hints-pre ds))
                          (:coordinates (:hints-post ds))))
                (is (= 1000 (count (:walk-pre ds))))
                (is (= 1000 (count (:walk-post ds))))))))))))

(deftest e6-change-specific-details-and-held-pair-exclusion
  (testing "torus new items t16..t23 have exact deterministic edges to t_m and t_(m+4)"
    (let [ds (e6/e6-dataset 1 :torus4x4-new-items)
          new-ids (:new-ids (:change ds))
          added (:added-edges (:change ds))
          added-set (edge-set added)
          hpost (relation-edge-set (:hints-post ds))]
      (is (= [:t16 :t17 :t18 :t19 :t20 :t21 :t22 :t23]
             (mapv #(keyword (str "t" %)) (range 16 24))))
      (is (= (set (map #(keyword (str "t" %)) (range 16 24))) (set new-ids)))
      (is (= 16 (count added)))
      (doseq [m (range 8)
              :let [nid (keyword (str "t" (+ 16 (long m))))
                    a (keyword (str "t" (mod (long m) 16)))
                    b (keyword (str "t" (mod (+ (long m) 4) 16)))]]
        (is (contains? added-set (canonical-pair nid a)) (str nid " " a))
        (is (contains? added-set (canonical-pair nid b)) (str nid " " b))
        (is (= 2 (count (filter (fn [[x y]] (or (= x nid) (= y nid)))
                                added)))))
      (is (every? (fn [[a b]] (contains? hpost (canonical-pair a b)))
                  added))
      (is (= 24 (count (set (:walk-post ds)))))
      (is (every? (set (:walk-post ds)) new-ids))))
  (testing "ring32 rewires first-neighbour indices [0,4,...] to +5 mod 32"
    (let [ds (e6/e6-dataset 1 :ring32-rewire)
          ch (:change ds)
          idv (vec (map #(keyword (str "n" %)) (range 32)))
          indices [0 4 8 12 16 20 24 28]
          exp-removed (edge-set (for [i indices]
                                  [(nth idv i) (nth idv (mod (inc i) 32))]))
          exp-added (edge-set (for [i indices]
                                [(nth idv i) (nth idv (mod (+ i 5) 32))]))]
      (is (= exp-removed (edge-set (:removed-edges ch))))
      (is (= exp-added (edge-set (:added-edges ch))))
      (is (empty? (set/intersection exp-removed
                                    (edge-set (:train-edges-post ds)))))
      (is (every? (fn [e] (contains? (relation-edge-set (:hints-post ds)) e))
                  exp-added))))
  (testing "clusters15 rewires sorted base-edge indices [0,3,6,9,12], skips existing"
    (let [ds (e6/e6-dataset 1 :clusters15-rewire)
          ch (:change ds)
          ids (mapv #(keyword (str "t" %)) (range 15))
          base (vec (sort-by pr-str
                             (distinct (map (fn [[a b]]
                                              (canonical-pair a b))
                                            (concat
                                             (for [cl [[0 1 2 3 4] [5 6 7 8 9] [10 11 12 13 14]]
                                                   i (range 5)]
                                               [(nth ids (nth cl i))
                                                (nth ids (nth cl (mod (inc i) 5)))])
                                             [[(nth ids 0) (nth ids 5)]
                                              [(nth ids 5) (nth ids 10)]
                                              [(nth ids 0) (nth ids 10)]])))))
          selected (mapv #(nth base %) [0 3 6 9 12])]
      (is (= 18 (count base)))
      (is (= (vec (sort-by pr-str selected))
             (vec (sort-by pr-str (:removed-edges ch)))))
      (is (= (edge-set [[:t12 :t2] [:t3 :t8]])
             (edge-set (:added-edges ch))))
      (is (= 30 (count (:graph1 ds))))))
  (testing "coords24 moves 8 specified anchors by [+1,0,0]"
    (let [ds (e6/e6-dataset 1 :coords24-move)
          cpre (:coordinates (:hints-pre ds))
          cpost (:coordinates (:hints-post ds))
          moved (:moved-coords (:change ds))
          expected-ids (set (map #(keyword (str "c" %)) [0 3 6 9 12 15 18 21]))]
      (is (= 8 (count moved)))
      (is (= expected-ids (set (keys moved))))
      (doseq [[id newc] moved]
        (is (every? true? (map #(approx? %1 %2 1e-9)
                               (map - newc (get cpre id))
                               [1.0 0.0 0.0])))
        (is (= newc (get cpost id))))))
  (testing "held pairs are filtered from engine stream pair events"
    (let [ds (e6/e6-dataset 1 :ring32-rewire)
          m0 (online/make-map {:n-max (:n-max ds)
                               :hints (:hints-pre ds)
                               :exclude-pairs (:held-set ds)})
          m (reduce online/step m0 (take 120 (:steps ds)))
          cp (online/snapshot m)
          aff (:affinity cp)]
      (doseq [[u v] (:held ds)]
        (is (nil? (get-in aff [u v]))
            (str "held pair leaked into accumulator " u v))))))

(defn- graph-dist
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
                            (reduce (fn [m y] (assoc m y (inc d))) dist nxt)))))]))))

(deftest e6-metrics-auc-zero-shot-recovery-collapse
  (let [[c0 c1 c2] (pick-cells)]
    (testing "association AUC known orientation via hop proximity"
      (let [addrs {:a c0 :b c1 :c c2 :d c2}
            auc (e6/association-auc [:a :b :c :d]
                                    [[:a :b]]
                                    [[:a :c] [:a :d]]
                                    addrs 3)]
        (is (approx? 1.0 (:auc auc)))
        (is (pos? (:n-pos auc)))
        (is (pos? (:n-neg auc))))))
  (testing "zero-shot triangle hand-computed rank and matched subset"
    (let [[c0 c1 c2] (pick-cells)
          ids [:a :b :c]
          graph [[:a :c] [:b :c] [:a :b]]
          held #{[:a :b]}
          addrs {:a c0 :c c1 :b c2}
          m (e6/zero-shot-metrics ids graph held addrs 3)]
      (is (= 2 (:n m)) "both directions of one held edge")
      (is (approx? 0.5 (:mrr m)) "for a->b b ranks behind c; for b->a a may tie/higher")
      (is (pos? (:chance-mrr m)))
      (is (pos? (:hit3 m)))
      (is (>= (:matched-mrr m) (:mrr m)))))
  (testing "recovery first checkpoint stable within 0.05 of batch end"
    (let [curve {1050 0.80 1100 0.76 1200 0.75 1300 0.90 1400 0.90 1500 0.90
                 1600 0.90 1800 0.90 2000 0.90}
          r1 (e6/recovery-events curve 0.80)
          curve2 (assoc curve 1500 0.70)
          r2 (e6/recovery-events curve2 0.80)
          curve3 (into {} (map (fn [[k v]] [k 0.50]) curve))
          r3 (e6/recovery-events curve3 0.80)]
      (is (true? (:recovered? r1)))
      (is (= 50 (:events r1)))
      (is (= 1050 (:checkpoint r1)))
      (is (true? (:recovered? r2)))
      (is (= 1600 (:checkpoint r2))
          "drop at 1500 breaks stability, next stable 1600")
      (is (false? (:recovered? r3)))
      (is (> (:events r3) 1000) "censored >1000")
      (is (true? (:censored? r3)))))
  (testing "collapse diagnostic mean pairwise cosine and coarse occupancy"
    (let [[c0 c1 c2] (pick-cells)
          pos {:a [1.0 0.0 0.0] :b [1.0 0.0 0.0] :c [0.0 1.0 0.0]}
          addrs {:a c0 :b c1 :c c2}
          cm (e6/collapse-metrics pos addrs 3)
          expected-coarse (count (set (map #(spatial/cell-parent % 1)
                                           [c0 c1 c2])))]
      (is (approx? (/ 1.0 3.0) (:mean-cosine cm)))
      (is (= expected-coarse (:occupied-coarse-cells cm)))))
  (testing "identity persistence fraction"
    (is (= 1.0 (e6/identity-persistence [:a :b] [:a :b])))
    (is (= 0.5 (e6/identity-persistence [:a :b] [:a])))))

(defn- base-rows
  [{:keys [online-auc batch-auc online-mrr batch-mrr
           online-churn no-hyst-churn online-pers
           online-cos no-rep-cos online-occ no-rep-occ
           online-recovery frozen-censored?]
    :or {online-auc 0.80 batch-auc 0.80 online-mrr 0.60 batch-mrr 0.60
         online-churn 20.0 no-hyst-churn 60.0 online-pers 0.999
         online-cos 0.20 no-rep-cos 0.60 online-occ 20 no-rep-occ 5
         online-recovery 200 frozen-censored? true}}]
  (vec
   (for [fam e6/e6-families
         seed e6/seeds
         arm e6/arms
         :let [candidate? (contains? (set e6/candidate-arms) arm)
               graph? (contains? (set e6/graph-families) fam)
               auc (cond
                     candidate? (if graph? online-auc 0.85)
                     (= arm "batch-end") (if graph? batch-auc 0.85)
                     :else 0.70)
               mrr (cond
                     candidate? (if graph? online-mrr 0.70)
                     (= arm "batch-end") (if graph? batch-mrr 0.70)
                     :else 0.50)
               churn (cond
                       candidate? (if graph? online-churn 30.0)
                       (= arm "no-hysteresis") (if graph? no-hyst-churn 90.0)
                       :else 0.0)
               pers (if candidate?
                      (if graph? online-pers 0.995)
                      0.998)
               cos (cond candidate? online-cos
                         (= arm "no-repulsion") no-rep-cos
                         :else 0.3)
               occ (cond candidate? online-occ
                         (= arm "no-repulsion") no-rep-occ
                         :else 10)
               rec (if graph? online-recovery 800)
               cens (if (= arm "frozen-layout")
                      (if graph? frozen-censored? false)
                      false)]]
     {:arm arm :family fam :seed seed :checkpoint 2000
      :auc auc :zero-shot-mrr mrr
      :churn-per-1000 churn :address-persistence pers
      :mean-pairwise-cosine cos :occupied-coarse-cells occ
      :recovery-events rec :recovery-censored? cens
      :identity-persistence 1.0})))

(deftest e6-adoption-criteria-pass-fail-and-pooling
  (testing "all criteria pass on synthetic compliant rows for every candidate"
    (let [c (e6/adoption-criteria (base-rows {}))]
      (doseq [arm e6/candidate-arms]
        (is (true? (get-in c [:candidates arm :a :passed?])) (str arm))
        (is (true? (get-in c [:candidates arm :b :passed?])) (str arm))
        (is (true? (get-in c [:candidates arm :c :passed?])) (str arm))
        (is (true? (get-in c [:candidates arm :d :passed?])) (str arm))
        (is (true? (get-in c [:candidates arm :e :passed?])) (str arm))
        (is (true? (get-in c [:candidates arm :adopt?])) (str arm)))
      (is (= (vec e6/candidate-arms) (:candidate-arms c)))
      (is (= (vec e6/candidate-arms) (:adopted-arms c)))
      (is (true? (:all-gates c)))
      (is (true? (:adopt? c)))))
  (testing "criterion a fails when candidate end is >0.02 below batch"
    (let [c (e6/adoption-criteria (base-rows {:online-auc 0.70 :batch-auc 0.80}))]
      (doseq [arm e6/candidate-arms]
        (is (false? (get-in c [:candidates arm :a :passed?])) (str arm)))
      (is (false? (:all-gates c)))
      (is (false? (:adopt? c)))))
  (testing "criterion b fails on late recovery or frozen not censored"
    (let [c1 (e6/adoption-criteria (base-rows {:online-recovery 600}))
          c2 (e6/adoption-criteria (base-rows {:frozen-censored? false}))]
      (is (false? (get-in c1 [:candidates "online" :b :passed?])))
      (is (false? (get-in c2 [:candidates "online" :b :passed?])))))
  (testing "criterion c churn bound and hysteresis separation"
    (let [c1 (e6/adoption-criteria (base-rows {:online-churn 120.0}))
          c2 (e6/adoption-criteria (base-rows {:no-hyst-churn 25.0}))]
      (is (false? (get-in c1 [:candidates "online" :c :passed?])))
      (is (true? (get-in c2 [:candidates "online" :c :hysteresis-benefit-unsupported?]))
          "separation failure marks unsupported")
      (is (false? (get-in c2 [:candidates "online" :c :passed?])))))
  (testing "criterion d collapse control separation is cosine-only"
    (let [cf (e6/adoption-criteria (base-rows {:no-rep-cos 0.30}))
          cp (e6/adoption-criteria (base-rows {:online-occ 20 :no-rep-occ 30}))]
      (is (false? (get-in cf [:candidates "online" :d :passed?])))
      (is (true? (get-in cp [:candidates "online" :d :passed?]))
          "occupancy is diagnostic, not an adoption gate")
      (is (false? (get-in cp [:d :occupancy-diagnostic :gate?])))
      (is (= 30.0 (get-in cp [:d :no-repulsion-occupied])))
      (is (approx? 0.40 (get-in cp [:d :cosine-separation])))))
  (testing "candidate arms adopt independently"
    (let [rows (base-rows {})
          rows2 (mapv (fn [r]
                        (if (and (= "S1b-2a" (:arm r))
                                 (contains? (set e6/graph-families) (:family r)))
                          (assoc r :auc 0.40 :zero-shot-mrr 0.10)
                          r))
                      rows)
          c (e6/adoption-criteria rows2)]
      (is (false? (get-in c [:candidates "S1b-2a" :a :passed?])))
      (is (false? (get-in c [:candidates "S1b-2a" :adopt?])))
      (is (true? (get-in c [:candidates "online" :adopt?])))
      (is (true? (:adopt? c)))
      (is (not (some #{"S1b-2a"} (:adopted-arms c))))))
  (testing "coords24 is excluded from pooled criteria a/b"
    (let [rows (base-rows {:online-auc 0.80 :batch-auc 0.80})
          rows2 (mapv (fn [r]
                        (if (and (= :coords24-move (:family r))
                                 (contains? (set e6/candidate-arms) (:arm r)))
                          (assoc r :auc 0.01 :zero-shot-mrr 0.01
                                 :recovery-events 900)
                          r))
                      rows)
          c (e6/adoption-criteria rows2)]
      (doseq [arm e6/candidate-arms]
        (is (true? (get-in c [:candidates arm :a :passed?])))
        (is (true? (get-in c [:candidates arm :b :passed?])))))))

(deftest e6-arm-construction-controls-and-frozen-behavior
  (let [ds (e6/e6-dataset 1 :ring32-rewire)]
    (testing "online defaults, S1b-2 bundled arms, and control options"
      (let [on (online/snapshot (e6/make-arm-map ds "online" 1))
            s2a (online/snapshot (e6/make-arm-map ds "S1b-2a" 1))
            s2b (online/snapshot (e6/make-arm-map ds "S1b-2b" 1))
            nr (online/snapshot (e6/make-arm-map ds "no-repulsion" 1))
            nh (online/snapshot (e6/make-arm-map ds "no-hysteresis" 1))]
        (is (= online/repulsion-eta (:eta-rep on)))
        (is (= 0.0 (:eta-rep nr)))
        (is (= 1 (:hysteresis-margin on)))
        (is (= 0 (:hysteresis-margin nh)))
        (is (= online/sleep-interval 500 (:sleep-interval on)))
        (is (= online/lambda-sleep 0.25 (:lambda-sleep on)))
        (is (= 0.5 (:lambda-sleep s2a)))
        (is (= 250 (:sleep-interval s2a)))
        (is (= online/repulsion-eta (:eta-rep s2a)))
        (is (= 1 (:hysteresis-margin s2a)))
        (is (= 0.002 (:eta-rep s2b)))
        (is (= 2 (:hysteresis-margin s2b)))
        (is (= 0.25 (:lambda-sleep s2b)))
        (is (= 500 (:sleep-interval s2b)))
        (is (= (:hints-pre ds) (:hints on))
            "pre-change hints exclude held H")))
    (testing "random-init has all n_max ids, deterministic unit positions, no birth"
      (let [ds2 (e6/e6-dataset 1 :coords24-move)
            m1 (e6/make-arm-map ds2 "random-init" 1)
            m2 (e6/make-arm-map ds2 "random-init" 1)
            cp1 (online/snapshot m1)
            cp2 (online/snapshot m2)]
        (is (= cp1 cp2))
        (is (= (sort-by pr-str (:ids ds2)) (online/tracked-ids m1)))
        (is (= 24 (count (online/tracked-ids m1))))
        (is (every? #(approx? 1.0 (unit-length (get-in cp1 [:features % :u])))
                    (online/tracked-ids m1)))
        (is (every? #(true? (get-in cp1 [:features % :anchor?]))
                    (online/tracked-ids m1))
            "coordinate anchors clamped in random-init")
        (let [m1b (online/step m1 [(first (:walk ds2))])
              m1c (online/step m1b [(second (:walk ds2))])]
          (is (= 24 (count (online/tracked-ids m1c))))
          (is (= 2 (:stream-event-count (online/snapshot m1c)))))))
    (testing "frozen-layout stays fixed across hints change and new-item birth"
      (let [ds2 (e6/e6-dataset 1 :torus4x4-new-items)
            m0 (e6/make-arm-map ds2 "frozen-layout" 1)
            cp0 (online/snapshot m0)
            m1 (online/step m0 (first (:steps-post ds2)))
            cp1 (online/snapshot m1)
            m2 (online/change-hints m1 (:hints-post ds2))
            cp2 (online/snapshot m2)
            ;; existing positions/addresses fixed
            m3 (reduce online/step m2 (map vector (take 20 (drop 1000 (:walk ds2)))))
            cp3 (online/snapshot m3)
            before-ids (online/tracked-ids m3)
            m4 (online/step m3 [(first (:walk ds2))])
            cp4 (online/snapshot m4)]
        (is (= true (:frozen? cp0)))
        (is (= 16 (count (online/tracked-ids m0))))
        (is (every? #(= (get-in cp0 [:features % :u])
                        (get-in cp2 [:features % :u]))
                    (online/tracked-ids m0))
            "existing positions frozen through hint change")
        (is (every? #(= (get-in cp0 [:features % :addr])
                        (get-in cp2 [:features % :addr]))
                    (online/tracked-ids m0)))
        (is (> (count (online/tracked-ids m3)) 16)
            "new items born once after change")
        (doseq [id before-ids]
          (is (= (get-in cp3 [:features id :u])
                 (get-in cp4 [:features id :u]))
              "all features frozen once born")
          (is (= (get-in cp3 [:features id :addr])
                 (get-in cp4 [:features id :addr]))))))))

(deftest e6-runner-ordering-and-latency-stress-row
  (testing "event 1000 checkpoint is pre-change/pre-sleep; sleep1000 after change"
    (let [ds (e6/e6-dataset 1 :ring32-rewire)
          r (e6/run-dataset-arm ds "online" 1 {:events 1001
                                               :checkpoints [1000]})
          row1000 (first (:rows r))
          final (:final-row r)]
      (is (= 1000 (:checkpoint row1000)))
      (is (= :pre (:hints-version row1000)))
      (is (= 1 (:consolidations row1000)))
      (is (>= (:consolidations final) 2))
      (is (= :post (:hints-version final)))
      (is (= 1 (:change-applied-after-1000? r)))
      (is (= 1001 (:events-run r)))))
  (testing "latency singleton step <=0.1ms and separate k=16 stress row"
    (let [ds (e6/e6-dataset 1 :ring32-rewire)
          lat (e6/measure-latency ds {:steps 300})]
      (println (format "E6 latency singleton mean %.4f ms median %.4f ms; stress k16 %.3f ms"
                       (get-in lat [:singleton :mean-ms])
                       (get-in lat [:singleton :median-ms])
                       (get-in lat [:stress-k16 :runtime-ms])))
      (when (= "1" (System/getenv "HOLON_PERF_ASSERT"))
        (is (<= (get-in lat [:singleton :mean-ms]) 0.1))
        (is (<= (get-in lat [:singleton :median-ms]) 0.1)))
      (is (pos? (get-in lat [:stress-k16 :runtime-ms])))
      (is (>= (get-in lat [:stress-k16 :pair-updates]) 120))
      (is (pos? (get-in lat [:sleep :count])))
      (is (pos? (get-in lat [:sleep :total-ms]))))))


(deftest s1b2-frozen-deficit-stop-rule-and-sleep-ordering
  (testing "deficit check requires batch-end - frozen >= 0.08 on every entry"
    (let [ok (e6/frozen-deficit-check
              [{:family :ring32-rewire :seed 1 :batch-auc 0.90 :frozen-auc 0.82}
               {:family :ring32-rewire :seed 2 :batch-auc 0.91 :frozen-auc 0.81}])
          bad (e6/frozen-deficit-check
               [{:family :ring32-rewire :seed 1 :batch-auc 0.90 :frozen-auc 0.82}
                {:family :ring32-rewire :seed 2 :batch-auc 0.91 :frozen-auc 0.84}])]
      (is (true? (:pass? ok)))
      (is (= 0.08 (:threshold ok)))
      (is (false? (:pass? bad)))
      (is (= 1 (count (:failures bad))))
      (is (= :ring32-rewire (:family (first (:failures bad)))))
      (is (= 2 (:seed (first (:failures bad)))))))
  (testing "assert-frozen-deficit! throws before recovery scoring/reporting"
    (is (thrown-with-msg?
         Exception #"stopping before recovery scoring/reporting"
         (e6/assert-frozen-deficit!
          [{:family :torus4x4-new-items :seed 1
            :batch-auc 0.78 :frozen-auc 0.75}])))
    (is (map? (e6/assert-frozen-deficit!
               [{:family :torus4x4-new-items :seed 1
                 :batch-auc 0.78 :frozen-auc 0.70}]))))
  (testing "S1b-2a sleeps at 250 multiples with event-1000 ordering preserved"
    (let [ds (e6/e6-dataset 1 :ring32-rewire)
          r (e6/run-dataset-arm ds "S1b-2a" 1 {:events 1251
                                               :checkpoints [1000 1250]})
          rows (:rows r)
          row1000 (first (filter #(= 1000 (:checkpoint %)) rows))
          row1250 (first (filter #(= 1250 (:checkpoint %)) rows))
          final (:final-row r)]
      (is (= 3 (:consolidations row1000))
          "sleeps at 250,500,750 before pre-change checkpoint 1000")
      (is (= :pre (:hints-version row1000)))
      (is (= 5 (:consolidations row1250))
          "sleep at 1000 after change plus sleep at 1250 before checkpoint")
      (is (= :post (:hints-version row1250)))
      (is (= 5 (:consolidations final)))
      (is (= 1 (:change-applied-after-1000? r)))))
  (testing "run-e6 harness stops before recovery scoring/reporting on failed preflight"
    (is (thrown-with-msg?
         Exception #"stopping before recovery scoring/reporting"
         (e6/run-e6 {:families [:ring32-rewire] :seeds [1]
                     :arms ["online" "batch-end" "frozen-layout"]}))))
  (testing "S1b-2b uses 2-hop hysteresis and slow repulsion"
    (let [ds (e6/e6-dataset 1 :ring32-rewire)
          m (e6/make-arm-map ds "S1b-2b" 1)
          cp (online/snapshot m)]
      (is (= 2 (:hysteresis-margin cp)))
      (is (= 0.002 (:eta-rep cp)))
      (is (= 0.25 (:lambda-sleep cp)))
      (is (= 500 (:sleep-interval cp))))))
