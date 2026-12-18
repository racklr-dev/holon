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
