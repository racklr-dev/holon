(ns holon.columns.location-column-test
  "The object recognition experiment of htmresearch's
  projects/union_path_integration (convergence_simulation.py), compared with
  a perfect observer (ideal_sim.py)."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.arrays :as arrays]
            [holon.columns.location-column :as lc]
            [holon.rng :as rng]))

(defn- make-things
  "Each thing has ten features from a shared pool on a 4 by 4 grid of squares
  ten wide: [position feature] pairs."
  [r n pool]
  (vec (repeatedly n (fn [] (mapv (fn [square]
                                    [[(+ 5.0 (* 10.0 (quot square 4))) (+ 5.0 (* 10.0 (rem square 4)))]
                                     (rng/next-int! r pool)])
                                  (rng/sample-indices r 16 10))))))

(defn- visit
  "Move to each [position feature] in turn and sense it. Returns the column
  after every sensation."
  [column minicolumns path learn?]
  (rest (reductions
         (fn [c [[from _] [to feature]]]
           (lc/sense (if from (lc/move c (mapv - to from)) c) (minicolumns feature) learn?))
         column (map vector (cons nil path) path))))

(defn- learn-things
  "Returns the column and, per thing, position -> location cells."
  [column minicolumns things]
  (reduce (fn [[c known] thing]
            (let [steps (doall (visit (lc/start-frame c) minicolumns thing true))]
              [(last steps)
               (conj known (zipmap (map first thing)
                                   (map #(set (lc/sensed-location-cells %)) steps)))]))
          [column []] things))

(defn- steps-to-recognize
  "Sensations until only cells of the right location are left, or nil."
  [column minicolumns path where]
  (first (keep-indexed (fn [i c]
                         (let [cells (set (lc/sensed-location-cells c))]
                           (when (and (seq cells) (every? (where (first (nth path i))) cells))
                             (inc i))))
                       (visit (lc/reset column) minicolumns path false))))

(defn- perfect-steps
  "Sensations a perfect observer needs until one [thing position] fits."
  [things path]
  (let [maps (mapv #(into {} %) things)
        starts (for [t (range (count things)) p (keys (maps t))] [t p])
        origin (first (first path))]
    (loop [i 0 fits starts]
      (when (< i (count path))
        (let [[to feature] (nth path i)
              delta (mapv - to origin)
              fits (filterv (fn [[t p]] (= feature ((maps t) (mapv + p delta)))) fits)]
          (if (= 1 (count fits)) (inc i) (recur (inc i) fits)))))))

(def ^:private modules 20)

(defn- world [seed n pool]
  (let [r (rng/make-rng seed)
        things (make-things r n pool)
        minicolumns (vec (repeatedly pool #(vec (sort (rng/sample-indices r 150 10)))))
        column (lc/make-column {:modules (lc/grid-configs {:modules modules :cells-per-axis 10
                                                           :scale 40.0})
                                :seed seed})
        [column known] (learn-things column minicolumns things)]
    {:r r :things things :minicolumns minicolumns :column column :known known}))

(deftest things-are-recognized-almost-as-fast-as-possible
  (let [{:keys [r things minicolumns column known]} (world 1 30 30)
        results (vec (for [i (range (count things))
                           :let [path (rng/sample-vector r (things i) 10)]]
                       [(steps-to-recognize column minicolumns path (known i))
                        (perfect-steps things path)]))
        solved (filter (fn [[a b]] (and a b)) results)
        mean (fn [f] (/ (reduce + (map f solved)) (double (count solved))))]
    (println "location column: sensations" (mean first) "perfect observer" (mean second)
             "recognized" (count (filter first results)) "of" (count results))
    (is (= 30 (count (filter first results))))
    (is (every? (fn [[a b]] (>= a b)) solved) "never surer than the evidence allows")
    (is (> 0.5 (- (mean first) (mean second))))))

(deftest a-moved-location-predicts-what-is-there
  (let [{:keys [things minicolumns column]} (world 2 10 10)
        thing (things 3)
        path (vec thing)
        steps (vec (visit (lc/reset column) minicolumns path false))]
    (is (not (lc/predicted? (first steps))) "nothing known yet: a surprise")
    (is (every? lc/predicted? (rest steps)))
    (testing "a feature that is not there is a surprise"
      (let [[[at _] [to feature]] (take-last 2 path)
            there (lc/move (nth steps 8) (mapv - to at))
            other (first (remove #{feature} (range 10)))]
        (is (lc/predicted? (lc/sense there (minicolumns feature) false)))
        (is (not (lc/predicted? (lc/sense there (minicolumns other) false))))))))

(deftest the-way-taken-does-not-matter
  (let [{:keys [minicolumns column]} (world 3 3 10)
        start (lc/start-frame column)
        go (fn [ds] (vec (lc/location-cells (reduce lc/move start ds))))]
    (is (= (go [[10.0 0.0] [0.0 20.0]]) (go [[0.0 20.0] [10.0 0.0]]) (go [[10.0 20.0]])))
    (is (= (go []) (go [[13.0 7.0] [-13.0 -7.0]])))
    (is (not= (go []) (go [[10.0 0.0]])))
    (is (= 10 (count (minicolumns 0))))))

(deftest a-copy-carries-on-the-same
  (let [{:keys [things minicolumns column]} (world 4 3 10)
        copy (arrays/clone-value column)
        play (fn [c] (mapv (fn [c] [(vec (lc/feature-cells c)) (vec (lc/location-cells c))])
                           (visit (lc/start-frame c) minicolumns (things 0) true)))]
    (is (= (play column) (play copy)))))
