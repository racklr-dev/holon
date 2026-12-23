(ns holon.columns.frame-column-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.arrays :as arrays]
            [holon.columns.column-pooler :as cp]
            [holon.columns.frame-column :as fc]
            [holon.columns.location-column :as lc]
            [holon.rng :as rng]))

(defn- make-thing [r pool]
  (mapv (fn [square] [[(+ 5.0 (* 10.0 (quot square 4))) (+ 5.0 (* 10.0 (rem square 4)))]
                      (rng/next-int! r pool)])
        (rng/sample-indices r 16 10)))

(defn- visit [c minicolumns path opts]
  (rest (reductions (fn [c [[from _] [to feature]]]
                      (fc/sense (if from (fc/move c (mapv - to from)) c)
                                (minicolumns feature) opts))
                    c (map vector (cons nil path) path))))

(defn- world
  "`rooms` rooms with `per-room` things each, whose features come from a pool
  of `pool`. The agent is told which room it is in."
  [seed rooms per-room pool]
  (let [r (rng/make-rng seed)
        bits (fn [n k] (vec (sort (rng/sample-indices r n k))))
        minicolumns (vec (repeatedly pool #(bits 150 10)))
        room-cells (vec (repeatedly rooms #(bits 4096 40)))
        things (vec (for [room (range rooms) _ (range per-room)]
                      {:room room :path (make-thing r pool)}))
        start (fc/make-frame-column {:location {:modules (lc/grid-configs
                                                          {:modules 20 :cells-per-axis 10 :scale 40.0})}
                                     :seed seed})
        [column known] (reduce (fn [[c known] {:keys [room path]}]
                                 (let [c (last (visit (fc/start-thing c) minicolumns path
                                                      {:parent (room-cells room) :learn? true}))]
                                   [c (conj known (fc/thing-cells c))]))
                               [start []] things)]
    {:r r :minicolumns minicolumns :rooms room-cells :things things :column column :known known}))

(defn- names
  "Which known things the column takes this for."
  [{:keys [known]} c]
  (set (keep-indexed (fn [i cells] (when (<= 0.9 (cp/overlap (:things c) cells)) i)) known)))

(defn- looks-needed
  "Looks until only the right thing is left, for good. Nil if that fails."
  [w i path opts]
  (let [right (mapv #(= #{i} (names w %))
                    (visit (fc/reset (:column w)) (:minicolumns w) path opts))
        wrong (count (drop-while true? (rseq right)))]
    (when (peek right) (inc wrong))))

(defn- perfect-looks
  "The same for an observer that keeps an exact list of `candidates`."
  [things candidates path]
  (let [maps (into {} (map (fn [t] [t (into {} (:path (things t)))])) candidates)
        origin (first (first path))]
    (loop [i 0 fits (for [[t m] maps p (keys m)] [t p])]
      (when (< i (count path))
        (let [[to feature] (nth path i) delta (mapv - to origin)
              fits (filterv (fn [[t p]] (= feature ((maps t) (mapv + p delta)))) fits)]
          (if (= 1 (count (distinct (map first fits)))) (inc i) (recur (inc i) fits)))))))

(deftest the-parent-frame-makes-common-features-usable
  (let [{:keys [r rooms things] :as w} (world 1 10 10 10)
        tries (vec (for [i (range 0 100 4) :let [path (rng/sample-vector r (:path (things i)) 10)
                                                 room (:room (things i))]]
                     [(looks-needed w i path {:parent (rooms room) :learn? false})
                      (perfect-looks things (filter #(= room (:room (things %))) (range 100)) path)
                      (looks-needed w i path {:learn? false})]))
        solved (fn [f] (count (filter f tries)))
        mean (fn [f] (/ (reduce + (keep f tries)) (double (max 1 (solved f)))))]
    (println "frame column, 100 places per feature: with parent" (solved first) "of" (count tries)
             "in" (mean first) "looks, perfect observer" (solved second) "in" (mean second)
             "looks, without parent" (solved #(nth % 2)))
    (is (<= (* 0.95 (count tries)) (solved first)))
    (is (> (solved first) (solved #(nth % 2))) "the parent is what makes it work")))

(deftest a-thing-is-known-again-in-another-parent
  (let [{:keys [minicolumns rooms things known] :as w} (world 2 4 5 20)
        elsewhere (rooms 3)
        look (fn [c i] (last (visit (fc/reset c) minicolumns (:path (things i))
                                    {:parent elsewhere :learn? false})))
        share (fn [c i] (/ (count (filter (set (cp/expected (:things c) [elsewhere])) (known i))) 40.0))
        moved (range 0 15)]
    (is (every? #(= #{%} (names w (look (:column w) %))) moved)
        "recognized where it was never seen")
    (is (every? #(:out-of-place? (look (:column w) %)) moved) "and noticed as unusual there")
    (is (not-any? #(:out-of-place? (look (:column w) %)) (range 15 20)))
    (testing "after one look there, it is expected there too"
      (let [cup 0
            _ (is (> 0.5 (share (:column w) cup)))
            learned (fc/sense (look (:column w) cup) (minicolumns (second (peek (:path (things cup)))))
                              {:parent elsewhere :learn? true})]
        (is (= (set (known cup)) (set (fc/thing-cells learned))) "without becoming a new thing")
        (is (<= 0.9 (share learned cup)))))))

(deftest a-copy-carries-on-the-same
  (let [{:keys [minicolumns rooms things column]} (world 3 2 2 10)
        copy (arrays/clone-value column)
        play (fn [c] (mapv fc/thing-cells
                           (visit (fc/start-thing c) minicolumns (:path (things 0))
                                  {:parent (rooms 1) :learn? true})))]
    (is (= (play column) (play copy)))))
