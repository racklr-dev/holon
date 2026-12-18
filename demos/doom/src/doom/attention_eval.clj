(ns doom.attention-eval
  "Evaluate attention focus against goal relevance from JSONL agent traces.

  Trace rows carry the present item ids, item saliences, focus ids and
  drives. For each decision with a positive drive whose target category is
  present, compare whether the attention focus contains an item of that
  target category against (a) top-K bottom-up saliency alone and (b) a
  random K-subset of the present items (exact expected hit probability)."
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]
            [clojure.set :as set]
            [clojure.string :as str]))

(def need->category
  {"health" "health"
   "ammo" "ammo"
   "threat" "enemy"
   "aim" "enemy"})

(defn- nm [x] (if (keyword? x) (name x) (str x)))

(defn item-category [id-str]
  (let [s (nm id-str)
        i (str/index-of s "-")]
    (if i (subs s 0 i) s)))

(defn- comb [n k]
  (let [n (long n) k (long k)]
    (cond
      (or (neg? k) (> k n)) 0.0
      :else
      (let [k (min k (- n k))]
        (loop [i 0 acc 1.0]
          (if (< i k)
            (recur (inc i) (* acc (/ (double (- n i)) (double (inc i)))))
            acc))))))

(defn chance-hit [n-items n-target k]
  (let [n (long n-items) nt (long n-target) k (min (long k) n)]
    (if (or (<= n 0) (<= nt 0) (<= k 0))
      0.0
      (- 1.0 (/ (comb (- n nt) k) (comb n k))))))

(defn target-category [{:keys [drives]}]
  (let [entries (remove (fn [[_ v]] (<= (double v) 0.0)) drives)
        [need _] (when (seq entries)
                   (apply max-key (fn [[_ v]] (double v)) entries))]
    (get need->category (nm need))))

(defn row-metrics [row budget]
  (when-let [target (target-category row)]
    (let [items (vec (:items row))
          saliences (:item-saliences row {})
          n (count items)
          present (set items)
          focused (filter present (or (:selected row) (:focus row)))
          target-items (filter #(= target (item-category %)) items)
          n-target (count target-items)]
      (when (pos? n-target)
        (let [k (min (long budget) n)
              top-items (->> items
                             (sort-by (fn [id] [(- (double (get saliences (nm id) 0.0)))
                                                (str id)]))
                             (take k))
              top-cats (set (map item-category top-items))
              focus-cats (set (map item-category focused))]
          {:target target
           :n-items n
           :n-target n-target
           :budget k
           :selective? (> n k)
           :hit (contains? focus-cats target)
           :saliency-hit (contains? top-cats target)
           :chance (chance-hit n n-target k)
           :focus-fraction (if (pos? n)
                             (/ (double (count focused)) (double n))
                             0.0)})))))

(defn- stats [ms]
  (let [n (count ms)]
    {:n n
     :hit-rate (if (pos? n) (/ (double (count (filter :hit ms))) (double n)) 0.0)
     :saliency-hit-rate (if (pos? n) (/ (double (count (filter :saliency-hit ms))) (double n)) 0.0)
     :chance-hit-rate (if (pos? n) (/ (reduce + 0.0 (map :chance ms)) (double n)) 0.0)
     :mean-focus-fraction (if (pos? n) (/ (reduce + 0.0 (map :focus-fraction ms)) (double n)) 0.0)}))

(defn selection-diff-row
  "Selection coverage for one trace row regardless of drive: did the actual
  encoded selection differ from the set of present items?"
  [row]
  (let [items (vec (or (:items row) []))
        present (set items)
        selected (vec (or (:selected row) (:focus row) []))
        selected-set (set selected)
        diff? (or (not= selected-set present)
                  (not= (count selected) (count items)))
        missing (count (set/difference present selected-set))]
    {:diff (if diff? 1 0)
     :present (count items)
     :selected (count selected)
     :missing missing}))

(defn selection-diff-stats [rows]
  (let [rs (mapv selection-diff-row rows)
        n (count rs)
        diffs (reduce + 0 (map :diff rs))
        max-present (reduce max 0 (map :present rs))
        max-missing (reduce max 0 (map :missing rs))]
    {:n n
     :diff diffs
     :diff-rate (if (pos? n) (/ (double diffs) (double n)) 0.0)
     :max-present max-present
     :max-missing max-missing}))

(defn summarize-rows [rows budget]
  (let [ms (vec (keep #(row-metrics % budget) rows))
        selective (filter :selective? ms)]
    (assoc (stats ms)
           :selective (stats selective)
           :selection-diff (selection-diff-stats rows))))

(defn read-jsonl [path]
  (with-open [r (io/reader path)]
    (vec (keep (fn [line]
                 (when-not (str/blank? line)
                   (json/read-str line :key-fn keyword)))
               (line-seq r)))))

(defn summarize-trace [rows budget]
  (let [by-scn (group-by :scenario rows)]
    (into (sorted-map)
          (for [[scn rs] by-scn]
            [scn (summarize-rows rs (long budget))]))))

(defn -main [& args]
  (let [paths (filter #(not (str/starts-with? % "--")) args)
        budget (or (some (fn [a] (when (str/starts-with? a "--budget=")
                                   (parse-long (subs a 9)))) args) 6)
        rows (vec (mapcat read-jsonl paths))]
    (doseq [[scn m] (summarize-trace rows budget)]
      (println (format "%-18s n %d focus-hit %.3f saliency-only %.3f chance %.3f focus-items %.2f"
                       (name scn) (long (:n m))
                       (double (:hit-rate m)) (double (:saliency-hit-rate m))
                       (double (:chance-hit-rate m))
                       (double (:mean-focus-fraction m))))
      (when-let [s (:selective m)]
        (println (format "  selective (n>budget) n %d focus-hit %.3f saliency-only %.3f chance %.3f focus-items %.2f"
                         (long (:n s))
                         (double (:hit-rate s)) (double (:saliency-hit-rate s))
                         (double (:chance-hit-rate s))
                         (double (:mean-focus-fraction s)))))
      (when-let [sd (:selection-diff m)]
        (println (format "  selection-diff (all rows) n %d diff %d (%.3f) max-present %d max-missing %d"
                         (long (:n sd)) (long (:diff sd))
                         (double (:diff-rate sd))
                         (long (:max-present sd))
                         (long (:max-missing sd))))))))
