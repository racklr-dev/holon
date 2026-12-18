(ns holon.spatial.eval
  "S1 evaluation harness: held-out-edge exclusion, E1/E2/E3 and shared
  bootstrap/budget helpers. E4 Doom lives in doom.spatial-eval."
  (:require [holon.rng :as rng]
            [holon.spatial :as spatial]))

(def eval-seed 20261219)
(def boot-seed 20261217)
(def boot-reps 10000)

(defn- canonical-pair [a b]
  (let [a (long a) b (long b)] [(min a b) (max a b)]))

(defn eval-training-data
  "Build hint/temporal affinity sources with every held-out edge zeroed from
  ALL sources before combining, renormalized, diagonal 1. Returns
  {:sources :combined-sources :combined :held-out}."
  [ids channels held]
  (let [ids (vec ids)
        idx (into {} (for [i (range (count ids))] [(nth ids i) i]))
        held-pairs (set (map (fn [[a b]]
                               (canonical-pair (get idx a 0) (get idx b 0)))
                             held))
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
    {:sources srcs :combined-sources (:A comb) :combined comb
     :held-out held-pairs}))

(defn eval-layout
  "Layout for an evaluation arm with held-out-edge exclusion.
  mode: :temporal-only :hints-only :combined :random :scrambled."
  ([ids channels held mode] (eval-layout ids channels held mode {}))
  ([ids channels held mode opts]
   (case mode
     :random (spatial/random-layout ids (assoc opts :seed (or (:seed opts) eval-seed)))
     :scrambled
     (let [h (spatial/parse-hints (or (:hints channels) {}))
           sh (if (seq h) (spatial/scramble-hints h (or (:seed opts) eval-seed)) {})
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
                                 :weights spatial/source-weights} opts)))))

(defn control-exclusion-check
  "Mechanical check random/scrambled controls use the same exclusion."
  [ids hints steps held]
  (let [ids (vec ids)
        idx (into {} (for [i (range (count ids))] [(nth ids i) i]))
        held-pairs (set (map (fn [[a b]]
                               (canonical-pair (get idx a 0) (get idx b 0)))
                             held))
        zero? (fn [srcs]
                (every? true?
                        (for [k (keys srcs) [i j] held-pairs]
                          (= 0.0 (double (spatial/affinity-value (get srcs k) i j))))))
        sh (if (seq hints) (spatial/scramble-hints hints eval-seed) {})
        d-scr (eval-training-data ids {:hints sh :temporal-steps steps} held)
        d-rand (eval-training-data ids {:hints hints :temporal-steps steps} held)]
    {:random-same-exclusion? (and (zero? (:sources d-rand))
                                  (zero? {:c (:combined-sources d-rand)}))
     :scrambled-same-exclusion? (zero? (:sources d-scr))}))

(defn- mean [xs]
  (if (seq xs) (/ (reduce + 0.0 (map double xs)) (double (count xs))) 0.0))

(defn- quantile-doubles [^doubles sorted ^double p]
  (let [n (alength sorted)]
    (aget sorted (max 0 (min (dec n) (long (Math/floor (* p (dec n)))))))))

(defn paired-ci [a b]
  (let [diffs (mapv - a b)
        n (count diffs)
        g (rng/make-rng boot-seed)
        boots (double-array boot-reps)]
    (dotimes [i boot-reps]
      (let [s (loop [k 0 acc 0.0]
                (if (< k n)
                  (recur (inc k) (+ acc (double (nth diffs (rng/next-int! g n)))))
                  acc))]
        (aset boots i (/ s (double n)))))
    (java.util.Arrays/sort boots)
    {:mean (mean diffs)
     :lo (quantile-doubles boots 0.025)
     :hi (quantile-doubles boots 0.975)
     :per-seed diffs :reps boot-reps :seed boot-seed}))

;; --- E1 association quality ---------------------------------------------------

(defn- e1-dataset [seed]
  (let [n 32
        ids (mapv #(keyword (str "n" %)) (range n))
        ring (vec (for [i (range n)] [(nth ids i) (nth ids (mod (inc i) n))]))
        held (vec (keep-indexed (fn [i e] (when (zero? (mod i 4)) e)) ring))
        hints {:relations (mapv (fn [[a b]] {:a a :b b :weight 1.0 :kind :ring})
                                ring)}
        r (rng/make-rng (+ 1000 seed))
        perm (rng/permutation (rng/make-rng (+ 2000 seed)) n)
        seq-nodes (vec (for [_ (range 180)] (nth ids (aget perm (rng/next-int! r n)))))]
    {:ids ids :held held :hints hints :steps (mapv vector seq-nodes)
     :positives (vec (for [[a b] held
                           :let [ia (.indexOf ^java.util.List ids a)
                                 ib (.indexOf ^java.util.List ids b)]]
                       [ia ib]))
     :negatives (vec (for [[ia ib] (for [[a b] held
                                         :let [ia (.indexOf ^java.util.List ids a)
                                               ib (.indexOf ^java.util.List ids b)]]
                                     [ia ib])
                           k [1 2 3]]
                       [(mod (+ (long ia) (* k 5)) n)
                        (mod (+ (long ib) (* k 7)) n)]))}))

(defn- auc-and-p10 [layout ids pos neg]
  (let [sc (fn [i j] (- (double (spatial/layout-hop-distance layout
                                                             (nth ids i) (nth ids j)))))
        ps (mapv (fn [[i j]] (sc i j)) pos)
        ns (mapv (fn [[i j]] (sc i j)) neg)
        all (vec (concat ps ns))
        npos (count ps) nneg (count ns)
        order (vec (sort-by (fn [[idx s]] [(- (double s)) idx])
                            (map-indexed vector all)))
        rank (double-array (count all))]
    (doseq [r (range (count order))]
      (aset rank (long (first (nth order r))) (double r)))
    (let [auc (if (and (pos? npos) (pos? nneg))
                (/ (- (reduce + 0.0 (for [i (range npos)] (aget rank i)))
                      (/ (* npos (dec npos)) 2.0))
                   (* npos nneg))
                0.0)
          top10 (take 10 (sort-by #(aget rank %) (range (count all))))
          p10 (/ (double (count (filter #(< % npos) top10)))
                 (double (max 1 (count top10))))]
      {:auc auc :precision-at-10 p10})))

(defn run-e1
  ([] (run-e1 "results/spatial-s1" {}))
  ([out-dir _]
   (let [arms [:temporal-only :hints-only :combined :random :scrambled]
         seeds [1 2 3 4 5]
         rows (vec (for [seed seeds
                         :let [ds (e1-dataset seed)]
                         arm arms
                         :let [l (eval-layout (:ids ds)
                                              {:hints (:hints ds)
                                               :temporal-steps (:steps ds)}
                                              (vec (:held ds)) arm {})
                               m (auc-and-p10 l (:ids ds)
                                               (:positives ds) (:negatives ds))]
                         :let [r (spatial/runtime-table-bytes l)]]
                     {:experiment "E1" :seed seed :arm (name arm)
                      :auc (double (:auc m))
                      :precision-at-10 (double (:precision-at-10 m))
                      :n (:n l) :L (:L l) :occupancy (double (:occupancy l))
                      :collision-displaced (:collision-displaced l)
                      :source-shares (:source-shares l)
                      :runtime-table-bytes r}))
         sc (fn [arm] (mapv (fn [s]
                              (double (:auc (first (filter #(and (= arm (:arm %))
                                                                (= s (:seed %))) rows)))))
                            seeds))
         comb (sc "combined") rnd (sc "random") temp (sc "temporal-only")
         c-r (paired-ci comb rnd) c-t (paired-ci comb temp)
         gates {:combined-beats-random (pos? (double (:lo c-r)))
                :combined-beats-temporal-only (pos? (double (:lo c-t)))}]
     {:experiment "E1" :rows rows
      :contrasts {:combined-random c-r :combined-temporal c-t}
      :arm-mean-auc (into {} (for [a (map name arms)]
                               [a (mean (for [r rows :when (= a (:arm r))] (:auc r)))]))
      :gates gates :all-gates (every? true? (vals gates))})))

