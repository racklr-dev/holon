(ns doom.spatial-eval
  "S1 E1-E5 evaluation runner. Artifacts under results/spatial-s1."
  (:require [clojure.data.json :as json]
            [clojure.set :as set]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [doom.agent :as agent]
            [doom.classify :as classify]
            [doom.env :as denv]
            [doom.run :as run]
            [doom.scenarios :as sc]
            [doom.spatial-tracker :as st]
            [holon.agent.env :as env]
            [holon.agent.loop :as loop]
            [holon.rng :as rng]
            [holon.spatial :as spatial]
            [holon.spatial.eval :as se]))

(def out-dir "results/spatial-s1")
(def seeds [1 2 3 4 5])
(def episodes 12)

(defn- wjsonl! [p rows]
  (io/make-parents p)
  (spit p (str (str/join "\n" (map json/write-str rows)) "\n")))

(defn- write-edn! [p v] (io/make-parents p) (spit p (pr-str v)))

;; --- E2 ----------------------------------------------------------------------
(defn- graph-family [fam]
  (let [ids (fn [i] (keyword (str "t" i)))]
    (case fam
      :ring {:n 16 :edges (vec (for [i (range 16)] [(ids i) (ids (mod (inc i) 16))]))}
      :torus {:n 16 :edges (vec (distinct
                                 (concat
                                  (for [r (range 4) c (range 4)]
                                    [(ids (+ (* r 4) c)) (ids (+ (* r 4) (mod (inc c) 4)))])
                                  (for [r (range 4) c (range 4)]
                                    [(ids (+ (* r 4) c)) (ids (+ (* (mod (inc r) 4) 4) c))]))))}
      :tree {:n 15 :edges (vec (for [i (range 7) :let [l (+ (* 2 i) 1) r (+ (* 2 i) 2)]
                                     :when (< l 15)]
                                 [(ids i) (ids l)]))}
      :clusters {:n 15 :edges (vec (distinct
                                    (concat
                                     (for [i (range 5)] [(ids i) (ids (mod (inc i) 5))])
                                     (for [i (range 5 10)] [(ids i) (ids (+ 5 (mod (- i 5 1) 5)))])
                                     (for [i (range 10 15)] [(ids i) (ids (+ 10 (mod (- i 10 1) 5)))])
                                     [[(ids 0) (ids 5)] [(ids 5) (ids 10)] [(ids 0) (ids 10)]])))})))

(defn- norm-edge [a b] (let [sa (pr-str a) sb (pr-str b)] (if (neg? (compare sa sb)) [a b] [b a])))

(defn- e2-run [id]
  (let [fams [:ring :torus :tree :clusters]
        arms [:hybrid :p1-k0 :p1-k1 :p2-k0 :random-p1-k0 :scrambled-p1-k0]
        rows (vec
              (for [seed seeds fam fams arm arms]
                (let [{:keys [n edges]} (graph-family fam)
                      ids (mapv #(keyword (str "t" %)) (range n))
                      es (vec (distinct (map (fn [[a b]] (norm-edge a b)) edges)))
                      held (vec (keep-indexed (fn [i e] (when (zero? (mod i 5)) e)) es))
                      held-set (set held)
                      non-held (vec (remove held-set es))
                      adj (reduce (fn [m [a b]] (-> m (update a (fnil conj []) b)
                                                    (update b (fnil conj []) a))) {} non-held)
                      r (rng/make-rng (+ 4000 seed (* 17 (.indexOf fams fam))))
                      walk (loop [k 0 cur (first ids) out []]
                             (if (< k 220)
                               (let [nb (vec (get adj cur []))]
                                 (if (seq nb)
                                   (let [nx (nth nb (rng/next-int! r (count nb)))]
                                     (recur (inc k) nx (conj out cur)))
                                   (recur (inc k) (first ids) (conj out cur))))
                               out))
                      steps (mapv vector walk)
                      visits (frequencies walk)
                      seen-edges (vec (distinct (for [i (range (dec (count walk)))]
                                                  [(nth walk i) (nth walk (inc i))])))
                      zero-edges (vec (for [[a b] held
                                            :when (and (pos? (get visits a 0))
                                                       (pos? (get visits b 0)))]
                                        [a b]))
                      hints {:relations (mapv (fn [[a b]] {:a a :b b :weight 1.0 :kind :graph})
                                              non-held)
                             :groups (into {} (for [g (range 4)]
                                                [(keyword (str "g" g))
                                                 (vec (for [i (range n) :when (= g (mod i 4))]
                                                        (nth ids i)))]))}
                      layout (case arm
                               :random-p1-k0 (spatial/random-layout ids {:seed se/eval-seed})
                               :scrambled-p1-k0 (se/eval-layout ids {:hints hints :temporal-steps steps} held :scrambled {})
                               (se/eval-layout ids {:hints hints :temporal-steps steps} held :combined {}))
                      where-opts (case arm :p1-k0 [1 0] :p1-k1 [1 1] :p2-k0 [2 0]
                                       :random-p1-k0 [1 0] :scrambled-p1-k0 [1 0] nil)
                      where-tok (when where-opts
                                  (into {} (for [t ids]
                                             [t (set (map first (:support
                                                                 (spatial/where-block layout [t]
                                                                   {:parent-resolution (first where-opts)
                                                                    :k (second where-opts)}))))])))
                      train-counts (reduce (fn [m [a b]] (update-in m [a b] (fnil inc 0))) {} seen-edges)
                      pred (fn [u]
                             (let [cnts (get train-counts u {})
                                   scores (for [v ids
                                                :let [base (double (get cnts v 0))
                                                      wadd (if where-tok
                                                             (* 0.5 (double (count (set/intersection
                                                                                    (get where-tok u #{})
                                                                                    (get where-tok v #{})))))
                                                             0.0)
                                                      tot (+ base wadd)]
                                                :when (> tot 0.0)]
                                            [v tot])]
                               (when (seq scores)
                                 (first (sort-by (fn [[v sc]] [(- sc) (pr-str v)]) scores)))))
                      seen-ok (count (for [[u v] seen-edges :when (= v (first (pred u)))] 1))
                      zero-ok (count (for [[u v] zero-edges :when (= v (first (pred u)))] 1))
                      bins (into {} (for [[lab lo hi] [[1 1 1] [2 2 3] [4 4 7] [8 8 999]]]
                                      (let [es (filter (fn [[u _]]
                                                         (let [vv (get visits u 0)]
                                                           (and (>= vv lo) (<= vv hi))))
                                                       zero-edges)]
                                        [lab {:n (count es)
                                              :acc (if (seq es)
                                                     (/ (double (count (for [[u v] es
                                                                             :when (= v (first (pred u)))] 1)))
                                                        (double (count es)))
                                                     0.0)}])))]
                  {:experiment "E2" :seed seed :family (name fam) :arm (name arm)
                   :seen-edge-acc (/ (double seen-ok) (double (max 1 (count seen-edges))))
                   :zero-shot-edge-acc (/ (double zero-ok) (double (max 1 (count zero-edges))))
                   :n-zero-edges (count zero-edges) :seen-edges (count seen-edges)
                   :zero-shot-by-revisits bins
                   :n n :L (:L layout) :occupancy (double (:occupancy layout))
                   :collision-displaced (:collision-displaced layout)
                   :runtime-table-bytes (spatial/runtime-table-bytes layout)})))
        sc (fn [arm key]
             (mapv (fn [s]
                     (let [rs (filter #(and (= arm (:arm %)) (= s (:seed %))) rows)]
                       (/ (reduce + 0.0 (map key rs)) (double (max 1 (count rs))))))
                   seeds))
        base (sc "hybrid" :zero-shot-edge-acc)
        prim (sc "p1-k0" :zero-shot-edge-acc)
        ci (se/paired-ci prim base)
        seen-reg (/ (- (reduce + 0.0 (sc "hybrid" :seen-edge-acc))
                       (reduce + 0.0 (sc "p1-k0" :seen-edge-acc)))
                    (double (count seeds)))
        gates {:primary-zero-shot-beats-hybrid (pos? (double (:lo ci)))
               :seen-edge-regression-le-1pp (<= seen-reg 0.01)}]
    {:experiment "E2" :rows rows :contrasts {:p1-k0-minus-hybrid ci}
     :arm-zero-shot-mean (into {} (for [a (map name arms)]
                                    [a (let [v (sc (name a) :zero-shot-edge-acc)]
                                         (/ (reduce + 0.0 (map #(or % 0.0) v)) (double (count v))))]))
     :gates gates :all-gates (every? true? (vals gates))}))

;; --- runner ------------------------------------------------------------------
(defn -main [& _]
  (io/make-parents (str out-dir "/summary.edn"))
  (let [t0 (System/nanoTime)
        e1 (se/run-e1 out-dir {})]
    (write-edn! (str out-dir "/e1.edn") e1)
    (wjsonl! (str out-dir "/e1-trials.jsonl") (:rows e1))
    (println "E1" (:arm-mean-auc e1) (:gates e1))
    (let [e2 (e2-run "x")]
      (write-edn! (str out-dir "/e2.edn") e2)
      (wjsonl! (str out-dir "/e2-trials.jsonl") (:rows e2))
      (println "E2" (:arm-zero-shot-mean e2) (:gates e2))
      (write-edn! (str out-dir "/e12-wall.edn")
                  {:wall-ms (/ (double (- (System/nanoTime) t0)) 1e6)})))
    (flush)
    (System/exit 0))
