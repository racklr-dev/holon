(ns holon.bench.lattice
  "Lattice scale benchmark: 7.5k-node synthetic hierarchy matching the bnm
  structure shape (countries/subregions/regions/world, rest leaves, dyads,
  actors, pairs, provinces; up to 6 neighbours; country children) for
  create, dense/sparse/realistic observe, restructure/pool and multi-step
  horizon-13 forecasts, plus the 265-node Stage1b subset structure for
  one-step vs horizon-13 per-step cost. Run:

      jolt -A:bench -m holon.bench.lattice"
  (:require [clojure.edn :as edn]
            [holon.lattice.model :as lat]
            [holon.rng :as rng]))

(set! *unchecked-math* true)

(defn stats-us [f warm n]
  (dotimes [_ warm] (f))
  (let [ts (double-array n)]
    (dotimes [i n]
      (let [t0 (System/nanoTime)]
        (f)
        (aset ts i (/ (double (- (System/nanoTime) t0)) 1000.0))))
    (let [sorted (java.util.Arrays/copyOf ts (int n))
          mean (/ (reduce + (vec ts)) (double n))]
      (java.util.Arrays/sort sorted)
      {:min (aget sorted 0) :median (aget sorted (quot n 2)) :mean mean :n n})))

(defn stats-ms [f warm n]
  (let [s (stats-us f warm n)]
    (into {} (for [[k v] s] [k (if (= k :n) v (/ (double v) 1000.0))]))))

(defn row [label {:keys [min median mean]}]
  (println (format "%-58s min %10.2f ms  med %10.2f ms  mean %10.2f ms"
                   label (double min) (double median) (double mean))))

(defn array-bytes [node]
  (let [dcls (Class/forName "[D")
        icls (Class/forName "[I")
        lcls (Class/forName "[J")]
    (reduce (fn [acc [_ v]]
              (cond
                (instance? dcls v) (+ acc (* 8 (alength ^doubles v)))
                (instance? icls v) (+ acc (* 4 (alength ^int-array v)))
                (instance? lcls v) (+ acc (* 8 (alength ^long-array v)))
                :else acc))
            0 node)))

(defn model-array-mb [model]
  (/ (reduce + (map array-bytes (:nodes model))) 1048576.0))

(defn make-structure
  "Synthetic hierarchy with the same shape/counts as the 7530-node Stage 2 D2
  fixture: 5 regions, 25 subregions, 251 countries, 251 rest leaves, 2500
  dyads, 1500 actors, 1500 pairs, 1500 provinces, world."
  []
  (let [r (rng/make-rng 4242)
        regions (mapv #(str "r/" %) (range 5))
        subregions (mapv #(str "s/" %) (range 25))
        countries (mapv #(str "C" %) (range 251))
        rest (mapv #(str % ":*") countries)
        dyads (mapv #(str "D" %) (range 2500))
        actors (mapv #(str "A" %) (range 1500))
        pairs (mapv #(str "P" %) (range 1500))
        provinces (mapv #(str "V" %) (range 1500))
        sub-of (into {} (for [i (range 25)] [(nth subregions i) (nth regions (mod i 5))]))
        country-sub (into {} (for [i (range 251)]
                               [(nth countries i) (nth subregions (mod i 25))]))
        ;; dyads between two countries; actors/provinces groups by country
        dyad-parents (vec (for [i (range 2500)]
                            (let [a (nth countries (mod (* i 7) 251))
                                  b (nth countries (mod (+ (* i 13) 17) 251))]
                              [a (if (= a b) (nth countries (mod (+ i 1) 251)) b)])))
        dyads-by-country (reduce (fn [m [i [a b]]]
                                   (-> m
                                       (update a (fnil conj []) (nth dyads i))
                                       (update b (fnil conj []) (nth dyads i))))
                                 {} (map-indexed vector dyad-parents))
        actor-country (into {} (for [i (range 1500)]
                                 [(nth actors i) (nth countries (mod (* i 17) 251))]))
        actors-by-country (reduce (fn [m a]
                                    (update m (get actor-country a) (fnil conj []) a))
                                  {} actors)
        actor-pairs (vec (for [c countries
                               as [(get actors-by-country c [])]
                               i (range (count as))
                               j (range (inc i) (count as))]
                           [(nth as i) (nth as j)]))
        pair-parents (vec (take 1500 actor-pairs))
        _ (when (< (count pair-parents) 1500)
            (throw (ex-info "not enough actor pairs" {:n (count pair-parents)})))
        pair-by-country (reduce (fn [m [i ps]]
                                  (update m (get actor-country (first ps)) (fnil conj []) (nth pairs i)))
                                {} (map-indexed vector pair-parents))
        ;; provinces per country sequentially
        prov-country (into {} (for [i (range 1500)]
                                [(nth provinces i) (nth countries (mod i 251))]))
        provs-by-country (reduce (fn [m p]
                                   (update m (get prov-country p) (fnil conj []) p))
                                 {} provinces)
        ;; deterministic neighbour sampling via rng without per-call allocation
        nbrs (fn [xs id k]
               (let [n (count xs)]
                 (if (<= n 1)
                   []
                   (let [want (min (long k) (dec n))
                         step (inc (mod (count id) (max 1 (dec n))))
                         start (mod (rng/next-int! r n) n)]
                     (loop [j 0 acc []]
                       (if (< j want)
                         (let [cand (nth xs (mod (+ start (* j step)) n))]
                           (recur (inc j) (if (= cand id) acc (conj acc cand))))
                         (vec (distinct acc))))))))
        countries-by-sub (reduce (fn [m c] (update m (get country-sub c) (fnil conj []) c))
                                 {} countries)
        subs-by-reg (reduce (fn [m s] (update m (get sub-of s) (fnil conj []) s))
                            {} subregions)]
    {:nodes
     (vec
      (concat
       (for [i (range 2500)]
         (let [d (nth dyads i)
               [a b] (nth dyad-parents i)
               pool (get dyads-by-country a [])]
           {:id d :kind :dyad :level 0 :parents [a b]
            :neighbors (nbrs pool d 6) :children []}))
       (for [i (range 1500)]
         (let [p (nth pairs i)
               [a b] (nth pair-parents i)]
           {:id p :kind :pair :level 0 :parents [a b]
            :neighbors (nbrs (get pair-by-country (get actor-country a) []) p 6)
            :children []}))
       (for [r rest]
         (let [c (subs r 0 (- (count r) 2))]
           {:id r :kind :rest :level 0 :parents [c] :neighbors [] :children []}))
       (for [a actors]
         (let [c (get actor-country a)]
           {:id a :kind :actor :level 1 :parents [c]
            :neighbors (nbrs (get actors-by-country c []) a 6) :children []}))
       (for [p provinces]
         (let [c (get prov-country p)]
           {:id p :kind :province :level 1 :parents [c]
            :neighbors (nbrs (get provs-by-country c []) p 6) :children []}))
       (for [i (range 251)]
         (let [c (nth countries i)]
           {:id c :kind :country :level 2 :parents [(get country-sub c)]
            :neighbors (nbrs countries c 6)
            :children (vec (concat [(nth rest i)]
                                   (get dyads-by-country c [])
                                   (get pair-by-country c [])))}))
       (for [s subregions]
         {:id s :kind :subregion :level 3 :parents [(get sub-of s)]
          :neighbors (nbrs subregions s 6)
          :children (vec (get countries-by-sub s []))})
       (for [rg regions]
         {:id rg :kind :region :level 4 :parents ["world"]
          :neighbors (nbrs regions rg 6)
          :children (vec (get subs-by-reg rg []))})
       [{:id "world" :kind :world :level 5 :parents [] :neighbors []
         :children (vec regions)}]))}))

(defn make-obs [model active-fn]
  (let [nodes (:nodes model)
        chosen (active-fn nodes)]
    (into {} (for [id chosen]
               [id (double-array (for [c (range 6)]
                                   (+ 0.5 (double (mod (+ (count id) c) 4)))))]))))

(defn closure-count [model active]
  (let [nodes (:nodes model)
        n (count nodes)
        seen (long-array n)
        idx (:index model)
        chs (mapv (fn [nd] (mapv #(long (idx %)) (:children nd))) nodes)]
    (loop [stack (mapv #(long (idx %)) active) c 0]
      (if (seq stack)
        (let [i (long (peek stack)) st (pop stack)]
          (if (pos? (aget seen i))
            (recur st c)
            (do (aset seen i 1)
                (recur (into st (nth chs i)) (inc c)))))
        c))))

(defn stage1b-structure []
  (:structure
   (edn/read-string (slurp "scripts/bnm-ab/results/gdelt-subset-structure.edn"))))

(defn -main [& _]
  (let [st (make-structure)
        t0 (System/nanoTime)
        m0 (lat/create st {:channels 6})
        create-ms (/ (double (- (System/nanoTime) t0)) 1e6)
        nodes (:nodes st)
        ids (mapv :id nodes)
        by-kind (group-by :kind nodes)
        countries (:country by-kind)
        dyads (:dyad by-kind)
        actors (:actor by-kind)
        provs (:province by-kind)
        world-id (:id (first (:world by-kind)))
        active-small (vec (take 64 (map :id dyads)))
        active-world (vec (concat [world-id]
                                  (take 20 (map :id countries))
                                  (take 30 (map :id dyads))
                                  (take 10 (map :id actors))
                                  (take 10 (map :id provs))))
        mk (fn [active]
             (into {} (for [id active]
                        [id (double-array (for [c (range 6)]
                                            (+ 0.5 (double (mod (+ (count id) c) 4)))))])))
        obs-s (mk active-small)
        obs-w (mk active-world)
        full-obs (into {} (for [id ids]
                            [id (double-array [1.0 0.5 0.2 0.1 0.0 0.0])]))
        ;; new structure for restructure: drop 10 dyads and perturb neighbours
        drop-ids (set (take 10 (map :id dyads)))
        st2 (update st :nodes
                    (fn [ns]
                      (->> ns
                           (remove #(contains? drop-ids (:id %)))
                           (mapv (fn [n]
                                   (if (= (:kind n) :country)
                                     (update n :children #(vec (remove drop-ids %)))
                                     n))))))
        m1 (lat/create st {:channels 6})
        cl-s (closure-count m0 active-small)
        cl-w (closure-count m0 active-world)]
    (println "== lattice 7.5k scale ==")
    (println "nodes" (count nodes) "model node arrays MB" (model-array-mb m0)
             "closure small" cl-s "closure world" cl-w)
    (println (format "%-58s %10.2f ms (cold)" (str "lat/create " (count nodes) " nodes") create-ms))
    (let [r-d (stats-ms #(lat/observe! m1 0 full-obs) 1 3)
          m2 (lat/create st {:channels 6})
          r-s (stats-ms #(lat/observe! m2 1 obs-s {:active active-small}) 3 15)
          m3 (lat/create st {:channels 6})
          r-w (stats-ms #(lat/observe! m3 1 obs-w {:active active-world}) 1 3)
          m4 (lat/create st {:channels 6})
          r-r (stats-ms #(lat/restructure m4 st2) 0 2)]
      (row (str "lat/observe! dense " (count nodes) " nodes") r-d)
      (row (str "lat/observe! sparse 64 active (closure " cl-s ")") r-s)
      (row (str "lat/observe! sparse active 71 incl world (closure " cl-w
                " of " (count nodes) ")") r-w)
      (row "lat/restructure/pool drop 10 dyads" r-r))
    ;; multi-step horizon 13 on the full lattice (subset sims 16, all nodes)
    (let [m (lat/create st {:channels 6})
          h1 (stats-ms #(lat/forecast m {:horizon 13 :sims 16 :seed 3}) 0 1)]
      (row (str "lat/forecast " (count nodes) " nodes horizon13 sims16 (all)") h1))
    ;; forecast worker parallel rows: serial vs explicit/default workers
    (let [m (lat/create st {:channels 6})
          opts {:horizon 13 :sims 16 :seed 3}
          _ (lat/forecast m opts)
          r1 (stats-ms #(lat/forecast m (assoc opts :workers 1)) 0 2)
          r8 (stats-ms #(lat/forecast m (assoc opts :workers 8)) 0 2)
          rdef (stats-ms #(lat/forecast m opts) 0 2)
          speed8 (/ (double (:median r1)) (double (:median r8)))
          speeddef (/ (double (:median r1)) (double (:median rdef)))]
      (row (str "lat/forecast " (count nodes) " nodes horizon13 sims16 workers1") r1)
      (row (str "lat/forecast " (count nodes) " nodes horizon13 sims16 workers8") r8)
      (row (str "lat/forecast " (count nodes) " nodes horizon13 sims16 workers default") rdef)
      (println (format "forecast parallel speedup: workers8 %.2fx, default %.2fx vs workers1 (median)"
                       speed8 speeddef)))
    ;; 265-node Stage1b structure one-step vs horizon13, sims 64
    (let [s1b (stage1b-structure)
          m (lat/create s1b {:channels 6})
          _ (dotimes [t 8]
              (lat/observe! m t (into {} (for [id (map :id (:nodes s1b))]
                                          [id (double-array [1.0 0.5 0.2 0.1 0.0 0.0])]))))
          r1 (stats-ms #(lat/forecast m {:horizon 1 :sims 64 :seed 3}) 1 3)
          r13 (stats-ms #(lat/forecast m {:horizon 13 :sims 64 :seed 3}) 1 2)
          per-step (/ (double (:median r13)) 13.0)
          n1b (count (:nodes s1b))]
      (println "== lattice Stage1b" n1b "nodes horizon benchmark (sims 64) ==")
      (row (str "lat/forecast " n1b " nodes horizon1 sims64") r1)
      (row (str "lat/forecast " n1b " nodes horizon13 sims64") r13)
      (println (format "horizon13 per-step %.2f ms vs one-step %.2f ms -> %.2fx"
                       per-step (double (:median r1))
                       (/ per-step (max 1e-9 (double (:median r1)))))))
    (println "BENCH DONE")))
