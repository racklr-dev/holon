(ns holon.bench.size-sweep
  "Synthetic sequence/association size-sweep tasks driven by holon.sweep and
  holon.telemetry. Holds seeds, budget and feature/task definitions fixed
  across sizes; reports performance, utilization, state size and paired
  comparisons against the size baseline. Informational only."
  (:require [clojure.java.io :as io]
            [clojure.string :as str]
            [holon.columns.spatial-pooler :as sp]
            [holon.columns.temporal-memory :as tm]
            [holon.rng :as rng]
            [holon.sdr :as sdr]
            [holon.sweep :as sweep]
            [holon.telemetry :as tel]))

(set! *unchecked-math* true)

(defn- symbol-sdr
  "Deterministic 4-column symbol code for `columns` columns (disjoint blocks
  for 6 symbols when columns >= 24)."
  ^longs [columns sym]
  (let [c (long columns)
        n (max 4 (quot c 6))
        start (* (long sym) n)
        out (long-array 4)]
    (dotimes [i 4] (aset out i (mod (+ start i) c)))
    (long-array (vec (sort (distinct (vec out)))))))

(defn- seqs []
  [[0 1 2 3] [4 5 0 1] [2 4 1 5] [3 0 5 2] [5 3 2 4]])

(defn- predicted-columns [model]
  (let [cpc (long (tm/get-cells-per-column model))]
    (set (for [c (tm/get-next-predicted-cells model)]
           (quot (long c) cpc)))))

(defn sequence-trial
  "Train/evaluate a TM on the fixed sequence task for one size config/seed.
  Returns metrics, telemetry snapshot and state bytes."
  [{:keys [columns cells-per-column] :or {columns 64 cells-per-column 4}}
   seed & {:keys [epochs] :or {epochs 12}}]
  (let [cfg {:column-count (long columns)
             :cells-per-column (long cells-per-column)
             :min-threshold 2 :activation-threshold 2
             :reduced-basal-threshold 2 :sample-size 8
             :initial-permanence 0.4 :connected-permanence 0.45
             :permanence-increment 0.1 :permanence-decrement 0.02
             :seed (long seed) :apical-input-size 0}
        codes (into {} (for [s (range 6)] [s (symbol-sdr columns s)]))
        train
        (reduce (fn [m _]
                  (reduce (fn [m sq]
                            (let [m (tm/reset m)]
                              (reduce (fn [m sym]
                                        (tm/compute m (get codes sym) nil nil true))
                                      m sq)))
                          m (seqs)))
                (tm/sequence-memory cfg) (range (long epochs)))
        [model correct total bursts]
        (reduce (fn [[m cor tot br] sq]
                  (let [m0 (tm/reset m)]
                    (loop [m m0 xs sq cor cor tot tot br br]
                      (if (seq xs)
                        (let [sym (first xs)
                              nxt (second xs)
                              m (tm/compute m (get codes sym) nil nil false)
                              pred (predicted-columns m)
                              hit? (if nxt
                                     (every? pred (get codes nxt))
                                     true)
                              burst (if nxt
                                      (if hit? 0 1)
                                      0)
                              br (if nxt
                                   (+ br (double (- 1.0
                                                    (if hit? 1.0 0.0))))
                                   br)]
                          (recur m (next xs)
                                 (if nxt (if hit? (inc cor) cor) cor)
                                 (if nxt (inc tot) tot)
                                 br))
                        [m cor tot br]))))
                [train 0 0 0.0] (seqs))
        acc (if (pos? (long total)) (/ (double correct) (double total)) 0.0)
        burst-rate (if (pos? (long total)) (/ (double bursts) (double total)) 0.0)
        snap (tel/temporal-memory-snapshot model)]
    {:metrics {:accuracy acc
               :burst-rate burst-rate
               :used-cells (:used-cells snap)
               :unused-cells (:unused-cells snap)
               :dead-cells (:dead-cells snap)
               :live-synapses (get-in snap [:connections :basal :capacities :live-synapses])}
     :snapshot snap
     :telemetry snap
     :state-bytes (:state-bytes snap)}))

(defn association-trial
  "Train/evaluate a spatial pooler on fixed random association patterns for
  one column count/seed; measures distinct output patterns, collision rate,
  entropy and dead/stalled/always-active columns."
  [{:keys [columns] :or {columns 64}} seed & {:keys [epochs patterns]
                                              :or {epochs 6 patterns 8}}]
  (let [n (long columns)
        p (sp/make-sp {:column-dimensions [n] :input-size 128
                       :activation-level 0.2 :random-seed (long seed)
                       :proximal {:max-synapse-count 32 :stimulus-threshold 2
                                  :perm-connected 0.2 :perm-init 0.3}
                       :duty-cycle-period 50})
        r (rng/make-rng (+ 1000 (long seed)))
        inputs (vec (for [_ (range (long patterns))]
                      (sdr/sdr (rng/sample-indices r 128 16))))
        [p1 recs]
        (reduce (fn [[p acc] _]
                  (reduce (fn [[p acc] x]
                            (let [[p' info] (sp/step! p x true)]
                              [p' (conj acc (tel/spatial-step-telemetry
                                             p' info (count acc)))]))
                          [p acc] inputs))
                [p []] (range (long epochs)))
        used (take-last (long patterns) recs)
        agg (tel/spatial-aggregate used)
        snap (tel/spatial-pooler-snapshot p1)]
    {:metrics {:distinct-patterns (:distinct-patterns agg)
               :pattern-collision-rate (:pattern-collision-rate agg)
               :pattern-entropy (:pattern-entropy agg)
               :never-active (get-in snap [:utilization :never-active])
               :stalled (get-in snap [:utilization :stalled])
               :always-active (get-in snap [:utilization :always-active])}
     :snapshot snap
     :telemetry snap
     :state-bytes (:state-bytes snap)}))

(def default-configs
  (vec (for [c [32 64 128]
             k [4 8]]
         {:size (* c k) :columns c :cells-per-column k})))

(def default-sp-configs
  [{:size 32 :columns 32} {:size 64 :columns 64} {:size 128 :columns 128}])

(defn run-sequence-sweep
  [{:keys [configs seeds epochs metric margin]
    :or {configs default-configs seeds [1 2 3] epochs 12
         metric :accuracy margin 0.0}}]
  (let [configs (vec configs)
        sw (sweep/run-sweep
            {:configs configs
             :seeds seeds
             :run-fn (fn [cfg s]
                       (sequence-trial cfg s :epochs epochs))})
        sum (sweep/summarize-sweep
             sw {:primary-metric metric
                 :metrics [:accuracy :burst-rate :used-cells :unused-cells
                           :live-synapses]
                 :margin margin :seed 20261217 :reps 2000
                 :baseline-config (first configs)
                 :entry-healthy-fn (fn [entry]
                                     (let [snaps (:snapshots entry)
                                           dead (reduce + 0 (map :dead-cells snaps))
                                           saturated (reduce + 0
                                                             (map #(get-in % [:connections :basal :segments :saturated-segments] 0)
                                                                  snaps))]
                                       (and (zero? (long dead))
                                            (zero? (long saturated)))))} )]
    {:schema-version tel/schema-version :kind :sequence-size-sweep
     :sweep sw :summary sum
     :recommendation (sweep/capacity-recommendation sum)}))

(defn run-association-sweep
  [{:keys [configs seeds epochs metric margin]
    :or {configs default-sp-configs seeds [1 2 3] epochs 6
         metric :distinct-patterns margin 0.0}}]
  (let [configs (vec configs)
        sw (sweep/run-sweep
            {:configs configs
             :seeds seeds
             :run-fn (fn [cfg s]
                       (association-trial cfg s :epochs epochs))})
        sum (sweep/summarize-sweep
             sw {:primary-metric metric
                 :metrics [:distinct-patterns :pattern-collision-rate
                           :pattern-entropy :never-active :stalled]
                 :margin margin :seed 20261217 :reps 2000
                 :baseline-config (first configs)
                 :healthy-fn (fn [cfg]
                               (let [rs (filter #(= cfg (:config %)) (:results sw))
                                     snaps (map :snapshot rs)
                                     dead (reduce + 0 (map #(get-in % [:utilization :never-active]) snaps))
                                     cols (* (count rs) (long (:columns cfg)))]
                                 (< (double dead) (* 0.25 (double cols)))))})
        ]
    {:schema-version tel/schema-version :kind :association-size-sweep
     :sweep sw :summary sum
     :recommendation (sweep/capacity-recommendation sum)}))

(defn -main [& args]
  (let [opts (into {} (for [[k v] (partition 2 args)]
                        [(keyword (str/replace k "--" "")) v]))
        out-dir (or (:out-dir opts) "bench/results/size-sweep")
        seed-spec (if (:seeds opts)
                    (mapv parse-long (str/split (:seeds opts) #","))
                    [1 2 3])
        epochs (if (:epochs opts) (parse-long (:epochs opts)) 12)
        seq-res (run-sequence-sweep {:seeds seed-spec :epochs epochs})
        assoc-res (run-association-sweep {:seeds seed-spec
                                          :epochs (max 2 (quot epochs 2))})
        summary {:schema-version tel/schema-version
                 :kind :synthetic-size-sweep-summary
                 :seeds seed-spec
                 :sequence {:summary (:summary seq-res)
                            :recommendation (:recommendation seq-res)}
                 :association {:summary (:summary assoc-res)
                               :recommendation (:recommendation assoc-res)}}]
    (.mkdirs (io/file out-dir))
    (spit (str (io/file out-dir "synthetic-summary.edn")) (str (pr-str summary) "\n"))
    (spit (str (io/file out-dir "sequence-sweep.edn")) (str (pr-str seq-res) "\n"))
    (spit (str (io/file out-dir "association-sweep.edn")) (str (pr-str assoc-res) "\n"))
    (println "sequence recommendation" (pr-str (:recommendation seq-res)))
    (println "association recommendation" (pr-str (:recommendation assoc-res)))
    (println "wrote synthetic sweep to" out-dir)))
