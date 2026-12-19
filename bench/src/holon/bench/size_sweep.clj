(ns holon.bench.size-sweep
  "Synthetic sequence/association size-sweep tasks driven by holon.sweep and
  holon.telemetry. The sequence task is a capacity-limited context recall
  task with fixed context encodings and varied cells-per-column; the
  association task is a fixed small pattern-separation smoke check. Seeds,
  budget and task definitions stay fixed across sizes; reports performance,
  utilization, state size and paired comparisons. Informational only."
  (:require [clojure.java.io :as io]
            [clojure.string :as str]
            [holon.columns.spatial-pooler :as sp]
            [holon.columns.temporal-memory :as tm]
            [holon.rng :as rng]
            [holon.sdr :as sdr]
            [holon.sweep :as sweep]
            [holon.telemetry :as tel]))

(set! *unchecked-math* true)

(defn- context-sdrs
  "Fixed deterministic context SDRs for the capacity-limited recall task."
  [columns n width]
  (let [r (rng/make-rng 123)]
    (mapv (fn [_]
            (long-array (vec (sort (distinct (rng/sample-indices r (long columns)
                                                        (long width)))))))
          (range (long n)))))

(defn- predicted-columns [model]
  (let [cpc (long (tm/get-cells-per-column model))]
    (set (for [c (tm/get-next-predicted-cells model)]
           (quot (long c) cpc)))))

(defn sequence-trial
  "Capacity-limited context recall task: contexts C_i are fixed random
  5-column SDRs; every episode trains [C_i, mid, C_i] with a fixed 5-column
  mid symbol (mid is shared by all contexts). At evaluation, after C_i and
  mid, prediction precision is the fraction of next-step predicted columns
  that belong to C_i (hit rate records whether C_i is fully contained).
  Features/task/contexts are fixed across sizes; varying cells-per-column
  changes how many context transitions the shared mid columns can separate.
  Returns metrics, telemetry snapshot and state bytes."
  [{:keys [columns cells-per-column] :or {columns 64 cells-per-column 4}}
   seed & {:keys [epochs contexts width]
           :or {epochs 15 contexts 20 width 5}}]
  (let [cfg {:column-count (long columns)
             :cells-per-column (long cells-per-column)
             :min-threshold 3 :activation-threshold 3
             :reduced-basal-threshold 3 :sample-size 10
             :initial-permanence 0.21 :connected-permanence 0.5
             :permanence-increment 0.1 :permanence-decrement 0.02
             :seed (long seed) :apical-input-size 0}
        contexts (context-sdrs columns contexts width)
        mid (long-array (vec (range (min (long width) (long columns)))))
        seqs (mapv (fn [c] [c mid c]) contexts)
        train (reduce (fn [m _]
                        (reduce (fn [m [a b c]]
                                  (let [m (tm/reset m)
                                        m (tm/compute m a nil nil true)
                                        m (tm/compute m b nil nil true)
                                        m (tm/compute m c nil nil true)]
                                    m))
                                m seqs))
                      (tm/sequence-memory cfg) (range (long epochs)))
        results (for [c contexts]
                  (let [m (tm/reset train)
                        m (tm/compute m c nil nil false)
                        m (tm/compute m mid nil nil false)
                        pc (predicted-columns m)
                        want (set (vec c))
                        matched (count (filter want pc))
                        precision (/ (double matched)
                                     (double (max 1 (count pc))))
                        hit? (every? pc want)]
                    {:precision precision :hit? hit?}))
        n (max 1 (count results))
        precision (/ (reduce + 0.0 (map :precision results)) (double n))
        hit-rate (/ (double (count (filter :hit? results))) (double n))
        snap (tel/temporal-memory-snapshot train)]
    {:metrics {:precision precision
               :hit-rate hit-rate
               :burst-rate (get-in snap [:activity :burst-rate])
               :used-cells (:used-cells snap)
               :unused-cells (:unused-cells snap)
               :dead-cells (:dead-cells snap)
               :live-synapses (get-in snap [:connections :basal :capacities :live-synapses])}
     :snapshot snap
     :snapshots {:temporal-memory snap}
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
                       :proximal {:max-synapse-count 64 :stimulus-threshold 2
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
     :snapshots {:spatial-pooler snap}
     :telemetry snap
     :state-bytes (:state-bytes snap)}))

(def default-configs
  "Fixed 64-column context encoding; vary only cells-per-column so the task
  features stay fixed while TM cell capacity changes."
  (vec (for [k [4 8 16 32]]
         {:size (* 64 k) :columns 64 :cells-per-column k})))

(def default-sp-configs
  [{:size 32 :columns 32} {:size 64 :columns 64} {:size 128 :columns 128}])

(defn entry-healthy?
  "Sweep health predicate: every seed's snapshots must pass
  holon.telemetry/health-assessment (no under-capacity/burst/dead/saturation
  pressure; unused headroom is allowed)."
  [entry]
  (tel/healthy-snapshots? (:full-snapshots entry)))

(defn run-sequence-sweep
  [{:keys [configs seeds epochs metric margin]
    :or {configs default-configs seeds [1 2 3] epochs 15
         metric :precision margin 0.0}}]
  (let [configs (vec configs)
        sw (sweep/run-sweep
            {:configs configs
             :seeds seeds
             :run-fn (fn [cfg s]
                       (sequence-trial cfg s :epochs epochs))})
        sum (sweep/summarize-sweep
             sw {:primary-metric metric
                 :metrics [:precision :hit-rate :burst-rate :used-cells
                           :unused-cells :dead-cells :live-synapses]
                 :margin margin :seed 20261217 :reps 2000
                 :baseline-config (first configs)
                 :entry-healthy-fn entry-healthy?})]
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
                 :entry-healthy-fn entry-healthy?})]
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
        epochs (if (:epochs opts) (parse-long (:epochs opts)) 15)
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
