(ns holon.bench.hierarchical-inference
  "Stage 4 held-out paired-seed evaluation of the opt-in hierarchical
  inference-mode runtime on deterministic pure-Jolt Doom-shaped tasks
  (:basic, :health_gathering, :defend_the_center) and synthetic wide
  multi-room navigation. Compares the hierarchical path against legacy
  hierarchy, legacy noskill, frozen inference and deterministic random
  controls plus nested placebo/ablation configs via holon.sweep, recording
  paired-seed bootstrap contrasts, latency and capacity diagnostics.

  These are offline task stand-ins using the same scenario ids, needs,
  action groups and sparse-success structure as the Doom adapter; the
  external ViZDoom sidecar is not required or claimed here.

  Runner: jolt -A:bench -m holon.bench.hierarchical-inference [out-dir]."
  (:require [holon.bench.hierarchical-inference-engine :as engine]
            [holon.bench.hierarchical-inference-scenarios :as sc]))

(set! *unchecked-math* true)

(def seeds [11 12 13 14 15])
(def episodes 2)
(def default-out-dir "bench/results/hierarchical-inference")
(def scenarios [:basic :health_gathering :defend_the_center :wide_multiroom])

(def arms
  [{:arm :hierarchical :inference-mode :hierarchical}
   {:arm :legacy-hierarchy :inference-mode :legacy}
   {:arm :legacy-noskill :inference-mode :legacy :noskill? true}
   {:arm :frozen-hierarchical :inference-mode :hierarchical :freeze? true}
   {:arm :random-control :random? true}
   {:arm :hierarchical-no-coupling :inference-mode :hierarchical
    :ablate {:coupling? false}}
   {:arm :hierarchical-no-emission :inference-mode :hierarchical
    :ablate {:emission? false}}
   {:arm :hierarchical-zero-control :inference-mode :hierarchical
    :ablate {:control? false}}
   {:arm :hierarchical-shuffled-goal :inference-mode :hierarchical
    :ablate {:shuffle-goal? true}}
   {:arm :hierarchical-no-precision :inference-mode :hierarchical
    :ablate {:precision? false}}])

(def ^:dynamic *run-opts* {})

(defn- run-seeds []
  (vec (or (:seeds *run-opts*) seeds)))

(defn- run-arms []
  (vec (or (:arms *run-opts*) arms)))

(defn- run-episode-count []
  (long (or (:episodes *run-opts*) episodes)))

(defn- run-scenarios []
  (vec (or (:scenarios *run-opts*) scenarios)))

(defn- episode-loop [r max-n]
  (loop [r r n 0 reward 0.0 lat []]
    (if (or (>= n (long max-n)) (and (pos? n) (:terminal? r)))
      {:runtime r :reward reward :steps n :latency lat}
      (let [t0 (System/nanoTime)
            r' (engine/call :step r)
            dt (/ (double (- (System/nanoTime) t0)) 1.0e6)]
        (recur r' (inc n) (+ reward (double (or (:last-reward r') 0.0)))
               (conj lat dt))))))

(defn- current-pc [r]
  (double (or (get-in r [:decision :selection :policy-complexity]) 0.0)))

(defn- episode-row [r res ep seed]
  {:episode ep :seed seed :reward (double (:reward res))
   :steps (long (:steps res))
   :reached? (boolean (:episode-success? (:env r)))
   :policy-complexity (current-pc r)
   :inference-free-energy
   (double (or (get-in r [:telemetry :inference :free-energy]) 0.0))})

(defn- run-episode-steps [kind r ep seed]
  (let [res (episode-loop r (sc/max-steps kind))
        r' (:runtime res)]
    {:runtime r' :row (episode-row r' res ep seed)
     :latency (:latency res)}))

(defn- run-episodes [kind opts seed]
  (let [r0 (engine/call :make-runtime opts)
        n (run-episode-count)]
    (loop [r r0 ep 0 rows [] lats []]
      (if (>= ep n)
        {:runtime r :rows rows :latency lats}
        (let [{:keys [runtime row latency]}
              (run-episode-steps kind r ep seed)]
          (recur runtime (inc ep) (conj rows row)
                 (into lats latency)))))))

(defn- capacity-snapshots [r]
  {:spatial-pooler (engine/call :spatial-pooler-snapshot (:spatial-pooler r))
   :temporal-memory (engine/call :temporal-memory-snapshot (:htm r))
   :attention (engine/call :attention-snapshot (:attention r))
   :credit (engine/call :credit-snapshot (:credit r))
   :arbiter (engine/call :arbiter-snapshot (:arbiter r))})

(defn- safe-bytes [r]
  (engine/call :array-bytes
               (dissoc r :holon.sensorimotor.runtime/config
                       :holon.sensorimotor.runtime/collaborators)))

(defn- trial-metrics [rows last-r]
  (let [n (double (max 1 (count rows)))
        tel (:telemetry last-r)]
    {:reward (/ (reduce + 0.0 (map :reward rows)) n)
     :success-rate (/ (double (count (filter :reached? rows))) n)
     :steps (/ (reduce + 0.0 (map :steps rows)) n)
     :policy-complexity (/ (reduce + 0.0 (map :policy-complexity rows)) n)
     :inference-free-energy
     (double (or (get-in tel [:inference :free-energy]) 0.0))
     :inference-novelty-mass
     (double (or (get-in tel [:inference :novelty-mass]) 0.0))}))

(defn- run-trial [kind config seed]
  (let [opts (sc/runtime-opts kind config seed)
        {:keys [runtime rows latency]} (run-episodes kind opts seed)]
    {:metrics (trial-metrics rows runtime)
     :telemetry (:telemetry runtime) :episode-rows rows
     :state-bytes (safe-bytes runtime)
     :step-latency-ms (engine/call :summary-stats latency)
     :inference-caps
     (select-keys (:inference (:telemetry runtime))
                  [:coupling-entries :emission-bits :outer-sweeps])
     :capacity (engine/call :capacity-indicators (capacity-snapshots runtime))}))

(defn- trial-config [kind arm]
  (assoc arm :scenario kind))

(defn- sweep-for-scenario [kind]
  (engine/call :run-sweep
               {:configs (mapv #(trial-config kind %) (run-arms))
                :seeds (run-seeds)
                :run-fn (fn [config seed]
                          (run-trial (:scenario config) config seed))}))

(defn- rows-by-arm [sweep-res]
  (group-by #(:arm (:config %)) (:results sweep-res)))

(defn- seed-means [rows]
  (into {}
        (for [seed (run-seeds)
              :let [rs (filter #(= seed (:seed %)) rows)]]
          [seed (if (seq rs)
                  (reduce + 0.0
                          (map #(get-in % [:metrics :reward] 0.0) rs))
                  0.0)])))

(defn- mean-of [rows path]
  (/ (reduce + 0.0 (map #(get-in % path 0.0) rows))
     (double (max 1 (count rows)))))

(defn- max-cap [rows k]
  (reduce max 0 (keep #(get-in % [:result :inference-caps k]) rows)))

(defn- caps-summary [rows]
  {:coupling-entries (max-cap rows :coupling-entries)
   :emission-bits (max-cap rows :emission-bits)
   :outer-sweeps (max-cap rows :outer-sweeps)})

(defn- arm-capacity [rows]
  (let [caps (keep #(get-in % [:result :capacity]) rows)]
    {:step-ms (engine/call :summary-stats
                           (map #(get-in % [:result :step-latency-ms :mean])
                                rows))
     :state-bytes (engine/call :summary-stats (map :state-bytes rows))
     :spatial-pressure
     (count (filter #(get-in % [:spatial-pooler :under-capacity?]) caps))
     :temporal-pressure
     (count (filter #(get-in % [:temporal-memory :under-capacity?]) caps))
     :saturated
     (count (filter #(or (get-in % [:spatial-pooler :saturated?])
                         (get-in % [:temporal-memory :saturated?])) caps))
     :present-flags (vec (sort (set (mapcat keys caps))))}))

(defn- arm-summary [arm rows]
  {:arm (:arm arm)
   :mean-reward (mean-of rows [:metrics :reward])
   :success-rate (mean-of rows [:metrics :success-rate])
   :mean-steps (mean-of rows [:metrics :steps])
   :mean-policy-complexity (mean-of rows [:metrics :policy-complexity])
   :mean-inference-free-energy (mean-of rows [:metrics :inference-free-energy])
   :mean-inference-novelty-mass
   (mean-of rows [:metrics :inference-novelty-mass])
   :per-seed (seed-means rows)
   :inference-caps (caps-summary rows)
   :latency (arm-capacity rows)
   :learning-diagnostics
   (engine/call :learning-diagnostics
                (vec (mapcat :episode-rows rows)))})

(defn- paired-contrast [base comp]
  (let [a (:per-seed base) b (:per-seed comp)
        xs (mapv #(double (get a % 0.0)) (run-seeds))
        ys (mapv #(double (get b % 0.0)) (run-seeds))]
    (assoc (engine/call :paired-ci xs ys)
           :arm-a :hierarchical :arm-b (:arm comp))))

(defn- deterministic-sweep-summary [kind sw]
  (let [sum (engine/call :summarize-sweep
                         sw {:primary-metric :reward
                             :metrics [:reward :success-rate :steps
                                       :policy-complexity]
                             :baseline-config
                             (trial-config kind (first (run-arms)))
                             :margin 0.0 :seed 20261217 :reps 2000})]
    {:primary-metric (:primary-metric sum)
     :baseline-config (:baseline-config sum)
     :configs (into {}
                    (for [[_ v] (:configs sum)
                          :let [label (:arm (:config v))]]
                      [label {:mean (:mean v) :sd (:sd v) :n (:n v)
                              :metrics (:metrics v) :per-seed (:per-seed v)}]))
     :comparisons (:comparisons sum)
     :healthy (:healthy sum)}))

(defn- capacity-checks [summaries]
  (let [caps (get-in summaries [:hierarchical :inference-caps] {})]
    {:coupling-entries-within-cap?
     (<= (long (:coupling-entries caps 0)) 128)
     :emission-bits-within-cap?
     (<= (long (:emission-bits caps 0)) 1024)
     :outer-sweeps-bounded?
     (<= (long (:outer-sweeps caps 0)) 1)}))

(defn- latency-check [summaries]
  (let [h (double (or (get-in summaries
                                [:hierarchical :latency :step-ms :mean]) 0.0))
        l (double (or (get-in summaries
                                [:legacy-hierarchy :latency :step-ms :mean]) 0.0))]
    {:budget-ms 25.0 :hierarchical-step-ms h :legacy-step-ms l
     :within-budget? (<= h 25.0)}))

(defn- arm-summaries [arms grouped]
  (into {}
        (for [arm arms
              :let [rows (get grouped (:arm arm) [])]]
          [(:arm arm) (arm-summary arm rows)])))

(defn- arm-contrasts [arms summaries]
  (let [base (get summaries :hierarchical)]
    (into {}
          (for [arm arms
                :let [label (:arm arm)]
                :when (not= label :hierarchical)]
            [label (paired-contrast base (get summaries label))]))))

(defn- scenario-config [kind]
  {:seeds (run-seeds) :episodes (run-episode-count)
   :max-steps (sc/max-steps kind) :states (vec (sc/scenario-states kind))
   :actions (long (sc/action-count kind))})

(defn- scenario-summary [kind]
  (let [sw (sweep-for-scenario kind)
        arms (run-arms)
        summaries (arm-summaries arms (rows-by-arm sw))]
    {:scenario kind :config (scenario-config kind)
     :arms (into {} (for [[k v] summaries] [k (dissoc v :arm)]))
     :contrasts (arm-contrasts arms summaries)
     :checks (capacity-checks summaries)
     :latency (latency-check summaries)
     :sweep (deterministic-sweep-summary kind sw)}))

(defn run-matrix
  "Run a sweep matrix with optional :seeds/:episodes/:arms/:scenarios
  overrides. Defaults are the recorded Stage 4 protocol."
  [opts]
  (binding [*run-opts* (or opts {})]
    {:schema-version 1
     :benchmark :hierarchical-inference-mode
     :seeds (run-seeds) :episodes (run-episode-count)
     :held-out-seeds true
     :note (str "Offline deterministic pure-Jolt Doom-shaped stand-ins "
                "(basic/health_gathering/defend_the_center) plus synthetic "
                "multi-room navigation; not ViZDoom simulator runs.")
     :arms (mapv :arm (run-arms))
     :scenarios (into {} (for [k (run-scenarios)]
                           [k (scenario-summary k)]))}))

(defn run-all
  "Run the held-out sweep matrix. Optional opts may override :seeds,
  :episodes, :arms or :scenarios for bounded tests; defaults are the
  recorded Stage 4 protocol."
  ([] (run-all {}))
  ([opts] (run-matrix opts)))

(defn run-and-write!
  ([out-dir] (run-and-write! out-dir (run-all)))
  ([out-dir summary]
   (engine/write-canonical! (str out-dir "/summary.edn") summary)
   summary))

(defn -main [& args]
  (let [summary (run-and-write! (or (first args) default-out-dir))]
    (println "hierarchical-inference summary:"
             (or (first args) default-out-dir))
    (doseq [kind scenarios]
      (println (name kind)
               (into {} (for [[label a] (get-in summary [:scenarios kind :arms])]
                          [label (:mean-reward a)]))))
    (flush)))
