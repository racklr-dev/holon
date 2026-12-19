(ns doom.size-sweep
  "Doom adapter TM-size sweep using the generic holon.sweep/holon.telemetry
  machinery. Holds scenarios, seeds, episode budget and all non-TM feature
  blocks fixed while varying temporal-memory columns x cells-per-column.
  Defaults are never changed; output is comparison evidence only."
  (:require [clojure.java.io :as io]
            [clojure.string :as str]
            [doom.run :as run]
            [doom.scenarios :as sc]
            [doom.shared-util :as shared]
            [doom.telemetry :as telemetry]
            [holon.telemetry :as tel]
            [holon.telemetry.report :as report]
            [holon.sweep :as sweep]))

(set! *unchecked-math* true)

(def default-configs
  [{:size 256 :columns 64 :cells-per-column 4}
   {:size 512 :columns 64 :cells-per-column 8}
   {:size 512 :columns 128 :cells-per-column 4}
   {:size 1024 :columns 128 :cells-per-column 8}
   {:size 1024 :columns 256 :cells-per-column 4}
   {:size 2048 :columns 256 :cells-per-column 8}])

(def default-scenarios [:basic :defend_the_center])

(defn parse-configs
  "Parse a comma-separated list of CxK TM configs (columns x cells per
  column), e.g. \"64x4,64x16,128x8\", into deterministic config maps with
  :size = columns * cells-per-column. Requires columns >= 64 (context SDR
  minimum)."
  [s]
  (let [tokens (str/split (str s) #",")]
    (vec (for [tok tokens
               :let [parts (str/split tok #"x")
                     cols (when (= 2 (count parts)) (parse-long (first parts)))
                     cpc (when (= 2 (count parts)) (parse-long (second parts)))]]
           (do
             (when-not (and (= 2 (count parts)) cols cpc (>= (long cols) 64)
                            (pos? (long cpc)))
               (throw (ex-info "invalid TM config spec" {:spec tok})))
             {:size (* (long cols) (long cpc))
              :columns (long cols)
              :cells-per-column (long cpc)})))))

(defn- mean [xs]
  (if (seq xs) (/ (reduce + 0.0 (map double xs)) (double (count xs))) 0.0))

(defn telemetry-summary
  "Aggregate episode telemetry records into compact run metrics and keep the
  last episode snapshots/indicators for reporting (read-only)."
  [episode-tels]
  (let [ts (vec episode-tels)
        tm-snaps (vec (keep #(get-in % [:snapshots :temporal-memory]) ts))
        last (last ts)]
    {:metrics {:tm-burst-rate (mean (map #(get-in % [:activity :burst-rate]) tm-snaps))
               :tm-prediction-accuracy
               (mean (map #(get-in % [:activity :prediction-accuracy]) tm-snaps))
               :tm-used-cells (mean (map :used-cells tm-snaps))
               :tm-unused-cells (mean (map :unused-cells tm-snaps))
               :tm-dead-cells (mean (map :dead-cells tm-snaps))
               :tm-live-synapses
               (mean (map #(get-in % [:connections :basal :capacities :live-synapses]) tm-snaps))
               :action-entropy (mean (map :action-entropy ts))}
     :snapshots (or (:snapshots last) {})
     :snapshot (:temporal-memory (:snapshots last))
     :telemetry {:episodes (count ts)
                 :last-indicators (:indicators last)
                 :episode-summaries
                 (vec (for [t ts]
                        {:scenario (:scenario t)
                         :seed (:seed t)
                         :episode (:episode t)
                         :reward (:reward (:episode-row t))
                         :steps (:steps (:episode-row t))
                         :tm-active-cells (get-in t [:snapshots :temporal-memory
                                                     :activity :active-cells])
                         :tm-burst-rate (get-in t [:snapshots :temporal-memory
                                                   :activity :burst-rate])
                         :tm-prediction-accuracy
                         (get-in t [:snapshots :temporal-memory
                                    :activity :prediction-accuracy])
                         :tm-used-cells (get-in t [:snapshots :temporal-memory :used-cells])
                         :tm-unused-cells (get-in t [:snapshots :temporal-memory :unused-cells])
                         :tm-dead-cells (get-in t [:snapshots :temporal-memory :dead-cells])
                         :action-entropy (:action-entropy t)
                         :policy-trace-occupancy
                         (get-in t [:snapshots :policy :trace-occupancy])
                         :critic-trace-occupancy
                         (get-in t [:snapshots :value :trace-occupancy])
                         :critic-trace-norm
                         (get-in t [:snapshots :value :trace-norm])
                         :q-trace-occupancy
                         (get-in t [:snapshots :q-actor :trace-occupancy])
                         :attention-focus-count
                         (get-in t [:snapshots :attention :focus-count])}))}
     :state-bytes (or (:state-bytes last)
                      (get-in last [:snapshots :temporal-memory :state-bytes])
                      0)}))

(defn run-doom-trial
  "Run one scenario/config/seed with default Doom agent and opt-in
  telemetry. Returns metrics, last snapshots, telemetry summary and state
  bytes."
  [scenario cfg seed & {:keys [episodes max-steps]
                        :or {episodes 12}}]
  (let [tlog (atom [])
        max-steps (long (or max-steps (:max-steps scenario) 200))
        res (run/run-agent
             scenario
             {:seed seed :episodes episodes :max-steps max-steps
              :tm-size {:columns (:columns cfg)
                        :cells-per-column (:cells-per-column cfg)}
              :telemetry-fn
              (fn [ev]
                (when (= :episode-end (:event ev))
                  (swap! tlog conj
                         (telemetry/agent-episode-telemetry
                          (:agent ev) (:space ev) (:tm-state ev)
                          (:row ev)))))})
        rows (:episodes res)
        sum (:summary res)
        ts (telemetry-summary @tlog)
        base-metrics {:reward (:mean-reward sum)
                      :reached (:reached sum)
                      :mean-steps (:mean-steps sum)}]
    {:metrics (merge base-metrics (:metrics ts))
     :snapshots (:snapshots ts)
     :snapshot (:snapshot ts)
     :telemetry (:telemetry ts)
     :state-bytes (:state-bytes ts)
     :episodes rows
     :episode-rows (:episode-summaries (:telemetry ts))}))

(defn entry-healthy?
  "Sweep health predicate for Doom trials: every seed's snapshots must pass
  holon.telemetry/health-assessment (rejects burst/dead/bounded-saturation/
  trace-pressure configs; unused headroom is allowed and reported as
  over-capacity)."
  [entry]
  (tel/healthy-snapshots? (:full-snapshots entry)))

(defn run-doom-sweep
  "Run the Doom TM size sweep. opts: :scenario (keyword, default :basic),
  :configs, :seeds (default [1 2 3]), :episodes (default 12), :max-steps,
  :margin, :primary-metric (default :reward)."
  [{:keys [scenario configs seeds episodes max-steps margin primary-metric]
    :or {scenario :basic seeds [1 2 3] episodes 12
         margin 0.0 primary-metric :reward}}]
  (let [sc (if (map? scenario) scenario (sc/load-scenario scenario))
        configs (vec (or configs default-configs))
        sw (sweep/run-sweep
            {:configs configs
             :seeds seeds
             :run-fn (fn [cfg s]
                       (run-doom-trial sc cfg s :episodes episodes
                                       :max-steps max-steps))})
        sum (sweep/summarize-sweep
             sw {:primary-metric primary-metric
                 :metrics [:reward :reached :mean-steps :tm-burst-rate
                           :tm-prediction-accuracy :tm-used-cells
                           :tm-unused-cells :tm-dead-cells :tm-live-synapses
                           :action-entropy]
                 :margin margin :seed 20261217 :reps 2000
                 :baseline-config (first configs)
                 :entry-healthy-fn entry-healthy?})
        rec (sweep/capacity-recommendation sum)]
    {:schema-version tel/schema-version
     :kind :doom-tm-size-sweep
     :scenario (:id sc)
     :config-hash (:config-hash sc)
     :episodes episodes
     :seeds (vec seeds)
     :configs configs
     :sweep sw
     :summary sum
     :recommendation rec}))

(defn sweep-artifacts
  "Build report runs and flat trial records for a Doom sweep result."
  [res]
  (let [sum (:summary res)
        runs (sweep/sweep->report-runs (:sweep res) sum)
        trial-records
        (vec (for [r (:results (:sweep res))
                   :let [snaps (:snapshots r)
                         tm (:snapshot r)
                         ind (when (seq snaps) (tel/capacity-indicators snaps))]
                   :when (seq snaps)]
               {:schema-version tel/schema-version
                :kind :doom-size-trial
                :scenario (:scenario res)
                :config (:config r)
                :seed (:seed r)
                :metrics (:metrics r)
                :elapsed-ms (:elapsed-ms r)
                :state-bytes (:state-bytes r)
                :indicators ind
                :snapshots snaps
                :episode-summaries (:episode-summaries (:telemetry r))
                :learning-diagnostics
                (let [rows (:episode-rows r)]
                  (when (seq rows) (tel/learning-diagnostics rows)))}))]
    {:runs runs :records trial-records}))

(defn write-sweep-outputs!
  [res out-dir]
  (.mkdirs (io/file out-dir))
  (let [{:keys [runs records]} (sweep-artifacts res)
        summary-file (str (io/file out-dir "summary.edn"))
        sweep-file (str (io/file out-dir "sweep.edn"))
        runs-file (str (io/file out-dir "runs.edn"))
        events-edn (str (io/file out-dir "telemetry.edn"))
        events-jsonl (str (io/file out-dir "telemetry.jsonl"))
        html-file (str (io/file out-dir "report.html"))]
    (spit summary-file (str (pr-str {:scenario (:scenario res)
                                     :config-hash (:config-hash res)
                                     :episodes (:episodes res)
                                     :seeds (:seeds res)
                                     :configs (:configs res)
                                     :summary (:summary res)
                                     :recommendation (:recommendation res)}
                                    "\n")))
    (spit sweep-file (str (pr-str (dissoc res :sweep)) "\n"))
    (spit runs-file (str (pr-str {:kind :runs :runs runs}) "\n"))
    (spit events-edn (str (pr-str records) "\n"))
    (tel/write-jsonl! events-jsonl records)
    (spit html-file
          (report/html-report
           {:title (str "Doom TM size sweep: " (name (:scenario res)))
            :runs runs
            :notes ["Default TM is 64 columns x 4 cells = 256 cells (feature width 627)."
                    "Sweep holds scenario config, seeds and episode budget fixed; only the TM context block size changes."
                    "Recommendation is informational; accepted defaults are unchanged."]}))
    {:summary summary-file :sweep sweep-file :runs runs-file
     :telemetry-edn events-edn :telemetry-jsonl events-jsonl
     :report html-file}))

(defn -main [& args]
  (let [opts (shared/parse-args args)
        scenarios (if-let [s (:scenarios opts)]
                    (mapv keyword (str/split s #","))
                    (if-let [s (:scenario opts)] [(keyword s)] default-scenarios))
        seeds (if-let [s (:seeds opts)]
                (mapv parse-long (str/split s #","))
                [1 2 3])
        episodes (parse-long (str (or (:episodes opts) "12")))
        margin (if-let [m (:margin opts)] (double (parse-long (str m))) 0.0)
        configs (if-let [cs (:configs opts)]
                  (parse-configs cs)
                  default-configs)
        out-dir (or (:out-dir opts) "results/size-sweep")]
    (doseq [sid scenarios]
      (let [res (run-doom-sweep {:scenario sid :configs configs :seeds seeds
                                 :episodes episodes :margin margin})
            dir (str (io/file out-dir (name sid)))
            paths (write-sweep-outputs! res dir)]
        (println "doom size sweep" (name sid) "recommendation"
                 (pr-str (:recommendation res)))
        (println "wrote" (pr-str paths))))
    (println "done")))
