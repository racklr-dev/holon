(ns doom.telemetry
  "Doom adapter telemetry helpers: opt-in snapshots for the default loop
  agent (policy/critic/attention/TM context), the v5 modular Q learner and
  self-contained HTML report generation. Default runner paths never call
  these unless telemetry is requested."
  (:require [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [doom.run :as run]
            [doom.scenarios :as sc]
            [doom.shared-util :as shared]
            [holon.telemetry :as tel]
            [holon.telemetry.report :as report]))

(defn- arr-stats [^doubles a]
  (when a
    (tel/summary-stats (for [i (range (alength a))] (aget a i)))))

(defn- trace-stats [^doubles tr]
  (let [n (if tr (alength tr) 0)
        [nz sum-sq mx] (if (and tr (pos? n))
                         (loop [i 0 nz 0 ss 0.0 mx 0.0]
                           (if (< i n)
                             (let [v (aget tr i)
                                   av (Math/abs v)]
                               (recur (inc i)
                                      (if (not= v 0.0) (inc nz) nz)
                                      (+ ss (* v v))
                                      (if (> av mx) av mx)))
                             [nz ss mx]))
                         [0 0.0 0.0])]
    {:capacity n
     :nonzero nz
     :occupancy (if (pos? n) (/ (double nz) (double n)) 0.0)
     :norm (Math/sqrt sum-sq)
     :max-abs mx}))

(defn linear-q-snapshot
  "Read-only snapshot of a Doom dense linear-Q head used by baselines/v5
  modules. Summarizes dense weights and trace occupancy."
  [lq]
  (let [gs (:groups lq)
        per (mapv (fn [g]
                    {:id (:id g)
                     :actions (long (:actions g))
                     :weights (arr-stats (:w g))
                     :traces (trace-stats (:tr g))})
                  gs)
        cap (reduce + 0 (map #(get-in % [:traces :capacity]) per))
        nz (reduce + 0 (map #(get-in % [:traces :nonzero]) per))
        nsq (reduce + 0.0 (map #(let [v (get-in % [:traces :norm])] (* v v)) per))]
    {:schema-version tel/schema-version
     :kind :linear-q
     :n-inputs (:n-inputs lq)
     :steps (:steps lq)
     :epsilon (:epsilon lq)
     :eta (:eta lq)
     :lambda (:lambda lq)
     :gamma (:gamma lq)
     :trace-capacity cap
     :trace-nonzero nz
     :trace-occupancy (if (pos? cap) (/ (double nz) (double cap)) 0.0)
     :trace-norm (Math/sqrt nsq)
     :groups per}))

(defn modular-learner-snapshot
  "Read-only utilisation snapshot of a doom.modular v5 learner: per-module
  linear-Q weights/traces, aggregate trace occupancy, exploration schedule,
  arbiter posterior summaries and feature width."
  [learner]
  (let [mods (:module-ids learner)
        module-snaps
        (into {}
              (for [mid mods
                    :let [lq (get-in learner [:modules mid :lq])]]
                [mid (linear-q-snapshot lq)]))
        cap (reduce + 0 (map :trace-capacity (vals module-snaps)))
        nz (reduce + 0 (map :trace-nonzero (vals module-snaps)))
        nsq (reduce + 0.0 (map #(let [v (:trace-norm %)] (* v v))
                               (vals module-snaps)))
        exp (:exploration learner)]
    {:schema-version tel/schema-version
     :kind :modular-learner
     :feature-width (:width learner)
     :module-ids mods
     :modules module-snaps
     :trace-capacity cap
     :trace-nonzero nz
     :trace-occupancy (if (pos? cap) (/ (double nz) (double cap)) 0.0)
     :trace-norm (Math/sqrt nsq)
     :exploration (when exp
                    {:steps (:steps exp)
                     :epsilon (:epsilon exp)
                     :epsilon-min (:epsilon-min exp)
                     :epsilon-decay (:epsilon-decay exp)})
     :arbiter (when (:arbiter learner)
                (tel/arbiter-snapshot (:arbiter learner)))
     :seen-items (count (:seen learner))}))

(defn episode-action-entropy
  "Mean per-group Shannon entropy (nats) from the episode action-count map
  keyed by [group-index action]."
  [action-counts groups]
  (let [by-group (group-by (fn [[[gi _] _cnt]] (long gi)) action-counts)
        gids (if (seq groups)
               (range (count groups))
               (sort (keys by-group)))
        ents (for [gi gids]
               (tel/distribution-entropy
                (vals (get by-group gi {}))))]
    (if (seq ents)
      (/ (reduce + 0.0 ents) (double (count ents)))
      0.0)))

(defn step-telemetry-record
  "Build a real per-decision record from loop agent state/info:
  schema-version 1, kind :agent-step, Doom scenario/seed/episode fields and
  action entropy/confidence computed from the probability vectors."
  [scenario seed agent-v info episode step decision-ms]
  (-> (tel/agent-step-telemetry agent-v info step)
      (assoc :scenario (:id scenario)
             :seed seed
             :episode episode
             :step-in-episode step
             :decision-ms decision-ms)))

(defn agent-episode-telemetry
  "Build an episode telemetry record from the loop agent, space, tm-state
  atom and episode row. Read-only."
  [agent-v space tm-state row]
  (let [tm (when tm-state
             (let [m (:tm @tm-state)] (when m m)))
        tm-snap (when tm (tel/temporal-memory-snapshot tm))
        agent-snap (tel/agent-snapshot agent-v)
        snaps {:temporal-memory tm-snap
               :policy (:policy agent-snap)
               :value (:critic agent-snap)
               :attention (:attention agent-snap)
               :agent agent-snap}
        ind (tel/capacity-indicators snaps)
        tm-bytes (long (or (get-in snaps [:temporal-memory :state-bytes]) 0))
        agent-bytes (long (tel/array-bytes (dissoc agent-v :env)))
        total-bytes (+ tm-bytes agent-bytes)]
    {:schema-version tel/schema-version
     :kind :episode-telemetry
     :scenario (:scenario row)
     :seed (:seed row)
     :episode (:episode row)
     :episode-row row
     :config {:feature-width (:n-inputs agent-v)
              :tm (when tm-snap (:config tm-snap))
              :attention-budget (get-in agent-snap [:attention :budget])
              :action-groups (count (:groups (:policy agent-v)))
              :needs (count (:needs agent-v))}
     :snapshots snaps
     :indicators ind
     :tm-context-active-cells (when tm-snap
                                (get-in tm-snap [:activity :active-cells]))
     :tm-state-bytes tm-bytes
     :agent-state-bytes agent-bytes
     :total-state-bytes total-bytes
     :state-bytes total-bytes
     :state-bytes-breakdown {:temporal-memory tm-bytes
                             :agent agent-bytes
                             :total total-bytes}
     :action-entropy (episode-action-entropy
                      (:action-counts row)
                      (:groups (:policy agent-v)))}))

(defn run-agent-telemetry
  "Run the default Doom agent via doom.run/run-agent with opt-in telemetry
  callbacks. Returns {:result run-result :telemetry {:episodes [...] :steps
  [...] :records [...]}} where step records are :agent-step maps with
  probability entropy and episode records are :episode-telemetry maps.
  Default behavior is unchanged because callbacks only run here."
  [scenario opts]
  (let [events (atom {:episodes [] :steps [] :records []})
        res (run/run-agent
             scenario
             (assoc opts
                    :telemetry-fn
                    (fn [ev]
                      (case (:event ev)
                        :episode-end
                        (let [rec (agent-episode-telemetry
                                   (:agent ev) (:space ev)
                                   (:tm-state ev) (:row ev))]
                          (swap! events update :episodes conj rec)
                          (swap! events update :records conj rec))
                        :step
                        (let [rec (step-telemetry-record
                                   (:scenario ev) (:seed ev)
                                   (:agent ev) (:info ev)
                                   (:episode ev) (:step ev)
                                   (:elapsed-ms ev))]
                          (swap! events update :steps conj rec)
                          (swap! events update :records conj rec))
                        nil))))]
    {:result res :telemetry @events}))

(defn compact-learner-snapshot
  "Reduce a modular learner snapshot for per-episode event streams while
  keeping trace occupancy/capacity, weight summaries and arbiter posterior
  summaries."
  [ms]
  (-> (select-keys ms [:schema-version :kind :feature-width :module-ids
                       :trace-capacity :trace-nonzero :trace-occupancy
                       :trace-norm :exploration :seen-items])
      (assoc :modules
             (into {}
                   (for [[mid m] (:modules ms)]
                     [mid {:trace-capacity (:trace-capacity m)
                           :trace-nonzero (:trace-nonzero m)
                           :trace-occupancy (:trace-occupancy m)
                           :trace-norm (:trace-norm m)
                           :group-weights (mapv :weights (:groups m))}])))
      (assoc :arbiter
             (when-let [a (:arbiter ms)]
               (-> (select-keys a [:schema-version :kind :feature-width :clock
                                   :explore :tau :prior-var :sigma2 :forget
                                   :active-ids :archived-ids :active-count
                                   :archived-count])
                   (assoc :candidates
                          (into {}
                                (for [[id c] (:candidates a)]
                                  [id (select-keys c [:mu-summary :var-summary
                                                      :precision-summary])]))))))))

(defn v5-telemetry-record
  "Episode telemetry for a doom.modular v5 learner at episode end (compact
  learner summary for event streams)."
  [learner row action-counts module-ids]
  (let [ms (compact-learner-snapshot (modular-learner-snapshot learner))
        snaps {:q-actor ms
               :arbiter (:arbiter ms)
               :agent {:feature-width (:feature-width ms)}}
        ind (tel/capacity-indicators snaps)]
    {:schema-version tel/schema-version
     :kind :v5-episode-telemetry
     :scenario (:scenario row)
     :arm (:arm row)
     :seed (:seed row)
     :episode (:episode row)
     :reward (:reward row)
     :steps (:steps row)
     :reached? (:reached? row)
     :module-ids module-ids
     :action-entropy (episode-action-entropy action-counts [])
     :snapshots snaps
     :learner ms
     :indicators ind}))

;; --- artifact writing and report CLI ---------------------------------------

(defn- ensure-dir! [dir]
  (.mkdirs (io/file dir)))

(defn write-telemetry-artifacts!
  "Write a run/telemetry map to `dir` as EDN + JSONL records and return paths."
  [dir prefix records]
  (ensure-dir! dir)
  (let [edn-path (str (io/file dir (str prefix ".edn")))
        jsonl-path (str (io/file dir (str prefix ".jsonl")))]
    (tel/write-edn-lines! edn-path records)
    (tel/write-jsonl! jsonl-path records)
    {:edn edn-path :jsonl jsonl-path :count (count records)}))

(defn render-report
  "Render runs vector to out HTML path and return the path."
  [runs out title]
  (let [f (io/file out)]
    (when-let [p (.getParentFile f)] (.mkdirs p))
    (spit f (report/html-report {:title title :runs runs}))
    out))

(defn build-run-entry
  "Assemble a report run entry from a run summary/result, episodes and
  telemetry snapshots."
  [{:keys [label scenario seed summary episodes snapshots indicators
           latency-ms state-bytes config learning-diagnostics]}]
  {:kind :run-entry
   :label (or label (str scenario "/" seed))
   :scenario (if (keyword? scenario) (name scenario) (str scenario))
   :seed seed
   :summary summary
   :episodes episodes
   :snapshots snapshots
   :indicators indicators
   :latency-ms latency-ms
   :state-bytes state-bytes
   :config config
   :learning-diagnostics learning-diagnostics})

(defn example-run-entry
  "Build a complete report run entry for a telemetry-enabled default agent
  run: summary, episode rows, last episode snapshots/indicators, total state
  bytes, config and per-decision latency vector."
  [scenario seed result telemetry]
  (let [last-ep (last (:episodes telemetry))
        latencies (vec (keep :decision-ms (:steps telemetry)))
        label (str "default-agent-" (name (:id scenario)) "-seed" seed)]
    (build-run-entry
     {:label label
      :scenario (:id scenario)
      :seed seed
      :summary (let [s (:summary result)]
                 (cond-> s
                   (not (contains? s :episodes))
                   (assoc :episodes (count (:episodes result)))))
      :episodes (:episodes result)
      :snapshots (:snapshots last-ep)
      :indicators (:indicators last-ep)
      :state-bytes (:total-state-bytes last-ep)
      :config (:config last-ep)
      :latency-ms latencies
      :learning-diagnostics (tel/learning-diagnostics (:episodes telemetry))})))

(defn write-agent-example!
  "Run a default agent with telemetry and write EDN/JSONL event streams,
  run.edn and report.html under out-dir. Used by the example CLI and to
  regenerate demos/doom/results/telemetry-example."
  [{:keys [scenario seed episodes out-dir]
    :or {scenario "basic" seed 1 episodes 2
         out-dir "results/telemetry-example"}}]
  (let [sid (keyword (if (keyword? scenario) (name scenario) (str scenario)))
        sc (sc/load-scenario sid)
        {:keys [result telemetry]} (run-agent-telemetry
                                    sc {:seed seed :episodes episodes})
        prefix (str "default-agent-" (name sid) "-seed" seed)
        files (write-telemetry-artifacts! out-dir prefix (:records telemetry))
        run (example-run-entry sc seed result telemetry)
        run-path (str (io/file out-dir "run.edn"))
        html-path (render-report [run] (str (io/file out-dir "report.html"))
                                 (str "Example Holon telemetry report ("
                                      (name sid) " seed " seed ")"))]
    (spit run-path (str (pr-str run) "\n"))
    (assoc files :run run-path :report html-path :run-entry run)))

;; --- reproducible v5 telemetry aggregation + report -------------------------

(def ^:private v5-arms
  ["arbiter-needs-env" "arbiter-needs-env-greedy"
   "arbiter-needs-env-explore" "modular-fixed"])

(def ^:private v5-scenarios
  [:basic :health_gathering :defend_the_center])

(defn v5-telemetry-shard-summary
  "Aggregate raw per-episode v5 telemetry records for one
  scenario/arm/seed shard into the deterministic summary record written to
  telemetry-summary.edn/jsonl."
  [records]
  (let [recs (vec (sort-by :episode records))
        first-rec (first recs)
        last-rec (last recs)
        learners (map :learner recs)
        arbs (vec (keep :arbiter learners))
        module-ids (:module-ids first-rec)
        per-module
        (into {}
              (for [mid module-ids]
                [mid
                 {:trace-occupancy (tel/summary-stats
                                    (map #(get-in % [:modules mid :trace-occupancy]) learners))
                  :trace-norm (tel/summary-stats
                               (map #(get-in % [:modules mid :trace-norm]) learners))
                  :trace-nonzero (tel/summary-stats
                                  (map #(get-in % [:modules mid :trace-nonzero]) learners))
                  :weight-mean (tel/summary-stats
                                (map (fn [l]
                                       (shared/mean
                                        (for [g (get-in l [:modules mid :group-weights])]
                                          (double (:mean g 0.0)))))
                                     learners))}]))
        mu-maxes (for [a arbs]
                   (shared/mean
                    (for [c (vals (:candidates a))]
                      (double (or (get-in c [:mu-summary :max]) 0.0)))))
        var-means (for [a arbs]
                    (shared/mean
                     (for [c (vals (:candidates a))]
                       (double (or (get-in c [:var-summary :mean]) 0.0)))))]
    {:schema-version tel/schema-version
     :kind :v5-telemetry-shard-summary
     :scenario (:scenario first-rec)
     :arm (:arm first-rec)
     :seed (:seed first-rec)
     :episodes (count recs)
     :feature-width (get-in first-rec [:learner :feature-width])
     :module-ids module-ids
     :action-entropy (tel/summary-stats (map :action-entropy recs))
     :trace-occupancy (tel/summary-stats (map :trace-occupancy learners))
     :trace-norm (tel/summary-stats (map :trace-norm learners))
     :trace-capacity (get-in first-rec [:learner :trace-capacity])
     :modules per-module
     :arbiter {:active-count (:active-count (first arbs))
               :clock-final (:clock (last arbs))
               :posterior-mu-max-mean (tel/summary-stats mu-maxes)
               :posterior-var-mean (tel/summary-stats var-means)}
     :first-indicators (:indicators first-rec)
     :last-indicators (:indicators last-rec)}))

(defn aggregate-v5-telemetry
  "Read raw per-shard v5 telemetry EDN streams (files ending -tel.edn under
  raw-dir, records written by --telemetry-out) and return deterministic
  per-shard summary records sorted by scenario/arm/seed."
  [raw-dir]
  (let [files (->> (file-seq (io/file raw-dir))
                   (filter #(and (.isFile ^java.io.File %)
                                 (str/ends-with? (.getName ^java.io.File %) "-tel.edn")))
                   (sort-by #(.getPath ^java.io.File %)))
        read-all (fn [f]
                   (with-open [r (java.io.PushbackReader. (io/reader f))]
                     (loop [acc []]
                       (let [x (edn/read {:eof nil} r)]
                         (if (nil? x)
                           acc
                           (recur (into acc
                                        (if (and (sequential? x) (not (map? x)))
                                          x [x]))))))))
        records (mapcat read-all files)
        grouped (group-by (juxt :scenario :arm :seed) records)]
    (vec (for [[[scenario arm seed] recs]
               (sort-by (fn [[[s a sd] _]]
                          [(if (keyword? s) (name s) (str s)) (str a) (long sd)])
                        grouped)]
           (v5-telemetry-shard-summary recs)))))

(defn- read-edn-if-exists [path]
  (when (.exists (io/file path))
    (edn/read-string (slurp path))))

(defn v5-report-runs
  "Build report run entries (one per arm/scenario) from aggregated v5
  telemetry summaries, summary.edn, latency.edn and shard files under
  shards-dir."
  [summaries summary latency shards-dir]
  (vec
   (for [arm v5-arms
         scenario v5-scenarios
         :let [rows (vec (mapcat :episodes
                                 (for [seed [1 2 3 4 5]
                                       :let [f (io/file shards-dir
                                                        (str "arm-" (name scenario)
                                                             "-" arm "-" seed ".edn"))
                                             sh (when (.exists f)
                                                  (edn/read-string (slurp f)))]]
                                       (:episodes sh))))
               by-ep (group-by :episode rows)
               episodes (vec (for [ep (range 60)]
                               (let [rs (get by-ep ep)
                                     rmean (if (seq rs) (shared/mean (map :reward rs)) 0.0)
                                     reached (count (filter :reached? rs))]
                                 {:episode ep :reward rmean
                                  :reached? (>= reached 3)
                                  :reached-count reached :n (count rs)})))
               ts-all (vec (filter #(and (= (:scenario %) scenario)
                                         (= (:arm %) arm))
                                   summaries))
               seed1 (first (filter #(= 1 (:seed %)) ts-all))
               qocc (if (seq ts-all)
                      (shared/mean (map #(get-in % [:trace-occupancy :mean] 0.0) ts-all))
                      0.0)
               groups (if seed1
                        (vec (for [mid (:module-ids seed1)]
                               {:id mid
                                :trace-occupancy (shared/mean
                                                  (map #(get-in % [:modules mid :trace-occupancy :mean] 0.0)
                                                       ts-all))
                                :trace-entries (shared/mean
                                                (map #(get-in % [:modules mid :trace-nonzero :mean] 0.0)
                                                     ts-all))
                                :trace-cap (:trace-capacity seed1)}))
                        [])
               cap-hits (reduce + 0 (map #(get-in % [:last-indicators :rl :q-cap-hit-groups] 0)
                                         ts-all))
               qa {:schema-version tel/schema-version :kind :q-actor
                   :trace-occupancy qocc
                   :trace-capacity (or (:trace-capacity seed1) 0)
                   :cap-hit-groups cap-hits
                   :groups groups}
               indicators (tel/capacity-indicators {:q-actor qa})
               lat (get latency arm)
               active-count (get-in seed1 [:arbiter :active-count])
               clock (when (seq ts-all)
                       (shared/mean (map #(or (get-in % [:arbiter :clock-final]) 0) ts-all)))]]
         {:kind :run-entry
          :label (str arm " / " (name scenario))
          :scenario (name scenario)
          :seed "1-5"
          :summary (get-in summary [:arms :summary arm scenario])
          :episodes episodes
          :snapshots {:q-actor qa
                      :arbiter {:schema-version tel/schema-version :kind :arbiter
                                :active-count active-count
                                :clock clock
                                :explore (if (= arm "arbiter-needs-env-greedy")
                                           :greedy :thompson)}}
          :indicators indicators
          :latency-ms [(get-in lat [:end-to-end :median-ms])
                       (get-in lat [:end-to-end :p99-ms])]
          :state-bytes nil
          :config {:feature-width (get-in seed1 [:feature-width])
                   :module-ids (:module-ids seed1)
                   :trace-capacity (:trace-capacity seed1)
                   :arbiter (:arbiter seed1)}
          :learning-diagnostics
          (tel/learning-diagnostics
           episodes
           {:capacity-observations
            (vec (for [ts ts-all]
                   {:snapshots
                    {:q-actor
                     {:schema-version tel/schema-version :kind :q-actor
                      :trace-occupancy (get-in ts [:trace-occupancy :mean] 0.0)
                      :trace-capacity (or (:trace-capacity ts) 0)
                      :cap-hit-groups
                      (get-in ts [:last-indicators :rl :q-cap-hit-groups] 0)}}}))})})))

(defn write-v5-telemetry-report!
  "Write telemetry-summary.edn/jsonl and report.html for a results directory
  from aggregated summaries plus its summary.edn/latency.edn/shards."
  [summaries results-dir {:keys [title]}]
  (let [dir (io/file results-dir)
        _ (.mkdirs dir)
        summary (or (read-edn-if-exists (str (io/file dir "summary.edn"))) {})
        latency (or (read-edn-if-exists (str (io/file dir "latency.edn"))) {})
        shards-dir (str (io/file dir "shards"))
        runs (v5-report-runs summaries summary latency shards-dir)
        edn-path (str (io/file dir "telemetry-summary.edn"))
        jsonl-path (str (io/file dir "telemetry-summary.jsonl"))
        report-path (str (io/file dir "report.html"))]
    (spit edn-path (str (pr-str summaries) "\n"))
    (tel/write-jsonl! jsonl-path summaries)
    (spit report-path
          (report/html-report
           {:title (or title "Doom effectiveness v5 post-remediation retest telemetry report")
            :runs runs
            :notes ["Post-remediation frozen v5 protocol retest; accepted effectiveness-v5 artifacts untouched."
                    "Telemetry summarizes Q trace occupancy/capacity, module trace norms/weight means, arbiter posterior means/vars and action entropy across episodes."
                    "Capacity flags use pressure-vs-headroom semantics: q-under-capacity is near-full/cap-hit trace pressure; headroom is reported separately."
                    "No candidate arm passed adoption gates; see summary.edn and docs/DOOM-RESULTS.md."]}))
    {:summary edn-path :jsonl jsonl-path :report report-path
     :written (count summaries) :runs (count runs)}))

(defn -main [& args]
  (let [cmd (first args)
        opts (shared/parse-args (rest args))]
    (case cmd
      "report"
      (let [runs-path (:runs opts)
            out (or (:out opts) "results/telemetry-report.html")
            title (or (:title opts) "Holon Doom telemetry report")
            runs (if runs-path
                   (let [v (edn/read-string (slurp runs-path))]
                     (if (map? v) (:runs v) v))
                   (vec (keep #(when (.exists ^java.io.File %)
                                 (let [v (edn/read-string (slurp %))]
                                   (when (and (map? v) (= :run-entry (:kind v)))
                                     v)))
                              (map #(io/file (or (:dir opts) ".") %)
                                   (if-let [f (:files opts)]
                                     (str/split f #",")
                                     [])))))]
        (render-report runs out title)
        (println "wrote report" out "runs" (count runs)))
      "example"
      (let [res (write-agent-example!
                 {:scenario (or (:scenario opts) "basic")
                  :seed (parse-long (str (or (:seed opts) "1")))
                  :episodes (parse-long (str (or (:episodes opts) "2")))
                  :out-dir (or (:out-dir opts) "results/telemetry-example")})]
        (println "wrote example" (pr-str (dissoc res :run-entry))))
      "v5-aggregate"
      (let [raw-dir (or (:raw-dir opts) "results/effectiveness-v5-post-remediation/raw-telemetry")
            results-dir (or (:results-dir opts)
                            "results/effectiveness-v5-post-remediation")
            summaries (aggregate-v5-telemetry raw-dir)
            out (write-v5-telemetry-report! summaries results-dir
                                            {:title (:title opts)})]
        (println "wrote v5 telemetry" (pr-str out)))
      (do
        (println "usage: doom.telemetry report --runs <runs.edn> --out <report.html> [--title ...]")
        (println "       doom.telemetry example --scenario basic --seed 1 --episodes 2 --out-dir results/telemetry-example")
        (println "       doom.telemetry v5-aggregate --raw-dir <dir-with--tel.edn> --results-dir <results-dir>")
        (System/exit 2)))))
