(ns doom.telemetry
  "Doom adapter telemetry helpers: opt-in snapshots for the default loop
  agent (policy/critic/attention/TM context), the v5 modular Q learner and
  self-contained HTML report generation. Default runner paths never call
  these unless telemetry is requested."
  (:require [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [doom.run :as run]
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
        ind (tel/capacity-indicators snaps)]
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
     :state-bytes (reduce + 0 (keep :state-bytes [tm-snap]))
     :action-entropy (episode-action-entropy
                      (:action-counts row)
                      (:groups (:policy agent-v)))}))

(defn run-agent-telemetry
  "Run the default Doom agent via doom.run/run-agent with opt-in telemetry
  callbacks. Returns {:result run-result :telemetry {:episodes [...] :steps
  [...]}}; default behavior is unchanged because callbacks only run here."
  [scenario opts]
  (let [events (atom {:episodes [] :steps []})
        res (run/run-agent
             scenario
             (assoc opts
                    :telemetry-fn
                    (fn [ev]
                      (case (:event ev)
                        :episode-end
                        (swap! events update :episodes conj
                               (assoc (agent-episode-telemetry
                                       (:agent ev) (:space ev)
                                       (:tm-state ev) (:row ev))
                                      :elapsed nil))
                        :step
                        (swap! events update :steps conj
                               {:episode (:episode ev)
                                :step (:step ev)
                                :action-entropy
                                (episode-action-entropy
                                 (shared/action-counts-update
                                  {} (:actions (:info ev)))
                                 (:groups (:policy (:agent ev))))
                                :phi-count (alength ^longs (:phi (:info ev)))})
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
           latency-ms state-bytes config]}]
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
   :config config})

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
      (do
        (println "usage: doom.telemetry report --runs <runs.edn> --out <report.html> [--title ...]")
        (System/exit 2)))))
