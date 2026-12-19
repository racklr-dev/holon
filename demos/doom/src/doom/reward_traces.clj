(ns doom.reward-traces
  "Per-decision diagnostic trace runner for the reward-robustness round.
  Runs basic raw+shaping, shaped-only, needs-only, corrected R1 and R2 arms
  (seeds 1-5, episodes 0-11) on the Doom sidecar. Logs every decision of
  episodes 0, 1, 5 and 11 with generic loop diagnostics, and writes aggregate
  critic/credit/group-update analyses over all episodes plus paired-seed
  bootstrap intervals. No engine defaults or official scenario files change."
  (:require [clojure.java.io :as io]
            [doom.actions :as actions]
            [doom.run :as run]
            [doom.scenarios :as sc]
            [doom.shared-util :as shared
             :refer [write-jsonl! paired-bootstrap]]
            [holon.agent.policy :as policy]))

(def seeds [1 2 3 4 5])
(def episodes 12)
(def checkpoints #{0 1 5 11})
(def gamma 0.95)
(def boot-reps 10000)
(def boot-seed 20261217)

(def arms
  [{:name "default-raw+shaping"
    :label "default raw+shaping"
    :mode :raw}
   {:name "shaped-only"
    :label "shaped-only"
    :mode :shaped}
   {:name "needs-only"
    :label "needs-only (raw scenario, w-env=0)"
    :mode :needs}
   {:name "r1-previous-history"
    :label "R1 (previous-history median)"
    :mode :raw
    :agent-opts {:advantage-baseline {:window 101}}}
   {:name "r2-reward-centering"
    :label "R2 (clipped warm-start centering)"
    :mode :raw
    :agent-opts {:reward-centering {:clip 3.0}}}])

(defn- raw-basic []
  (-> (sc/load-scenario :basic)
      (dissoc :reward-mode)
      (assoc :config-hash "fnv1a32-527f6b86")))

(defn- arm-scenario [arm]
  (case (:mode arm)
    :raw (raw-basic)
    :shaped (sc/load-scenario :basic)
    :needs (update (raw-basic) :credit merge
                   {:w-drive 1.0 :w-env 0.0 :w-feedback 0.0})))

(defn- arm-agent-opts [arm seed]
  (merge {:seed seed :attention? true :tm? true}
         (:agent-opts arm)))

(defn- decision-record
  [arm scenario seed ep step obs-before info agent-after groups]
  (let [cstate (:credit-state info)
        env-info (:env-info info)
        events (set (:events env-info #{}))
        targets (:targets obs-before {})
        scalars (:scalars obs-before {})
        bearing (:enemy-bearing targets)
        enemy-count (long (or (:enemy-count targets) 0))
        pre (mapv vec (:probs info))
        post (mapv vec (policy/probabilities (:policy agent-after) (:phi info)))
        gids (mapv :id groups)
        pre-map (into {} (map (fn [id p] [(name id) p]) gids pre))
        post-map (into {} (map (fn [id p] [(name id) p]) gids post))
        acts (:actions info)
        amap (actions/actions-map groups acts)
        stats (:group-stats info)
        ab (:advantage-baseline (:policy agent-after))]
    (cond-> {:arm (:name arm)
             :label (:label arm)
             :seed seed :episode ep :decision step
             :config-hash (:config-hash scenario)
             :env-raw (double (or (get env-info :raw-reward) 0.0))
             :shaping (double (or (get env-info :shaping) 0.0))
             :goal (double (or (:goal-reward info) 0.0))
             :feedback (double (or (:feedback info) 0.0))
             :composed-raw (double (get cstate :raw 0.0))
             :scaled-reward (double (or (:reward info) 0.0))
             :ema (double (get cstate :ema 0.0))
             :scale (double (get cstate :scale 0.0))
             :v-s (double (or (:v-s info) 0.0))
             :v-s2 (double (or (:v-s2 info) 0.0))
             :delta (double (or (:delta info) 0.0))
             :baseline (when ab (double (:baseline ab)))
             :advantage (double (or (:advantage info) 0.0))
             :clipped-advantage nil
             :probs-pre pre-map :probs-post post-map
             :group-stats (into {} (for [[k v] stats]
                                     [(name k) {:trace-norm (double (:trace-norm v 0.0))
                                                :update-norm (double (:update-norm v 0.0))}]))
             :actions (vec acts)
             :action-names (into {} (for [[k v] amap] [k (name v)]))
             :events (vec (sort (map name events)))
             :kill? (contains? events :kill)
             :hit? (contains? events :hit)
             :shot? (contains? events :shot)
             :enemy-bearing bearing
             :enemy-sector (:enemy-sector targets)
             :enemy-count enemy-count
             :aligned? (and (pos? enemy-count) (some? bearing)
                            (<= (Math/abs (double bearing)) 0.12))
             :ammo (:ammo scalars)
             :health (:health scalars)
             :phase (name (or (:phase obs-before) :unknown))
             :terminal (boolean (:done? info))}
      (contains? cstate :loc) (assoc :loc (double (:loc cstate))
                                     :dev (double (:dev cstate))))))

(defn- run-seed [arm scenario seed]
  (shared/run-seed-agent
   arm scenario seed
   {:arm-agent-opts arm-agent-opts
    :record-fn (fn [arm scenario seed ep step obs-before info
                    _agent-before agent-after groups _space]
                 (decision-record arm scenario seed ep step
                                  obs-before info agent-after groups))
    :reset-episode run/reset-agent-episode}))

(defn- analyze-arm [arm episodes decs]
  (shared/analyze-arm arm episodes decs))

(defn- run-arm [arm out-dir]
  (let [scenario (arm-scenario arm)
        per-seed (vec (for [seed seeds] (run-seed arm scenario seed)))
        episodes (vec (mapcat :episodes per-seed))
        checkpoints (vec (mapcat :checkpoints per-seed))
        decs (vec (mapcat :decisions per-seed))
        path (str out-dir "/" (:name arm) "-episodes-0-1-5-11.jsonl")
        _ (write-jsonl! path checkpoints)]
    (assoc (analyze-arm arm episodes decs)
           :trace-file path
           :trace-rows (count checkpoints)
           :decision-count (count decs))))

(defn run-all
  [{:keys [out-dir] :or {out-dir "results/diagnostic-reward-robustness/traces"}}]
  (io/make-parents (str out-dir "/summary.edn"))
  (let [arm-results (mapv #(run-arm % out-dir) arms)
        by-arm (into {} (map (fn [r] [(:arm r) r]) arm-results))
        score-vec (fn [arm] (mapv #(get-in (:per-seed (get by-arm arm)) [% :mean-reward]) seeds))
        pairs [["r1-previous-history" "default-raw+shaping" "R1 - raw control"]
               ["r2-reward-centering" "default-raw+shaping" "R2 - raw control"]
               ["r1-previous-history" "shaped-only" "R1 - shaped-only"]
               ["r2-reward-centering" "shaped-only" "R2 - shaped-only"]
               ["needs-only" "default-raw+shaping" "needs-only - raw control"]]
        paired (vec (for [[a b label] pairs]
                      (assoc (paired-bootstrap (score-vec a) (score-vec b))
                             :contrast label :a a :b b)))
        summary {:method
                 {:seeds seeds :episodes episodes
                  :trace-checkpoints (vec (sort checkpoints))
                  :gamma gamma
                  :bootstrap {:reps boot-reps :seed boot-seed
                              :clusters "5 seeds; paired seed-mean differences; percentile 95% CI"}
                  :critic-analysis-over "all 12 episodes per seed/arm"}
                 :arms arm-results
                 :paired paired}]
    (spit (str out-dir "/summary.edn") (pr-str summary))
    summary))

(defn -main [& _]
  (let [out-dir (or (System/getenv "DOOM_ROBUSTNESS_TRACES_OUT")
                    "results/diagnostic-reward-robustness/traces")
        summary (run-all {:out-dir out-dir})]
    (doseq [a (:arms summary)]
      (println (format "%-30s mean %8.3f reached %d/60 steps %6.2f fire-on %.4f traces %d/%d"
                       (:label a) (double (:mean-reward a)) (long (:reached a))
                       (double (:mean-steps a)) (double (:fire-on a))
                       (long (:trace-rows a)) (long (:decision-count a)))))
    (doseq [p (:paired summary)]
      (println (format "paired %-24s %+8.3f [%+8.3f,%+8.3f] per-seed %s"
                       (:contrast p) (double (:mean p))
                       (double (:lo p)) (double (:hi p))
                       (pr-str (mapv #(Math/round (* 100.0 (double %))) (:per-seed p))))))
    (flush)
    (System/exit 0)))
