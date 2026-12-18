(ns doom.reward-traces
  "Per-decision diagnostic trace runner for the reward-robustness round.
  Runs basic raw+shaping, shaped-only, needs-only, corrected R1 and R2 arms
  (seeds 1-5, episodes 0-11) on the Doom sidecar. Logs every decision of
  episodes 0, 1, 5 and 11 with generic loop diagnostics, and writes aggregate
  critic/credit/group-update analyses over all episodes plus paired-seed
  bootstrap intervals. No engine defaults or official scenario files change."
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [doom.actions :as actions]
            [doom.agent :as agent]
            [doom.env :as denv]
            [doom.run :as run]
            [doom.scenarios :as sc]
            [holon.agent.loop :as loop]
            [holon.agent.policy :as policy]
            [holon.rng :as rng]))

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

(defn- mean [xs]
  (if (seq xs) (/ (reduce + 0.0 (map double xs)) (double (count xs))) 0.0))

(defn- sd [xs]
  (if (> (count xs) 1)
    (let [m (mean xs)
          v (/ (reduce + 0.0 (map #(let [d (- (double %) m)] (* d d)) xs))
               (double (dec (count xs))))]
      (Math/sqrt v))
    0.0))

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

(defn- finalize-decisions [decs gamma]
  (let [n (count decs)]
    (loop [i (dec n) next-ttk nil next-g 0.0 out {}]
      (if (>= i 0)
        (let [d (nth decs i)
              ttk (if (:kill? d)
                    0
                    (when (some? next-ttk) (inc (long next-ttk))))
              g (+ (double (:scaled-reward d)) (* (double gamma) (double next-g)))]
          (recur (dec i) ttk g
                 (assoc out i (assoc d
                                     :realized-return g
                                     :time-to-kill ttk
                                     :time-to-termination (- n i)))))
        (mapv #(get out %) (range n))))))

(defn- run-seed [arm scenario seed]
  (let [config (assoc scenario :seed seed :teacher? false)
        fs (long (or (:frame-skip scenario) 4))
        env (denv/sidecar-env config)
        {:keys [agent groups space]}
        (agent/make-agent env scenario (arm-agent-opts arm seed))
        max-steps (long (or (:max-steps scenario) 75))]
    (try
      (loop [agent agent ep 0 step-in-ep 0 ep-reward 0.0 ep-actions {}
             ep-decisions [] episode-rows [] checkpoint-rows [] all-decs []]
        (let [max-steps (long max-steps)
              episodes (long episodes)]
          (if (>= ep episodes)
            {:episodes episode-rows
             :checkpoints checkpoint-rows
             :decisions all-decs}
            (let [obs-before (:obs agent)
                  [agent' info] (loop/step! agent)
                  shaped (double (:env-reward info 0.0))
                  reward (double (or (get-in info [:env-info :raw-reward]) shaped))
                  step-in-ep' (inc step-in-ep)
                  ep-reward' (+ ep-reward reward)
                  actions-v (:actions info)
                  ep-actions' (reduce (fn [m [i a]]
                                        (assoc m [i a] (inc (long (get m [i a] 0)))))
                                      ep-actions
                                      (map-indexed vector actions-v))
                  done? (boolean (:done? info))
                  episode-end? (or done? (>= step-in-ep' max-steps))
                  dec (decision-record arm scenario seed ep step-in-ep'
                                       obs-before info agent' groups)
                  decs' (conj ep-decisions dec)]
              (if episode-end?
                (let [final (finalize-decisions decs' gamma)
                      ep-rec {:arm (:name arm) :seed seed :episode ep
                              :config-hash (:config-hash scenario)
                              :reward ep-reward' :steps step-in-ep'
                              :frames (* step-in-ep' fs)
                              :done? done? :reached? (>= ep-reward' 0.0)
                              :action-counts ep-actions'}
                      episode-rows' (conj episode-rows ep-rec)
                      checkpoint-rows' (if (contains? checkpoints ep)
                                         (into checkpoint-rows final)
                                         checkpoint-rows)
                      all-decs' (into all-decs final)]
                  (if (>= (inc ep) episodes)
                    {:episodes episode-rows'
                     :checkpoints checkpoint-rows'
                     :decisions all-decs'}
                    (let [agent'' (if done?
                                    agent'
                                    (run/reset-agent-episode agent' env))]
                      (recur agent'' (inc ep) 0 0.0 {} [] episode-rows'
                             checkpoint-rows' all-decs'))))
                (recur agent' ep step-in-ep' ep-reward' ep-actions' decs'
                       episode-rows checkpoint-rows all-decs))))))
      (finally (denv/close-env! env)))))

(defn- write-jsonl! [path rows]
  (io/make-parents path)
  (spit path (str (str/join "\n" (map json/write-str rows)) "\n")))

(defn- alignment-bin [d]
  (if-not (and (pos? (long (or (:enemy-count d) 0)))
               (some? (:enemy-bearing d)))
    :no-enemy
    (let [b (Math/abs (double (:enemy-bearing d)))]
      (cond (<= b 0.12) :aligned
            (<= b 0.35) :near
            :else :misaligned))))

(defn- ttk-bin [d]
  (let [ttk (:time-to-kill d)]
    (cond
      (nil? ttk) :no-kill
      (zero? (long ttk)) :kill-now
      (<= (long ttk) 3) :ttk-1-3
      (<= (long ttk) 8) :ttk-4-8
      :else :ttk-9+)))

(defn- episode-bin [ep]
  (cond (< ep 2) :ep0-1
        (< ep 5) :ep2-4
        (< ep 9) :ep5-8
        :else :ep9-11))

(defn- agg-stats [decs]
  (let [n (count decs)]
    (if (zero? n)
      {:n 0 :mean-v 0.0 :mean-return 0.0 :mean-bias 0.0 :rmse 0.0 :corr 0.0}
      (let [vs (mapv #(double (:v-s %)) decs)
            gs (mapv #(double (:realized-return %)) decs)
            mv (mean vs) mg (mean gs)
            bias (mapv - vs gs)
            cov (mean (map (fn [v g] (* (- v mv) (- g mg))) vs gs))
            sdv (Math/sqrt (mean (map #(let [d (- (double %) mv)] (* d d)) vs)))
            sdg (Math/sqrt (mean (map #(let [d (- (double %) mg)] (* d d)) gs)))
            corr (if (and (pos? sdv) (pos? sdg)) (/ cov (* sdv sdg)) 0.0)]
        {:n n :mean-v mv :mean-return mg :mean-bias (- mv mg)
         :rmse (Math/sqrt (mean (map #(* (double %) (double %)) bias)))
         :corr corr}))))

(defn- grouped [decs keyfn]
  (into {}
        (for [[k rs] (group-by keyfn decs)]
          [k (agg-stats rs)])))

(defn- group-norm-summary [decs]
  (into {}
        (for [g ["turn" "fire"]]
          [g (let [ts (keep #(get-in % [:group-stats g :trace-norm]) decs)
                   us (keep #(get-in % [:group-stats g :update-norm]) decs)]
               {:mean-trace-norm (mean ts)
                :mean-update-norm (mean us)
                :nonzero-updates (count (filter #(> (double %) 0.0) us))
                :n (count decs)})])))

(defn- post-kill-window [decs]
  (let [by-se (group-by (juxt :seed :episode) decs)
        windows
        (for [[seed eps] (group-by :seed decs)
              ep (range 0 (dec episodes))
              :let [cur (sort-by :decision (get by-se [seed ep]))
                    nxt (sort-by :decision (get by-se [seed (inc ep)]))]
              :when (and (some :kill? cur) (seq nxt))]
          (take 3 nxt))]
    (vec (mapcat identity windows))))

(defn- analyze-arm [arm episodes decs]
  (let [seeds- (distinct (map :seed episodes))
        per-seed (into {}
                       (for [s seeds-
                             :let [es (filter #(= s (:seed %)) episodes)]]
                         [s {:mean-reward (mean (map :reward es))
                             :reached (count (filter :reached? es))
                             :mean-steps (mean (map :steps es))}]))
        all-rew (map :reward episodes)
        fire-on (let [on (count (filter #(= "on" (get-in % [:action-names :fire])) decs))
                      off (count (filter #(= "off" (get-in % [:action-names :fire])) decs))
                      t (+ on off)]
                  (if (pos? t) (/ (double on) (double t)) 0.0))
        spikes (filter :kill? decs)
        post (post-kill-window decs)]
    {:arm (:name arm)
     :label (:label arm)
     :episodes (count episodes)
     :mean-reward (mean all-rew)
     :sd-reward (sd all-rew)
     :mean-steps (mean (map :steps episodes))
     :reached (count (filter :reached? episodes))
     :fire-on fire-on
     :per-seed per-seed
     :critic
     {:overall (agg-stats decs)
      :by-alignment (grouped decs alignment-bin)
      :by-time-to-kill (grouped decs ttk-bin)
      :by-alignment-x-ttk (grouped decs (juxt alignment-bin ttk-bin))
      :by-episode-group (grouped decs (comp episode-bin :episode))
      :by-episode (grouped decs :episode)
      :quick-kill-aligned (agg-stats (filter #(and (= :aligned (alignment-bin %))
                                                    (some? (:time-to-kill %))
                                                    (<= (long (:time-to-kill %)) 3))
                                             decs))}
     :group-norms (group-norm-summary decs)
     :group-norms-aligned (group-norm-summary (filter #(= :aligned (alignment-bin %)) decs))
     :group-norms-misaligned (group-norm-summary (filter #(= :misaligned (alignment-bin %)) decs))
     :spikes
     {:n (count spikes)
      :mean-env-raw (mean (map :env-raw spikes))
      :mean-shaping (mean (map :shaping spikes))
      :mean-scaled-reward (mean (map :scaled-reward spikes))
      :max-scaled-reward (if (seq spikes) (apply max (map :scaled-reward spikes)) 0.0)
      :mean-delta (mean (map :delta spikes))
      :mean-advantage (mean (map :advantage spikes))
      :mean-v-s (mean (map :v-s spikes))
      :mean-realized-return (mean (map :realized-return spikes))
      :mean-ema-after (mean (map :ema spikes))
      :mean-scale-after (mean (map :scale spikes))}
     :post-kill-window
     {:n (count post)
      :mean-advantage (mean (map :advantage post))
      :turn-update-norm (get-in (group-norm-summary post) ["turn" :mean-update-norm])
      :fire-update-norm (get-in (group-norm-summary post) ["fire" :mean-update-norm])
      :aligned-fraction (if (seq post)
                          (/ (double (count (filter #(= :aligned (alignment-bin %)) post)))
                             (double (count post)))
                          0.0)
      :mean-update-norm (mean (for [d post
                                    g ["turn" "fire"]]
                                (get-in d [:group-stats g :update-norm] 0.0)))}}))

(defn- quantile [^doubles sorted ^double p]
  (let [n (alength sorted)]
    (aget sorted (max 0 (min (dec n) (long (Math/floor (* p (dec n)))))))))

(defn- paired-bootstrap [a-scores b-scores]
  (let [diffs (mapv - a-scores b-scores)
        n (count diffs)
        g (rng/make-rng boot-seed)
        boots (double-array boot-reps)]
    (dotimes [i boot-reps]
      (let [s (loop [k 0 acc 0.0]
                (if (< k n)
                  (recur (inc k) (+ acc (double (nth diffs (rng/next-int! g n)))))
                  acc))]
        (aset boots i (/ s (double n)))))
    (let [sorted (java.util.Arrays/copyOf boots boot-reps)
          _ (java.util.Arrays/sort sorted)]
      {:per-seed diffs
       :mean (mean diffs)
       :lo (quantile sorted 0.025)
       :hi (quantile sorted 0.975)
       :reps boot-reps :seed boot-seed})))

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
