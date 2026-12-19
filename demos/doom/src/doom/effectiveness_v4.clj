(ns doom.effectiveness-v4
  "Doom effectiveness round v4: defend seed-3 collapse diagnosis, tau
  annealing and generic Q-actor arms. Adapter-only scenario copies; official
  scenarios/engine defaults unchanged."
  (:require [clojure.data.json :as json]
            [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [doom.agent :as agent]
            [doom.effectiveness-v2 :as v2]
            [doom.effectiveness-v3 :as v3]
            [doom.env :as denv]
            [doom.run :as run]
            [doom.scenarios :as sc]
            [holon.agent.goals :as goals]
            [holon.agent.loop :as loop]))

(def seeds [1 2 3 4 5])
(def episodes 60)
(def block-size 12)
(def curve-episodes 200)
(def curve-block-size 20)
(def out-dir "results/effectiveness-v4")

(def tau-schedule {:start 1.0 :end 0.4 :decisions 6000})
(def q-opts {:q-actor true :eta 0.01 :lambda 0.8 :gamma 0.95
             :epsilon 0.1 :epsilon-min 0.02 :epsilon-decay 0.9995
             :rng-seed 17})

(def arm-specs
  {"tau-anneal" {:policy {:tau-schedule tau-schedule}}
   "tau-anneal+joint" {:policy {:tau-schedule tau-schedule} :joint? true}
   "tau-anneal+eps0.1" {:policy {:tau-schedule tau-schedule :epsilon 0.1}}
   "q-actor" {:policy q-opts}
   "q-actor+joint" {:policy q-opts :joint? true}})

(defn arm-names [] (vec (sort (keys arm-specs))))

(defn arm-scenario [scenario-id arm]
  (let [base (sc/load-scenario scenario-id)]
    (if (= arm "default")
      base
      (let [spec (or (get arm-specs arm)
                     (throw (ex-info "unknown v4 arm" {:arm arm})))]
        (cond-> (if (:policy spec)
                  (update base :policy merge (:policy spec))
                  base)
          (:joint? spec) (assoc :action-groups (v3/compound-action-groups base)))))))

(defn- action-counts-update [m actions]
  (reduce (fn [acc [i a]] (assoc acc [i a] (inc (long (get acc [i a] 0)))))
          m (map-indexed vector actions)))

(defn run-v4-agent-seed
  [scenario-id arm seed episodes-n block-size-n]
  (let [scenario (arm-scenario scenario-id arm)
        config (assoc scenario :seed seed :teacher? false)
        env (denv/sidecar-env config)
        max-steps (long (or (:max-steps scenario) 200))
        fs (long (or (:frame-skip scenario) 4))
        {:keys [agent space]} (agent/make-agent env scenario {:seed seed})
        eps (long episodes-n)
        bs (long block-size-n)]
    (try
      (let [rows
            (loop [agent agent ep 0 step-in-ep 0 ep-reward 0.0 ep-actions {}
                   out []]
              (if (>= ep eps)
                out
                (let [[agent' info] (loop/step! agent false)
                      shaped (double (:env-reward info 0.0))
                      reward (double (or (get-in info [:env-info :raw-reward]) shaped))
                      actions (:actions info)
                      step-in-ep' (inc step-in-ep)
                      ep-reward' (+ ep-reward reward)
                      ep-actions' (action-counts-update ep-actions actions)
                      done? (boolean (:done? info))
                      episode-end? (or done? (>= step-in-ep' max-steps))]
                  (if episode-end?
                    (let [rec {:scenario scenario-id :arm arm :policy :agent
                               :seed seed :episode ep
                               :config-hash (:config-hash scenario)
                               :reward ep-reward' :steps step-in-ep'
                               :frames (* step-in-ep' fs)
                               :done? done? :reached? (v2/threshold-hit? scenario ep-reward')
                               :block (* bs (quot ep bs))
                               :action-counts ep-actions
                               :feature-width (:n space)}
                          out' (conj out rec)]
                      (if (>= (inc ep) eps)
                        out'
                        (let [agent'' (if done?
                                        agent'
                                        (run/reset-agent-episode agent' env))]
                          (recur agent'' (inc ep) 0 0.0 {} out'))))
                    (recur agent' ep step-in-ep' ep-reward' ep-actions' out)))))]
        {:scenario scenario-id :arm arm :seed seed :episodes rows})
      (finally (denv/close-env! env)))))

(defn- entropy-of-probs [probs]
  (reduce + 0.0
          (for [^doubles p probs
                :let [e (reduce + 0.0
                                (for [i (range (alength p))
                                      :let [x (double (aget p i))]
                                      :when (> x 0.0)]
                                  (- (* x (Math/log x)))))]]
            e)))

(defn- mean [xs]
  (if (seq xs) (/ (reduce + 0.0 (map double xs)) (double (count xs))) 0.0))

(defn- period-marginals [scenario rs]
  (let [specs (mapv (fn [i g] [i (:id g) (vec (:actions g))])
                    (range) (:action-groups scenario))]
    (into {}
          (for [[i gid actions] specs
                :let [counts (into {}
                                   (for [a (range (count actions))]
                                     [a (reduce + 0
                                                (for [ep rs]
                                                  (long (get (:action-counts ep) [i a] 0))))]))
                      total (reduce + 0 (vals counts))]]
            [gid (into {}
                       (for [[a c] counts]
                         [(keyword (nth actions a))
                          (if (pos? total) (/ (double c) (double total)) 0.0)]))]))))

(defn diagnose-defend-seed3!
  "Passive diagnosis of defend_the_center agent seed 3 over 200 episodes:
  per-episode action counts, per-group action marginals, mean policy entropy,
  drive/focus/feature diagnostics, and a decision trace for selected episodes.
  Writes artifacts and returns data."
  [outdir]
  (let [scenario (sc/load-scenario :defend_the_center)
        seed 3
        config (assoc scenario :seed seed :teacher? false)
        env (denv/sidecar-env config)
        max-steps (long (:max-steps scenario))
        fs (long (or (:frame-skip scenario) 4))
        n-groups (count (:action-groups scenario))
        {:keys [agent space]} (agent/make-agent env scenario {:seed seed})
        trace-eps #{0 1 2 50 100 150 199}]
    (try
      (let [result
            (loop [agent agent ep 0 step-in-ep 0 ep-reward 0.0 ep-actions {}
                   ep-ent-sum 0.0 ep-decisions 0 ep-drives [] ep-focus []
                   episodes [] trace []]
              (if (>= ep 200)
                {:episodes episodes :trace trace}
                (let [obs-before (:obs agent)
                      needs (:needs agent)
                      values-before (merge (:values agent)
                                           (:need-values obs-before {}))
                      drives (if (seq needs)
                               (goals/drives needs values-before)
                               {})
                      drive-sum (double (reduce + 0.0 (vals drives)))
                      [agent' info] (loop/step! agent true)
                      shaped (double (:env-reward info 0.0))
                      reward (double (or (get-in info [:env-info :raw-reward]) shaped))
                      actions (:actions info)
                      amap (get-in info [:env-info :actions-map] {})
                      probs (:probs info)
                      ent (double (entropy-of-probs probs))
                      step-in-ep' (inc step-in-ep)
                      ep-reward' (+ ep-reward reward)
                      ep-actions' (action-counts-update ep-actions actions)
                      ep-drives' (conj ep-drives drive-sum)
                      ep-focus' (conj ep-focus (vec (:focus info)))
                      step-ent (+ ep-ent-sum ent)
                      step-dec (inc (long ep-decisions))
                      done? (boolean (:done? info))
                      episode-end? (or done? (>= step-in-ep' max-steps))
                      trace'
                      (if (contains? trace-eps ep)
                        (conj trace
                              {:episode ep :decision step-in-ep'
                               :actions (vec actions)
                               :action-map (into {} (for [[k v] amap]
                                                      [(name k) (name v)]))
                               :probs (mapv (fn [^doubles p] (vec p)) probs)
                               :entropy-sum ent
                               :phase (name (or (get-in obs-before [:phase]) :unknown))
                               :health (get-in obs-before [:scalars :health])
                               :ammo (get-in obs-before [:scalars :ammo])
                               :enemy-count (get-in obs-before [:targets :enemy-count])
                               :enemy-bearing (get-in obs-before [:targets :enemy-bearing])
                               :need-values (into {} (for [[k v] (:need-values obs-before {})]
                                                       [(name k) (double v)]))
                               :drives (into {} (for [[k v] drives]
                                                  [(name k) (double v)]))
                               :focus-count (count (:focus info))
                               :feature-width (alength ^longs (:phi info))
                               :reward reward :done? done?})
                        trace)]
                  (if episode-end?
                    (let [rec {:episode ep :reward ep-reward' :steps step-in-ep'
                               :frames (* step-in-ep' fs)
                               :done? done? :reached? (v2/threshold-hit? scenario ep-reward')
                               :block (* 20 (quot ep 20))
                               :action-counts ep-actions
                               :mean-entropy-sum (/ step-ent (double (max 1 step-dec)))
                               :mean-entropy-avg (/ step-ent
                                                    (double (max 1 step-dec))
                                                    (double (max 1 n-groups)))
                               :mean-drive (mean ep-drives')
                               :min-drive (when (seq ep-drives')
                                            (reduce min ep-drives'))
                               :focus-count (count (distinct (mapcat identity ep-focus')))
                               :attention? true
                               :feature-width (:n space)
                               :base-feature-width (:n space)
                               :where-width 0}
                          episodes' (conj episodes rec)]
                      (if (>= (inc ep) 200)
                        {:episodes episodes' :trace trace'}
                        (let [agent'' (if done?
                                        agent'
                                        (run/reset-agent-episode agent' env))]
                          (recur agent'' (inc ep) 0 0.0 {} 0.0 0 [] []
                                 episodes' trace'))))
                    (recur agent' ep step-in-ep' ep-reward' ep-actions' step-ent
                           step-dec ep-drives' ep-focus' episodes trace')))))
            episodes (:episodes result)
            trace (:trace result)
            v3-shard (try (edn/read-string
                           (slurp "results/effectiveness-v3/shards/curve-defend_the_center-agent-3.edn"))
                          (catch Exception _ nil))
            v3eps (:episodes v3-shard)
            keys-match? (fn [ks]
                          (when v3-shard
                            (= (mapv #(select-keys % ks) episodes)
                               (mapv #(select-keys % ks) v3eps))))
            matches-core? (keys-match? [:episode :reward :steps :reached?])
            matches-actions? (when v3-shard
                               (= (mapv :action-counts episodes)
                                  (mapv :action-counts v3eps)))
            matches-diag? (keys-match? [:mean-drive :min-drive :focus-count
                                        :feature-width :base-feature-width
                                        :where-width])
            match? (and matches-core? matches-actions? matches-diag?)
            periods
            (into {}
                  (for [[label lo hi] [["0-49" 0 49] ["50-99" 50 99]
                                       ["100-149" 100 149] ["150-199" 150 199]]
                        :let [rs (filterv #(and (>= (long (:episode %)) lo)
                                               (<= (long (:episode %)) hi))
                                          episodes)]]
                    [label {:n (count rs)
                            :mean-reward (mean (map :reward rs))
                            :mean-entropy-sum (mean (map :mean-entropy-sum rs))
                            :mean-entropy-avg (mean (map :mean-entropy-avg rs))
                            :mean-drive (mean (map :mean-drive rs))
                            :marginals (period-marginals scenario rs)}]))]
        (io/make-parents (str outdir "/x"))
        (spit (str outdir "/summary.edn")
              (pr-str {:seed seed :scenario :defend_the_center :episodes 200
                       :matches-v3-200-shard? (boolean match?)
                       :matches-v3 {:episodes (boolean matches-core?)
                                    :action-counts (boolean matches-actions?)
                                    :drives-focus-features (boolean matches-diag?)}
                       :periods periods}))
        (spit (str outdir "/episodes.jsonl")
              (str (str/join "\n" (map json/write-str episodes)) "\n"))
        (spit (str outdir "/trace.jsonl")
              (str (str/join "\n" (map json/write-str trace)) "\n"))
        {:summary-file (str outdir "/summary.edn")
         :episodes episodes :trace trace :matches-v3? (boolean match?)
         :matches-v3-details {:episodes (boolean matches-core?)
                              :action-counts (boolean matches-actions?)
                              :drives-focus-features (boolean matches-diag?)}})
      (finally (denv/close-env! env)))))

(defn build-report [shard-dir v2sum-path v3sum-path]
  (let [shards (v2/collect-shards shard-dir)
        v2sum (edn/read-string (slurp v2sum-path))
        v3sum (edn/read-string (slurp v3sum-path))
        arm-rows (vec (mapcat :episodes (filter #(= :v4-arm-shard (:kind %)) shards)))
        curve-rows (vec (mapcat :episodes (filter #(= :curve-arm-shard (:kind %)) shards)))
        arm-summary
        (into {}
              (for [arm (arm-names)]
                [arm (into {}
                           (for [s [:basic :health_gathering :defend_the_center]
                                 :let [rs (filter #(and (= arm (:arm %))
                                                        (= s (:scenario %))) arm-rows)]]
                             [s (v2/summarize-policy rs)]))]))
        arm-blocks
        (into {}
              (for [arm (arm-names)]
                [arm (into {}
                           (for [s [:basic :health_gathering :defend_the_center]
                                 :let [rs (filter #(and (= arm (:arm %))
                                                        (= s (:scenario %))) arm-rows)]]
                             [s (v2/block-means rs :episode block-size episodes)]))]))
        adoption (v3/v3-adoption arm-summary v2sum)
        v4-curves
        (into {}
              (for [arm (sort (distinct (map :arm curve-rows)))]
                [arm
                 (into {}
                       (for [s (sort (distinct (map :scenario (filter #(= arm (:arm %)) curve-rows))))]
                         [s {:summary (v2/summarize-policy
                                       (filter #(and (= arm (:arm %))
                                                     (= s (:scenario %))) curve-rows))
                             :block-means (v2/block-means
                                           (filter #(and (= arm (:arm %))
                                                         (= s (:scenario %))) curve-rows)
                                           :episode curve-block-size curve-episodes)}]))]))]
    {:arms {:summary arm-summary :block-means arm-blocks}
     :controls {:default (get-in v2sum [:long :summary])
                :baselines (into {} (for [s [:basic :health_gathering :defend_the_center]]
                                      [s (into {} (for [p [:linear-q :scripted :random]]
                                                    [p (get-in v2sum [:long :summary s p])]))]))}
     :reference-curves (get v3sum :curves)
     :curves v4-curves
     :adoption adoption
     :rows {:arms (count arm-rows) :curves (count curve-rows)}}))

(defn- write-edn! [path v]
  (io/make-parents path)
  (spit path (pr-str v)))

(defn- parse-args [args]
  (loop [xs args m {}]
    (if (seq xs)
      (let [k (first xs)]
        (if (str/starts-with? k "--")
          (recur (nnext xs) (assoc m (keyword (subs k 2)) (second xs)))
          (recur (next xs) m)))
      m)))

(defn -main [& args]
  (let [cmd (first args)
        opts (parse-args (rest args))]
    (case cmd
      "arm" (let [sid (keyword (:scenario opts))
                  arm (:arm opts)
                  seed (parse-long (str (:seed opts)))
                  eps (parse-long (str (:episodes opts)))
                  res (run-v4-agent-seed sid arm seed eps block-size)]
              (write-edn! (:out opts) (assoc res :kind :v4-arm-shard))
              (println "v4 arm" arm sid seed "episodes" (count (:episodes res))))
      "curve-arm" (let [sid (keyword (:scenario opts))
                        arm (:arm opts)
                        seed (parse-long (str (:seed opts)))
                        eps (parse-long (str (:episodes opts)))
                        res (run-v4-agent-seed sid arm seed eps curve-block-size)]
                    (write-edn! (:out opts) (assoc res :kind :curve-arm-shard))
                    (println "v4 curve" arm sid seed "episodes" (count (:episodes res))))
      "diagnose" (let [res (diagnose-defend-seed3!
                            (or (:outdir opts) (str out-dir "/diagnose-seed3")))]
                   (println "diagnose seed3 matches v3?" (:matches-v3? res)
                            "episodes" (count (:episodes res)) "trace" (count (:trace res))))
      "report" (let [rep (build-report (or (:shards opts) (str out-dir "/shards"))
                                       (or (:v2-summary opts) "results/effectiveness-v2/summary.edn")
                                       (or (:v3-summary opts) "results/effectiveness-v3/summary.edn"))]
                 (write-edn! (or (:out opts) (str out-dir "/summary.edn")) rep)
                 (println "v4 report rows" (:rows rep) "adopted"
                          (get-in rep [:adoption :adopted-arm]))
                 (println "adoption" (pr-str (:adoption rep))))
      (do (println "usage: doom.effectiveness-v4 {arm|curve-arm|diagnose|report} ...")
          (System/exit 2)))))
