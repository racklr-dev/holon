(ns doom.effectiveness-v3
  "Doom effectiveness round v3: defend-focused agent arms at 60 episodes and
  200-episode ceiling curves (defend agent/linear-Q, basic agent/linear-Q/
  scripted, health eps0.1). Adapter-only scenario copies; official files and
  engine/agent defaults unchanged."
  (:require [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [doom.agent :as agent]
            [doom.effectiveness-v2 :as v2]
            [doom.env :as denv]
            [doom.run :as run]
            [doom.scenarios :as sc]
            [holon.agent.loop :as loop]))

(def seeds [1 2 3 4 5])
(def episodes 60)
(def block-size 12)
(def curve-episodes 200)
(def curve-block-size 20)
(def out-dir "results/effectiveness-v3")

(def arm-specs
  {"policy-eta-0.01" {:policy {:eta 0.01}}
   "policy-tau-0.5" {:policy {:tau 0.5}}
   "joint-action-group" {:joint? true}
   "eps-0.1-eta-0.01" {:policy {:epsilon 0.1 :eta 0.01}}})

(def extra-specs
  {"default" {}
   "explore-eps0.1" {:policy {:epsilon 0.1}}})

(defn arm-names [] (vec (sort (keys arm-specs))))

(defn compound-action-groups
  "One 6-way product group of the scenario's two official action groups in
  official order: first group values outer, second group values inner."
  [scenario]
  (let [[g1 g2] (:action-groups scenario)]
    (when-not (and g1 g2)
      (throw (ex-info "compound group requires two official action groups"
                      {:scenario (:id scenario)})))
    (let [id1 (:id g1) id2 (:id g2)
          vals (vec (for [a (:actions g1) b (:actions g2)] [a b]))]
      [{:id :compound
        :components [id1 id2]
        :actions vals}])))

(defn arm-scenario [scenario-id arm]
  (let [base (sc/load-scenario scenario-id)
        spec (or (get arm-specs arm) (get extra-specs arm)
                 (throw (ex-info "unknown v3 arm" {:arm arm})))]
    (cond
      (:joint? spec) (assoc base :action-groups (compound-action-groups base))
      (:policy spec) (update base :policy merge (:policy spec))
      :else base)))

(defn- action-counts-update [m actions]
  (reduce (fn [acc [i a]] (assoc acc [i a] (inc (long (get acc [i a] 0)))))
          m (map-indexed vector actions)))

(defn run-v3-agent-seed
  "Run one v3 arm/scenario/seed for episodes-n episodes (no probes)."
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

(defn- baseline-strongest [v2sum scen]
  (let [pols [:linear-q :scripted :random]
        by (into {} (for [p pols]
                      [p (get-in v2sum [:long :summary scen p])]))
        strongest (first (sort-by (fn [[p s]] [(- (double (:mean-reward s))) (name p)]) by))]
    {:policy (first strongest) :summary (second strongest) :by-policy by}))

(def deltas {:basic 15.0 :health_gathering 15.0 :defend_the_center 0.3})

(defn floors-for [scen s]
  (case scen
    :basic (and (>= (double (:mean-reward s 0.0)) 0.0)
                (>= (long (:reached s 0)) 240))
    :defend_the_center (>= (double (:mean-reward s 0.0)) 4.0)
    :health_gathering (and (>= (double (:mean-reward s 0.0)) 500.0)
                           (>= (long (:reached s 0)) 180))))

(defn v3-adoption [arms-summary v2sum]
  (let [scenarios [:basic :health_gathering :defend_the_center]
        strongest (into {} (for [s scenarios] [s (baseline-strongest v2sum s)]))
        results
        (into {}
              (for [arm (sort (keys arms-summary))]
                [arm
                 (let [per-scen
                       (into {}
                             (for [s scenarios
                                   :let [a (get-in arms-summary [arm s])
                                         base (get strongest s)
                                         bpol (:policy base)
                                         bsum (:summary base)
                                         adiffs (vec (for [seed seeds]
                                                       (- (double (get-in a [:per-seed seed :mean-reward] 0.0))
                                                          (double (get-in v2sum [:long :summary s bpol :per-seed seed :mean-reward] 0.0)))))
                                         boot (v2/paired-bootstrap adiffs)
                                         floor (floors-for s a)]]
                               [s {:arm-summary a
                                   :baseline-policy bpol
                                   :baseline-mean (double (:mean-reward bsum 0.0))
                                   :diff (:mean boot)
                                   :ci-lo (double (:lo boot))
                                   :ci-hi (double (:hi boot))
                                   :paired-diffs (:per-seed boot)
                                   :delta (double (get deltas s))
                                   :non-inferior? (> (double (:lo boot)) (- (double (get deltas s))))
                                   :superior? (> (double (:lo boot)) 0.0)
                                   :floor-met? (boolean floor)}]))
                       ni-all (every? #(get-in per-scen [% :non-inferior?]) scenarios)
                       sup-any (some #(get-in per-scen [% :superior?]) scenarios)
                       floors-all (every? #(get-in per-scen [% :floor-met?]) scenarios)
                       branch-a (and ni-all floors-all)
                       branch-b (and sup-any ni-all)
                       adopt? (or branch-a branch-b)
                       health-m (double (get-in arms-summary [arm :health_gathering :mean-reward] 0.0))
                       defend-m (double (get-in arms-summary [arm :defend_the_center :mean-reward] 0.0))]
                   {:arm arm
                    :per-scenario per-scen
                    :non-inferior-all? (boolean ni-all)
                    :superior-any? (boolean sup-any)
                    :floors-met? (boolean floors-all)
                    :branch-a? (boolean branch-a)
                    :branch-b? (boolean branch-b)
                    :adopt? (boolean adopt?)
                    :health-mean health-m
                    :defend-mean defend-m})]))
        passing (vec (sort-by (fn [[arm r]] [(- (double (:health-mean r)))
                                              (- (double (:defend-mean r)))
                                              arm])
                              (filter (fn [[_ r]] (:adopt? r)) results)))
        adopted-arm (when (seq passing) (ffirst passing))]
    {:strongest-baselines (into {} (for [s scenarios]
                                     [s {:policy (get-in strongest [s :policy])
                                         :mean (double (get-in strongest [s :summary :mean-reward]))}]))
     :arms results
     :passing-arms (mapv first passing)
     :adopted-arm adopted-arm
     :adopted? (some? adopted-arm)
     :deltas deltas}))

(defn build-report [shard-dir v2sum-path]
  (let [shards (v2/collect-shards shard-dir)
        v2sum (edn/read-string (slurp v2sum-path))
        arm-rows (vec (mapcat :episodes (filter #(= :v3-arm-shard (:kind %)) shards)))
        curve-rows (vec (mapcat :episodes (filter #(= :curve-shard (:kind %)) shards)))
        curve-arm-rows (vec (mapcat :episodes (filter #(= :curve-arm-shard (:kind %)) shards)))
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
        curves
        (into {}
              (for [[s pols] [[:basic [:agent :linear-q :scripted]]
                              [:defend_the_center [:agent :linear-q]]]]
                [s (into {}
                         (for [pol pols
                               :let [rs (filter #(and (= s (:scenario %))
                                                      (= pol (:policy %))) curve-rows)]]
                           [pol {:summary (v2/summarize-policy rs)
                                 :block-means (v2/block-means rs :episode curve-block-size curve-episodes)}]))]))
        eps-rows (filter #(and (= :health_gathering (:scenario %))
                               (= "explore-eps0.1" (:arm %))) curve-arm-rows)
        health-curves (assoc (get-in v2sum [:curves :summary :health_gathering])
                             :explore-eps0.1 (v2/summarize-policy eps-rows))
        health-blocks (assoc (get-in v2sum [:curves :block-means :health_gathering])
                             :explore-eps0.1 (v2/block-means eps-rows :episode
                                                             curve-block-size curve-episodes))
        curves (assoc curves :health_gathering
                       (into {} (for [[p s] health-curves]
                                  [p {:summary s
                                      :block-means (get health-blocks p)}])))
        adoption (v3-adoption arm-summary v2sum)]
    {:arms {:summary arm-summary :block-means arm-blocks}
     :controls {:default (get-in v2sum [:long :summary])
                :baselines (into {} (for [s [:basic :health_gathering :defend_the_center]]
                                      [s (into {} (for [p [:linear-q :scripted :random]]
                                                    [p (get-in v2sum [:long :summary s p])]))]))}
     :curves curves
     :adoption adoption
     :rows {:arms (count arm-rows) :curves (count curve-rows)
            :curve-arm (count curve-arm-rows)}}))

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
                  res (run-v3-agent-seed sid arm seed eps block-size)]
              (write-edn! (:out opts) (assoc res :kind :v3-arm-shard))
              (println "v3 arm" arm sid seed "episodes" (count (:episodes res))))
      "curve" (let [sid (keyword (:scenario opts))
                    pol (keyword (:policy opts))
                    seed (parse-long (str (:seed opts)))
                    eps (parse-long (str (:episodes opts)))
                    res (if (= pol :agent)
                          (v2/run-agent-curve-seed sid seed eps)
                          (v2/run-baseline-seed sid pol seed eps))]
                (write-edn! (:out opts) (assoc res :kind :curve-shard))
                (println "v3 curve" pol sid seed "episodes" (count (:episodes res))))
      "curve-arm" (let [sid (keyword (:scenario opts))
                        arm (:arm opts)
                        seed (parse-long (str (:seed opts)))
                        eps (parse-long (str (:episodes opts)))
                        res (run-v3-agent-seed sid arm seed eps curve-block-size)]
                    (write-edn! (:out opts) (assoc res :kind :curve-arm-shard))
                    (println "v3 curve-arm" arm sid seed "episodes" (count (:episodes res))))
      "report" (let [rep (build-report (or (:shards opts) (str out-dir "/shards"))
                                       (or (:v2-summary opts)
                                           "../effectiveness-v2/summary.edn"))]
                 (write-edn! (or (:out opts) (str out-dir "/summary.edn")) rep)
                 (println "v3 report rows" (:rows rep) "adopted" (get-in rep [:adoption :adopted-arm]))
                 (println "adoption" (pr-str (:adoption rep))))
      (do (println "usage: doom.effectiveness-v3 {arm|curve|curve-arm|report} ...")
          (System/exit 2)))))
