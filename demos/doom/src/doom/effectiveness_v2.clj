(ns doom.effectiveness-v2
  "Doom effectiveness round v2: pre-registered long-horizon 60-episode
  benchmark (all policies), health_gathering diagnosis arms with frozen
  outcome-independent V calibration, 200-episode ceiling curves, and report
  aggregation. Adapter/demo only; official scenario files and engine defaults
  are unchanged."
  (:require [clojure.data.json :as json]
            [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [doom.agent :as agent]
            [doom.env :as denv]
            [doom.run :as run]
            [doom.scenarios :as sc]
            [holon.agent.loop :as loop]
            [holon.rng :as rng]))

(def scenarios [:basic :health_gathering :defend_the_center])
(def seeds [1 2 3 4 5])
(def episodes 60)
(def block-size 12)
(def curve-episodes 200)
(def curve-block-size 20)
(def boot-seed 20261217)
(def boot-reps 10000)
(def gamma 0.95)
(def probe-checkpoints #{0 15 30 45 59})
(def out-dir "results/effectiveness-v2")

(def arms
  {"default" {}
   "explore-eps0.1" {:policy {:epsilon 0.1}}
   "critic-c1" {:critic {:lambda 0.8}}
   "critic-alpha0.01" {:critic {:alpha 0.01}}
   "critic-c1+alpha0.01" {:critic {:lambda 0.8 :alpha 0.01}}
   "channel-norm-a5" {:credit {:channel-normalize true}}
   "env-only" {:credit {:w-drive 0.0 :w-env 1.0 :w-feedback 0.0}}
   "tm-off" {:tm? false}})

(def critic-arms #{"default" "critic-c1" "critic-alpha0.01"
                   "critic-c1+alpha0.01"})

(defn arm-names [] (vec (sort (keys arms))))

(defn arm-scenario
  "Official scenario plus only the arm's fixed opt-in overrides."
  [scenario-id arm]
  (let [sc (sc/load-scenario scenario-id)
        spec (get arms arm)]
    (when (nil? spec)
      (throw (ex-info "unknown effectiveness-v2 arm" {:arm arm})))
    (cond-> sc
      (:policy spec) (update :policy merge (:policy spec))
      (:critic spec) (update :critic merge (:critic spec))
      (:credit spec) (update :credit merge (:credit spec)))))

(defn arm-agent-opts [arm seed]
  (merge {:seed seed :attention? true :tm? (not= arm "tm-off")}
         (when (= arm "tm-off") {:tm? false})))

(defn threshold-hit? [scenario reward]
  (let [t (:threshold scenario)
        v (double (or (:value t) 0.0))]
    (if (= :>= (:op t :>=))
      (>= (double reward) v)
      (<= (double reward) v))))

(defn- action-counts-update [m actions]
  (reduce (fn [acc [i a]] (assoc acc [i a] (inc (long (get acc [i a] 0)))))
          m (map-indexed vector actions)))

(defn copy-policy-weights [policy]
  (mapv (fn [g] (aclone ^doubles (:weights g))) (:groups policy)))

(defn copy-critic-weights [critic]
  (aclone ^doubles (:weights critic)))

(defn install-weights! [agent snapshot]
  (doseq [[g ws] (map vector (:groups (:policy agent))
                       (:policy-weights snapshot))]
    (System/arraycopy ^doubles ws 0 ^doubles (:weights g) 0 (alength ^doubles ws)))
  (System/arraycopy ^doubles (:critic-weights snapshot) 0
                    ^doubles (:weights (:critic agent)) 0
                    (alength ^doubles (:critic-weights snapshot)))
  agent)

(defn probe-v-calibration
  "One frozen policy/critic evaluation probe episode from snapshot; records
  every decision's pre-update V(s), realized discounted composed-reward G,
  and current-observation alignment (no future-outcome conditioning)."
  [scenario-id arm seed checkpoint snapshot]
  (let [scenario (arm-scenario scenario-id arm)
        probe-seed (+ 500 (long seed))
        config (assoc scenario :seed probe-seed :teacher? false)
        env (denv/sidecar-env config)
        max-steps (long (or (:max-steps scenario) 200))
        fs (long (or (:frame-skip scenario) 4))]
    (try
      (let [{:keys [agent space]} (agent/make-agent
                                   env scenario
                                   (arm-agent-opts arm probe-seed))
            agent (install-weights! agent snapshot)
            agent (-> agent
                      (assoc-in [:policy :eta] 0.0)
                      (assoc-in [:critic :alpha] 0.0))
            decisions
            (loop [agent agent step 0 out []]
              (if (>= step max-steps)
                out
                (let [obs-before (:obs agent)
                      [agent' info] (loop/step! agent true)
                      composed (double (:reward info 0.0))
                      done? (boolean (:done? info))
                      targets (:targets obs-before {})
                      bearing (:enemy-bearing targets)
                      aligned? (and (pos? (long (or (:enemy-count targets) 0)))
                                    (some? bearing)
                                    (<= (Math/abs (double bearing)) 0.12))
                      out' (conj out {:arm arm :scenario scenario-id
                                      :seed seed :checkpoint checkpoint
                                      :probe-seed probe-seed
                                      :decision (inc step)
                                      :v (double (or (:v-s info) 0.0))
                                      :reward composed
                                      :aligned? (boolean aligned?)
                                      :enemy-bearing (when (some? bearing)
                                                       (double bearing))
                                      :enemy-count (long (or (:enemy-count targets) 0))
                                      :feature-width (alength ^longs (:phi info))})]
                  (if done?
                    out'
                    (recur agent' (inc step) out')))))
            n (count decisions)
            with-g (loop [i (dec n) next-g 0.0 out {}]
                     (if (>= i 0)
                       (let [d (nth decisions i)
                             g (+ (double (:reward d)) (* gamma next-g))]
                         (recur (dec i) g (assoc out i (assoc d :g g
                                                              :v-g (- (double (:v d)) g)))))
                       (mapv #(get out %) (range n))))]
        (assoc (first with-g)
               :calibration-decisions with-g
               :probe-episode-count n
               :probe-steps (* n 1)))
      (finally (denv/close-env! env)))))

(defn run-arm-seed
  "Run 60 training episodes for one arm/scenario/seed; return episode rows and
  (for critic arms on health) frozen checkpoint probe calibration decisions."
  [scenario-id arm seed]
  (let [scenario (arm-scenario scenario-id arm)
        config (assoc scenario :seed seed :teacher? false)
        env (denv/sidecar-env config)
        max-steps (long (or (:max-steps scenario) 200))
        fs (long (or (:frame-skip scenario) 4))
        {:keys [agent space]}
        (agent/make-agent env scenario (arm-agent-opts arm seed))
        want-probes? (and (contains? critic-arms arm)
                          (= scenario-id :health_gathering))]
    (try
      (let [result
            (loop [agent agent ep 0 step-in-ep 0 ep-reward 0.0 ep-actions {}
                   eps-out [] snapshots {}]
              (if (>= ep (long episodes))
                {:episodes eps-out :snapshots snapshots}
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
                    (let [ep-row {:scenario scenario-id :arm arm :policy :agent
                                  :seed seed :episode ep
                                  :config-hash (:config-hash scenario)
                                  :reward ep-reward' :steps step-in-ep'
                                  :frames (* step-in-ep' fs)
                                  :done? done? :reached? (threshold-hit? scenario ep-reward')
                                  :block (* block-size (quot ep block-size))
                                  :action-counts ep-actions
                                  :feature-width (:n space)}
                          snapshots' (if (and want-probes?
                                              (contains? probe-checkpoints ep))
                                       (assoc snapshots ep
                                              {:policy-weights (copy-policy-weights (:policy agent'))
                                               :critic-weights (copy-critic-weights (:critic agent'))})
                                       snapshots)
                          episodes' (conj eps-out ep-row)]
                      (if (>= (inc ep) (long episodes))
                        {:episodes episodes' :snapshots snapshots'}
                        (let [agent'' (if done?
                                        agent'
                                        (run/reset-agent-episode agent' env))]
                          (recur agent'' (inc ep) 0 0.0 {} episodes' snapshots'))))
                    (recur agent' ep step-in-ep' ep-reward' ep-actions'
                           eps-out snapshots)))))
            episodes (:episodes result)
            snapshots (:snapshots result)
            calibration
            (if want-probes?
              (vec (mapcat (fn [cp]
                             (:calibration-decisions
                              (probe-v-calibration scenario-id arm seed cp
                                                   (get snapshots cp))))
                           (sort probe-checkpoints)))
              [])]
        {:scenario scenario-id :arm arm :seed seed
         :episodes episodes
         :calibration calibration})
      (finally (denv/close-env! env)))))

(defn run-baseline-seed [scenario-id policy seed episodes-n]
  (let [scenario (sc/load-scenario scenario-id)
        bs (if (> (long episodes-n) (long episodes)) curve-block-size block-size)
        r (run/run-baseline scenario policy {:seed seed :episodes episodes-n
                                             :max-steps (:max-steps scenario)})]
    {:scenario scenario-id :policy policy :seed seed
     :episodes (mapv #(assoc % :block (* bs (quot (long (:episode %)) bs))) (:episodes r))}))

(defn run-agent-curve-seed [scenario-id seed episodes-n]
  (let [scenario (sc/load-scenario scenario-id)
        r (run/run-agent scenario {:seed seed :episodes episodes-n
                                   :max-steps (:max-steps scenario)})]
    {:scenario scenario-id :policy :agent :seed seed
     :episodes (mapv #(assoc % :block (* curve-block-size
                                          (quot (long (:episode %)) curve-block-size)))
                     (:episodes r))}))

;; --- aggregation / reporting ------------------------------------------------

(defn- mean [xs]
  (if (seq xs) (/ (reduce + 0.0 (map double xs)) (double (count xs))) 0.0))

(defn- sd [xs]
  (if (> (count xs) 1)
    (let [m (mean xs)
          v (/ (reduce + 0.0 (map #(let [d (- (double %) m)] (* d d)) xs))
               (double (dec (count xs))))]
      (Math/sqrt v))
    0.0))

(defn- quantile [^doubles sorted ^double p]
  (let [n (alength sorted)]
    (aget sorted (max 0 (min (dec n)
                             (long (Math/floor (* p (dec n)))))))))

(defn paired-bootstrap
  "Paired bootstrap over per-seed differences (a - b): 10,000 resamples seed
  20261217, percentile 95% CI."
  [a-diffs]
  (let [diffs (vec (map double a-diffs))
        n (count diffs)
        r (rng/make-rng boot-seed)
        boots (double-array boot-reps)]
    (dotimes [i boot-reps]
      (let [s (loop [k 0 acc 0.0]
                (if (< k n)
                  (recur (inc k) (+ acc (double (nth diffs (rng/next-int! r n)))))
                  acc))]
        (aset boots i (/ s (double n)))))
    (java.util.Arrays/sort boots)
    {:mean (mean diffs)
     :lo (quantile boots 0.025)
     :hi (quantile boots 0.975)
     :per-seed diffs
     :reps boot-reps :seed boot-seed}))

(defn block-means [rows _block-key block-size n-episodes]
  (into {}
        (for [b (range 0 (long (Math/ceil (/ (double n-episodes)
                                             (double block-size)))))]
          [(* b block-size)
           (mean (for [r rows
                       :when (= (quot (long (:episode r 0)) (long block-size))
                                (long b))]
                   (:reward r)))])))

(defn summarize-policy [rows]
  (let [reached (count (filter :reached? rows))]
    {:n (count rows)
     :mean-reward (mean (map :reward rows))
     :sd-reward (sd (map :reward rows))
     :mean-steps (mean (map :steps rows))
     :reached reached
     :per-seed (into {} (for [s (sort (distinct (map :seed rows)))]
                          [s {:n (count (filter #(= s (:seed %)) rows))
                              :mean-reward (mean (map :reward (filter #(= s (:seed %)) rows)))
                              :reached (count (filter :reached? (filter #(= s (:seed %)) rows)))}]))}))

(defn v-calibration-stats [rows]
  (let [rows (vec rows)
        all (when (seq rows)
              (let [vs (mapv :v rows) gs (mapv :g rows)
                    bias (mapv - vs gs)
                    mv (mean vs) mg (mean gs)
                    cov (mean (map (fn [v g] (* (- v mv) (- g mg))) vs gs))
                    sdv (Math/sqrt (mean (map #(let [d (- (double %) mv)] (* d d)) vs)))
                    sdg (Math/sqrt (mean (map #(let [d (- (double %) mg)] (* d d)) gs)))]
                {:n (count rows)
                 :mean-v mv :mean-g mg
                 :bias (mean bias)
                 :rmse (Math/sqrt (mean (map #(* (double %) (double %)) bias)))
                 :corr (if (and (pos? sdv) (pos? sdg)) (/ cov (* sdv sdg)) 0.0)}))
        aligned (filter :aligned? rows)
        al (when (seq aligned)
             (let [vs (mapv :v aligned) gs (mapv :g aligned)
                   bias (mapv - vs gs)
                   mv (mean vs) mg (mean gs)
                   cov (mean (map (fn [v g] (* (- v mv) (- g mg))) vs gs))
                   sdv (Math/sqrt (mean (map #(let [d (- (double %) mv)] (* d d)) vs)))
                   sdg (Math/sqrt (mean (map #(let [d (- (double %) mg)] (* d d)) gs)))]
               {:n (count aligned)
                :mean-v mv :mean-g mg
                :bias (mean bias)
                :rmse (Math/sqrt (mean (map #(* (double %) (double %)) bias)))
                :corr (if (and (pos? sdv) (pos? sdg)) (/ cov (* sdv sdg)) 0.0)}))]
    {:all-states all :aligned-current-observation al}))

(defn read-edn-file [p]
  (when (.exists (io/file p)) (edn/read-string (slurp p))))

(defn collect-shards [dir]
  (let [files (->> (file-seq (io/file dir))
                   (filter #(and (.isFile ^java.io.File %)
                                 (str/ends-with? (.getName ^java.io.File %) ".edn")))
                   sort)]
    (mapv #(edn/read-string (slurp %)) files)))

(defn adoption
  [long-summary arms-summary health-calibration]
  (let [health-base (into {} (for [p [:linear-q :scripted :random]]
                               [p (get-in long-summary [:health_gathering p :mean-reward])]))
        strongest (first (sort-by (fn [[p m]] [(- (double m)) (name p)]) health-base))
        [base-policy base-mean] strongest
        default-health (get-in arms-summary ["default" :health_gathering :mean-reward])
        default-basic (get-in arms-summary ["default" :basic :mean-reward])
        default-defend (get-in arms-summary ["default" :defend_the_center :mean-reward])
        default-basic-reached (get-in arms-summary ["default" :basic :reached])
        default-defend-reached (get-in arms-summary ["default" :defend_the_center :reached])
        per-seed-arm-mean (fn [arm scen]
                            (into {} (for [s (get-in arms-summary [arm scen :per-seed])]
                                       [(key s) (:mean-reward (val s))])))
        per-seed-base-mean (fn [policy scen]
                             (into {} (for [s (get-in long-summary [scen policy :per-seed])]
                                        [(key s) (:mean-reward (val s))])))
        arm-results
        (into {}
              (for [arm (sort (keys arms-summary))]
                [arm
                 (let [hm (get-in arms-summary [arm :health_gathering :mean-reward])
                       am (per-seed-arm-mean arm :health_gathering)
                       bm (per-seed-base-mean base-policy :health_gathering)
                       diffs (vec (for [s seeds]
                                    (- (double (get am s 0.0))
                                       (double (get bm s 0.0)))))
                       boot (paired-bootstrap diffs)
                       basic-m (get-in arms-summary [arm :basic :mean-reward])
                       defend-m (get-in arms-summary [arm :defend_the_center :mean-reward])
                       basic-r (get-in arms-summary [arm :basic :reached])
                       defend-r (get-in arms-summary [arm :defend_the_center :reached])
                       basic-ok (and (>= (double basic-m)
                                         (- (double default-basic)
                                            (max 1.0 (* 0.05 (Math/abs (double default-basic))))))
                                     (>= (long basic-r) (- (long default-basic-reached) 3)))
                       defend-ok (and (>= (double defend-m)
                                          (- (double default-defend)
                                             (max 1.0 (* 0.05 (Math/abs (double default-defend))))))
                                      (>= (long defend-r) (- (long default-defend-reached) 3)))]
                   {:arm arm
                    :health-mean (double hm)
                    :health-vs-strongest-base-diff (- (double hm) (double base-mean))
                    :health-vs-strongest-bootstrap boot
                    :health-efficacy-pass? (pos? (double (:lo boot)))
                    :basic-mean (double basic-m)
                    :basic-reached (long basic-r)
                    :basic-no-regression? (boolean basic-ok)
                    :defend-mean (double defend-m)
                    :defend-reached (long defend-r)
                    :defend-no-regression? (boolean defend-ok)
                    :calibration (get health-calibration arm)
                    :adopt? (and (pos? (double (:lo boot)))
                                 basic-ok defend-ok)})]))
        adopted (vec (for [[arm r] arm-results :when (:adopt? r)] arm))]
    {:strongest-baseline {:health-policy base-policy :health-mean base-mean
                          :baseline-means health-base}
     :arms arm-results
     :adopted-arms adopted
     :any-adopted? (boolean (seq adopted))}))

(defn build-report [shard-dir]
  (let [shards (collect-shards shard-dir)
        arm-shards (filter #(= :arm-shard (:kind %)) shards)
        base-shards (filter #(= :baseline-shard (:kind %)) shards)
        curve-shards (filter #(= :curve-shard (:kind %)) shards)
        arm-rows (vec (mapcat :episodes arm-shards))
        base-rows (vec (mapcat :episodes base-shards))
        curve-rows (vec (mapcat :episodes curve-shards))
        cal-rows (vec (mapcat (fn [s] (or (:calibration s) [])) arm-shards))
        long-summary
        (into {}
              (for [scen scenarios]
                [scen (into {}
                            (for [policy [:agent :linear-q :scripted :random]
                                  :let [rs (if (= policy :agent)
                                             (filter #(and (= scen (:scenario %))
                                                           (= "default" (:arm %)))
                                                     arm-rows)
                                             (filter #(and (= scen (:scenario %))
                                                           (= policy (:policy %)))
                                                     base-rows))]]
                              [policy (summarize-policy rs)]))]))
        arms-summary
        (into {}
              (for [arm (arm-names)]
                [arm (into {}
                           (for [scen scenarios]
                             [scen (summarize-policy
                                    (filter #(and (= arm (:arm %))
                                                  (= scen (:scenario %)))
                                            arm-rows))]))]))
        health-cal
        (into {}
              (for [arm (sort (distinct (map :arm cal-rows)))]
                [arm (v-calibration-stats
                      (filter #(and (= arm (:arm %))
                                    (= :health_gathering (:scenario %)))
                              cal-rows))]))
        adopt-map (adoption long-summary arms-summary health-cal)]
    {:long {:summary long-summary
            :block-means
            (into {}
                  (for [scen scenarios]
                    [scen
                     (into {}
                           (for [policy [:agent :linear-q :scripted :random]
                                 :let [rs (if (= policy :agent)
                                            (filter #(and (= scen (:scenario %))
                                                          (= "default" (:arm %))) arm-rows)
                                            (filter #(and (= scen (:scenario %))
                                                          (= policy (:policy %))) base-rows))]]
                             [policy (block-means rs :block block-size episodes)]))]))}
     :arms {:summary arms-summary
            :block-means
            (into {}
                  (for [arm (arm-names)]
                    [arm
                     (into {}
                           (for [scen scenarios
                                 :let [rs (filter #(and (= arm (:arm %))
                                                        (= scen (:scenario %))) arm-rows)]]
                             [scen (block-means rs :block block-size episodes)]))]))}
     :curves {:summary
              (into {}
                    (for [scen (sort (distinct (map :scenario curve-rows)))]
                      [scen
                       (into {}
                             (for [policy [:agent :linear-q]]
                               [policy (summarize-policy
                                        (filter #(and (= scen (:scenario %))
                                                      (= policy (:policy %)))
                                                curve-rows))]))]))
              :block-means
              (into {}
                    (for [scen (sort (distinct (map :scenario curve-rows)))]
                      [scen
                       (into {}
                             (for [policy [:agent :linear-q]]
                               [policy (block-means
                                        (filter #(and (= scen (:scenario %))
                                                      (= policy (:policy %)))
                                                curve-rows)
                                        :block curve-block-size curve-episodes)]))]))}
     :calibration health-cal
     :adoption adopt-map
     :rows {:episodes (count (concat arm-rows base-rows curve-rows))
            :arm (count arm-rows) :baseline (count base-rows)
            :curve (count curve-rows) :calibration (count cal-rows)}}))

;; --- CLI --------------------------------------------------------------------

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
                  res (run-arm-seed sid arm seed)]
              (write-edn! (:out opts) (assoc res :kind :arm-shard))
              (println "arm" arm "scenario" sid "seed" seed "episodes" (count (:episodes res))
                       "calibration" (count (:calibration res))))
      "baseline" (let [sid (keyword (:scenario opts))
                       policy (keyword (:policy opts))
                       seed (parse-long (str (:seed opts)))
                       eps (parse-long (str (:episodes opts)))
                       res (run-baseline-seed sid policy seed eps)]
                   (write-edn! (:out opts) (assoc res :kind :baseline-shard))
                   (println "baseline" policy "scenario" sid "seed" seed "episodes" (count (:episodes res))))
      "curve" (let [sid (keyword (:scenario opts))
                    policy (keyword (:policy opts))
                    seed (parse-long (str (:seed opts)))
                    eps (parse-long (str (:episodes opts)))
                    res (if (= policy :agent)
                          (run-agent-curve-seed sid seed eps)
                          (run-baseline-seed sid policy seed eps))]
                (write-edn! (:out opts) (assoc res :kind :curve-shard))
                (println "curve" policy "scenario" sid "seed" seed "episodes" (count (:episodes res))))
      "report" (let [rep (build-report (or (:shards opts) (str out-dir "/shards")))]
                 (write-edn! (or (:out opts) (str out-dir "/summary.edn")) rep)
                 (println "report rows" (:rows rep) "adopted" (get-in rep [:adoption :adopted-arms]))
                 (println "long summary" (pr-str (:summary (:long rep))))
                 (println "adoption" (pr-str (:adoption rep))))
      (do (println "usage: doom.effectiveness-v2 {arm|baseline|curve|report} ...")
          (System/exit 2)))))
