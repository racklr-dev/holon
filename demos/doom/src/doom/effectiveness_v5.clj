(ns doom.effectiveness-v5
  "Doom effectiveness round v5: adapter-side Bayesian priority arbiter over
  modular needs/env Q modules, plus fixed additive-sum control. Pre-registered
  in demos/doom/PREREGISTRATION.md. Official scenarios and engine defaults
  unchanged."
  (:require [clojure.edn :as edn]
            [clojure.java.io :as io]
            [doom.effectiveness-v2 :as v2]
            [doom.effectiveness-v3 :as v3]
            [doom.env :as denv]
            [doom.modular :as mod]
            [doom.scenarios :as sc]
            [doom.shared-util :refer [quantile parse-args action-counts-update]]
            [doom.telemetry :as telemetry]
            [holon.agent.env :as env-api]
            [holon.telemetry]))

(def seeds [1 2 3 4 5])
(def scenarios [:basic :health_gathering :defend_the_center])
(def episodes 60)
(def block-size 12)
(def curve-episodes 200)
(def curve-block-size 20)
(def out-dir "results/effectiveness-v5")

(def candidate-arms
  ["arbiter-needs-env"
   "arbiter-needs-env-greedy"
   "arbiter-needs-env-explore"])
(def control-arm "modular-fixed")
(def arms ["arbiter-needs-env"
           "arbiter-needs-env-greedy"
           "arbiter-needs-env-explore"
           "modular-fixed"])

(def arm-specs
  {"arbiter-needs-env"
   {:arbiter? true :explore-mode :thompson :include-explore? false
    :candidate? true}
   "arbiter-needs-env-greedy"
   {:arbiter? true :explore-mode :greedy :include-explore? false
    :candidate? true}
   "arbiter-needs-env-explore"
   {:arbiter? true :explore-mode :thompson :include-explore? true
    :candidate? true}
   "modular-fixed"
   {:arbiter? false :explore-mode :thompson :include-explore? false
    :candidate? false}})

(defn arm-names [] (vec arms))

(defn module-ids-for-arm [scenario arm]
  (let [spec (or (get arm-specs arm)
                 (throw (ex-info "unknown v5 arm" {:arm arm})))]
    (mod/module-ids scenario (:include-explore? spec))))

(defn make-arm-learner [scenario arm seed]
  (let [spec (or (get arm-specs arm)
                 (throw (ex-info "unknown v5 arm" {:arm arm})))]
    (mod/make-learner scenario (module-ids-for-arm scenario arm)
                      {:arbiter? (:arbiter? spec)
                       :explore-mode (:explore-mode spec)
                       :seed seed})))

(defn- module-counts-init [spec module-ids]
  (when (:candidate? spec)
    (into {} (for [id module-ids] [id 0]))))

(defn- module-counts-update [counts chosen]
  (if (and counts chosen)
    (update counts chosen (fnil inc 0))
    counts))

(defn run-episodes
  "Run v5 arm episodes on an existing env instance. Returns {:episodes rows
  :learner final-learner :module-ids ids}. opts: :seed :episodes :max-steps
  :block-size :telemetry-fn."
  [scenario arm env {:keys [seed episodes max-steps block-size telemetry-fn]
                     :or {seed 1 episodes 60 block-size 12}}]
  (let [spec (or (get arm-specs arm)
                 (throw (ex-info "unknown v5 arm" {:arm arm})))
        max-steps (long (or max-steps (:max-steps scenario) 200))
        bs (long (or block-size 12))
        module-ids (module-ids-for-arm scenario arm)
        fs (long (or (:frame-skip scenario) 4))
        learner0 (make-arm-learner scenario arm seed)
        obs0 (env-api/reset-env env)
        learner0 (mod/reset-episode learner0 obs0)
        policy (if (:candidate? spec) :arbiter :modular)
        eps (long episodes)]
    (loop [learner learner0
           ep 0 step-in-ep 0 ep-reward 0.0 ep-actions {}
           ep-module-counts (module-counts-init spec module-ids)
           obs obs0 rows []]
      (if (>= ep eps)
        {:scenario (:id scenario) :arm arm :seed seed
         :module-ids module-ids :episodes rows :learner learner}
        (let [[learner1 info] (mod/prepare-step learner obs)
              actions (:actions info)
              chosen (:chosen-module info)
              res (env-api/step-env env actions)
              obs2 (:observation res)
              shaped (double (:reward res 0.0))
              recorded (double (or (get-in res [:info :raw-reward]) shaped))
              done? (boolean (:done? res))
              learner2 (mod/finish-step learner1 obs obs2 res actions info)
              step-in-ep' (inc step-in-ep)
              ep-reward' (+ ep-reward recorded)
              ep-actions' (action-counts-update ep-actions actions)
              ep-module-counts'
              (module-counts-update ep-module-counts chosen)
              episode-end? (or done? (>= step-in-ep' max-steps))]
          (if episode-end?
            (let [rec (cond-> {:scenario (:id scenario)
                               :arm arm
                               :policy policy
                               :modules module-ids
                               :seed seed
                               :episode ep
                               :config-hash (:config-hash scenario)
                               :reward ep-reward'
                               :steps step-in-ep'
                               :frames (* step-in-ep' fs)
                               :done? done?
                               :reached? (v2/threshold-hit? scenario ep-reward')
                               :block (* bs (quot ep bs))
                               :action-counts ep-actions'
                               :feature-width (:width learner2)}
                        (:candidate? spec)
                        (assoc :module-counts ep-module-counts'))
                  rows' (conj rows rec)
                  _ (when telemetry-fn
                      (telemetry-fn {:event :episode-end
                                     :row rec
                                     :episode ep
                                     :learner learner2
                                     :module-ids module-ids
                                     :scenario (:id scenario)
                                     :seed seed}))]
              (if (>= (inc ep) eps)
                {:scenario (:id scenario) :arm arm :seed seed
                 :module-ids module-ids :episodes rows' :learner learner2}
                (let [reset-obs (env-api/reset-env env)
                      learner3 (mod/reset-episode learner2 reset-obs)]
                  (recur learner3 (inc ep) 0 0.0 {}
                         (module-counts-init spec module-ids)
                         reset-obs rows'))))
            (recur learner2 ep step-in-ep' ep-reward' ep-actions'
                   ep-module-counts' obs2 rows)))))))

(defn- close-sidecar [env]
  (denv/close-env! env))

(defn run-v5-arm-seed
  "Run one v5 arm/scenario/seed on the sidecar; returns shard map. Optional
  opts map accepts :telemetry-fn (default nil: identical frozen behavior)."
  ([scenario-id arm seed episodes-n block-size-n]
   (run-v5-arm-seed scenario-id arm seed episodes-n block-size-n {}))
  ([scenario-id arm seed episodes-n block-size-n opts]
  (let [scenario (sc/load-scenario scenario-id)
        config (assoc scenario :seed seed :teacher? false)
        env (denv/sidecar-env config)]
    (try
      (let [res (run-episodes scenario arm env
                               {:seed seed :episodes episodes-n
                                :max-steps (:max-steps scenario)
                                :block-size block-size-n
                                :telemetry-fn (:telemetry-fn opts)})]
        {:scenario scenario-id
         :arm arm
         :seed seed
         :policy (if (:candidate? (get arm-specs arm)) :arbiter :modular)
         :module-ids (:module-ids res)
         :episodes (:episodes res)
         :kind :v5-arm-shard})
      (finally (close-sidecar env))))))

(defn run-v5-curve-seed
  ([scenario-id arm seed episodes-n block-size-n]
   (run-v5-curve-seed scenario-id arm seed episodes-n block-size-n {}))
  ([scenario-id arm seed episodes-n block-size-n opts]
   (let [res (run-v5-arm-seed scenario-id arm seed episodes-n block-size-n opts)]
     (assoc res :kind :curve-v5-shard))))

;; --- latency -----------------------------------------------------------------

(defn- latency-stats [times-ms]
  (let [xs (vec times-ms)]
    {:decisions (count xs)
     :mean-ms (if (seq xs) (/ (reduce + 0.0 xs) (double (count xs))) 0.0)
     :median-ms (quantile xs 0.5)
     :p99-ms (quantile xs 0.99)}))

(defn measure-v5-latency
  "Pre-registered latency probe: scenario seed frame-skip 4, 400 non-reset
  decisions across episodes; reports end-to-end, V5 agent-side compute, and
  env-step timings (mean/median/p99 ms)."
  [scenario-id arm seed {:keys [decisions]
                         :or {decisions 400}}]
  (let [scenario (sc/load-scenario scenario-id)
        config (assoc scenario :seed seed :teacher? false)
        env (denv/sidecar-env config)
        target (long decisions)
        max-steps (long (or (:max-steps scenario) 200))]
    (try
      (let [learner0 (make-arm-learner scenario arm seed)
            obs0 (env-api/reset-env env)
            learner0 (mod/reset-episode learner0 obs0)]
        (loop [learner learner0 obs obs0 step 0
               acc [] collected 0]
          (if (>= collected target)
            (let [nd (mapv :end acc)
                  na (mapv :agent acc)
                  ne (mapv :env acc)]
              {:scenario scenario-id :arm arm :seed seed
               :decisions collected
               :end-to-end (latency-stats nd)
               :agent-side (latency-stats na)
               :env-step (latency-stats ne)})
            (let [t0 (System/nanoTime)
                  [learner1 info] (mod/prepare-step learner obs)
                  t1 (System/nanoTime)
                  res (env-api/step-env env (:actions info))
                  t2 (System/nanoTime)
                  obs2 (:observation res)
                  learner2 (mod/finish-step learner1 obs obs2 res
                                           (:actions info) info)
                  t3 (System/nanoTime)
                  rec {:end (/ (double (- t3 t0)) 1.0e6)
                       :agent (/ (double (+ (- t1 t0) (- t3 t2))) 1.0e6)
                       :env (/ (double (- t2 t1)) 1.0e6)}
                  step' (inc step)
                  collected' (inc collected)
                  done? (boolean (:done? res))
                  ep-end? (or done? (>= step' max-steps))]
              (if (>= collected' target)
                (recur learner2 obs2 step' (conj acc rec) collected')
                (if ep-end?
                  (let [reset-obs (env-api/reset-env env)
                        lr (mod/reset-episode learner2 reset-obs)]
                    (recur lr reset-obs 0 (conj acc rec) collected'))
                  (recur learner2 obs2 step' (conj acc rec) collected')))))))
      (finally (close-sidecar env)))))

(defn measure-all-latency
  [{:keys [scenario seed decisions]
    :or {scenario :defend_the_center seed 1 decisions 400}}]
  (into {}
        (for [arm arms]
          [arm (measure-v5-latency scenario arm seed
                                   {:decisions decisions})])))

;; --- adoption / reporting ----------------------------------------------------

(defn v5-adoption
  "Evaluate exact v3/v4 adoption rule on candidate arms A-C; separately check
  control D and flag if control alone would pass while no candidate does."
  [arms-summary v2sum]
  (let [cand-summary (select-keys arms-summary candidate-arms)
        ctrl-summary (select-keys arms-summary [control-arm])
        cand-res (v3/v3-adoption cand-summary v2sum)
        ctrl-res (v3/v3-adoption ctrl-summary v2sum)
        adopted-arm (:adopted-arm cand-res)
        control-alone? (and (nil? adopted-arm)
                            (boolean (:adopted? ctrl-res)))]
    (assoc cand-res
           :candidate-arms (vec candidate-arms)
           :control-arm control-arm
           :control-eval ctrl-res
           :control-alone-would-pass? (boolean control-alone?))))

(defn module-diagnostics [rows]
  (into {}
        (for [arm candidate-arms]
          [arm
           (into {}
                 (for [s scenarios
                       :let [rs (filterv #(and (= arm (:arm %))
                                              (= s (:scenario %)))
                                         rows)
                             totals (reduce (fn [m r]
                                              (reduce (fn [m2 [mid n]]
                                                        (update m2 mid (fnil + 0)
                                                                (long n)))
                                                      m (:module-counts r)))
                                            {} rs)
                             total (reduce + 0 (vals totals))]
                       :when (seq rs)]
                   [s {:counts totals
                       :fractions (into {}
                                        (for [[mid n] totals]
                                          [mid (if (pos? (long total))
                                                 (/ (double n) (double total))
                                                 0.0)]))
                       :total-decisions total}]))])))

(defn build-report
  [shard-dir v2sum-path v3sum-path v4sum-path latency-path]
  (let [shards (v2/collect-shards shard-dir)
        v2sum (edn/read-string (slurp v2sum-path))
        v3sum (when (and v3sum-path (.exists (io/file v3sum-path)))
                (edn/read-string (slurp v3sum-path)))
        v4sum (when (and v4sum-path (.exists (io/file v4sum-path)))
                (edn/read-string (slurp v4sum-path)))
        latency (when (and latency-path (.exists (io/file latency-path)))
                  (edn/read-string (slurp latency-path)))
        arm-rows (vec (mapcat :episodes
                              (filter #(= :v5-arm-shard (:kind %)) shards)))
        curve-rows (vec (mapcat :episodes
                                (filter #(= :curve-v5-shard (:kind %)) shards)))
        arm-summary
        (into {}
              (for [arm arms]
                [arm (into {}
                           (for [s scenarios
                                 :let [rs (filter #(and (= arm (:arm %))
                                                        (= s (:scenario %)))
                                                  arm-rows)]]
                             [s (v2/summarize-policy rs)]))]))
        arm-blocks
        (into {}
              (for [arm arms]
                [arm (into {}
                           (for [s scenarios
                                 :let [rs (filter #(and (= arm (:arm %))
                                                        (= s (:scenario %)))
                                                  arm-rows)]]
                             [s (v2/block-means rs :episode block-size episodes)]))]))
        adoption (v5-adoption arm-summary v2sum)
        curves
        (into {}
              (for [arm (sort (distinct (map :arm curve-rows)))]
                [arm
                 {:summary (v2/summarize-policy
                            (filter #(= arm (:arm %)) curve-rows))
                  :block-means (v2/block-means
                                (filter #(= arm (:arm %)) curve-rows)
                                :episode curve-block-size curve-episodes)}]))]
    {:arms {:summary arm-summary :block-means arm-blocks}
     :module-choice (module-diagnostics arm-rows)
     :controls {:default (get-in v2sum [:long :summary])
                :baselines (into {}
                                 (for [s scenarios]
                                   [s (into {}
                                            (for [p [:linear-q :scripted :random]]
                                              [p (get-in v2sum [:long :summary s p])]))]))}
     :reference-v4 (when v4sum {:arms (get-in v4sum [:arms :summary])
                                :curves (get v4sum :curves)})
     :reference-curves (get v3sum :curves)
     :curves curves
     :latency latency
     :adoption adoption
     :rows {:arms (count arm-rows)
            :curves (count curve-rows)
            :shards (count shards)}}))

(defn- write-edn! [path v]
  (io/make-parents path)
  (spit path (str (pr-str v) "\n")))

(defn -main [& args]
  (let [cmd (first args)
        opts (parse-args (rest args))]
    (case cmd
      "arm"
      (let [sid (keyword (:scenario opts))
            arm (:arm opts)
            seed (parse-long (str (:seed opts)))
            eps (parse-long (str (:episodes opts)))
            tlog (atom [])
            telemetry? (boolean (:telemetry-out opts))
            res (run-v5-arm-seed sid arm seed eps block-size
                                 (when telemetry?
                                   {:telemetry-fn
                                    (fn [ev]
                                      (when (= :episode-end (:event ev))
                                        (let [row (:row ev)
                                              learner (:learner ev)]
                                          (swap! tlog conj
                                                 (telemetry/v5-telemetry-record
                                                  learner row
                                                  (:action-counts row)
                                                  (:module-ids ev))))))}))]
        (write-edn! (:out opts) res)
        (when telemetry?
          (let [tout (:telemetry-out opts)
                f (io/file tout)]
            (when-let [p (.getParentFile f)] (.mkdirs p))
            (spit f (str (pr-str @tlog) "\n"))
            (when-let [jout (:telemetry-jsonl opts)]
              (holon.telemetry/write-jsonl! jout @tlog))))
        (println "v5 arm" arm sid seed "episodes" (count (:episodes res))))
      "curve-arm"
      (let [sid (keyword (:scenario opts))
            arm (:arm opts)
            seed (parse-long (str (:seed opts)))
            eps (parse-long (str (:episodes opts)))
            tlog (atom [])
            telemetry? (boolean (:telemetry-out opts))
            res (run-v5-curve-seed sid arm seed eps curve-block-size
                                   (when telemetry?
                                     {:telemetry-fn
                                      (fn [ev]
                                        (when (= :episode-end (:event ev))
                                          (let [row (:row ev)
                                                learner (:learner ev)]
                                            (swap! tlog conj
                                                   (telemetry/v5-telemetry-record
                                                    learner row
                                                    (:action-counts row)
                                                    (:module-ids ev))))))}))]
        (write-edn! (:out opts) res)
        (when telemetry?
          (let [tout (:telemetry-out opts)
                f (io/file tout)]
            (when-let [p (.getParentFile f)] (.mkdirs p))
            (spit f (str (pr-str @tlog) "\n"))))
        (println "v5 curve" arm sid seed "episodes" (count (:episodes res))))
      "latency"
      (let [res (measure-all-latency
                 {:scenario (keyword (or (:scenario opts) "defend_the_center"))
                  :seed (parse-long (str (or (:seed opts) "1")))
                  :decisions (parse-long (str (or (:decisions opts) "400")))})]
        (write-edn! (or (:out opts) (str out-dir "/latency.edn")) res)
        (println "v5 latency" (pr-str (into {} (for [[a r] res]
                                                  [a (select-keys r [:decisions :end-to-end :agent-side])])))))
      "report"
      (let [rep (build-report
                 (or (:shards opts) (str out-dir "/shards"))
                 (or (:v2-summary opts) "results/effectiveness-v2/summary.edn")
                 (or (:v3-summary opts) "results/effectiveness-v3/summary.edn")
                 (or (:v4-summary opts) "results/effectiveness-v4/summary.edn")
                 (or (:latency opts) (str out-dir "/latency.edn")))]
        (write-edn! (or (:out opts) (str out-dir "/summary.edn")) rep)
        (println "v5 report rows" (:rows rep) "adopted"
                 (get-in rep [:adoption :adopted-arm])
                 "control-alone" (get-in rep [:adoption :control-alone-would-pass?]))
        (println "adoption" (pr-str (:adoption rep))))
      (do (println "usage: doom.effectiveness-v5 {arm|curve-arm|latency|report} ...")
          (System/exit 2)))))
