(ns doom.run
  "Trial runner, baselines, ablations, latency breakdown and async smoke for
  the Doom demo.

  Run from the demo directory (demos/doom):
    jolt -M:run trial --scenario basic --policy agent --seeds 1,2,3,4,5
    jolt -M:run all --seeds 1,2,3,4,5 --out results/trials.jsonl
    jolt -M:run latency --scenario defend_the_center --frame-skips 2,4,8
    jolt -M:run async-smoke --scenario basic --steps 80
  Requires DOOM_PYTHON (or demos/doom/.venv) with vizdoom installed."
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [doom.actions :as actions]
            [doom.agent :as agent]
            [doom.baselines :as baselines]
            [doom.classify :as classify]
            [doom.env :as denv]
            [doom.scenarios :as scenarios]
            [doom.shared-util :refer [action-counts-update threshold-hit?
                                      parse-args quantile-arr action-for-turn]]
            [holon.agent.env :as env]
            [holon.agent.goals :as goals]
            [holon.agent.loop :as loop]
            [holon.agent.policy :as policy]
            [holon.agent.q :as q]
            [holon.agent.value :as value]))

(set! *unchecked-math* true)

(defn- mean [xs]
  (when (seq xs) (/ (reduce + 0.0 (map double xs)) (double (count xs)))))

(defn- stddev [xs]
  (when (seq xs)
    (let [m (mean xs)]
      (Math/sqrt (/ (reduce + 0.0 (map #(let [d (- (double %) m)] (* d d)) xs))
                    (double (count xs)))))))

(defn- first-reach-frames
  "Per seed, cumulative frames (steps * frame-skip) through the end of the
  first episode whose reward meets the scenario threshold; nil if none."
  [episodes frame-skip]
  (let [by-seed (group-by :seed episodes)]
    (into {}
          (for [[seed es] by-seed]
            [seed
             (loop [xs (sort-by :episode es) cum 0]
               (if-let [e (first xs)]
                 (let [cum' (+ (long cum) (long (:steps e 0)))]
                   (if (:reached? e)
                     (* cum' (long frame-skip))
                     (recur (rest xs) cum')))
                 nil))]))))

;; --- agent trials -------------------------------------------------------------------------

(declare summarize-episodes)

(defn reset-agent-episode
  "Reset an agent for a fresh episode without a terminal env step (the
  adapter's step-cap path). Clears eligibility traces as well so stale
  pre-reset credit cannot update weights in the new episode."
  [agent env]
  (let [obs (env/reset-env env)
        agent' (-> agent
                   (assoc :obs obs
                          :values (merge (:values agent) (:need-values obs {}))
                          :feedback 0.0
                          :last-reward 0.0
                          :last-outcome-goals {}
                          :episode-reward 0.0)
                   (update :policy policy/clear-traces)
                   (update :critic value/clear-traces))]
    (if (:q-actor agent')
      (update agent' :q-actor q/clear-traces)
      agent')))

(defn- drives-for [agent obs]
  (let [needs (:needs agent)]
    (if (seq needs)
      (goals/drives needs (merge (:values agent) (:need-values obs {})))
      {})))

(defn run-agent
  "Run agent episodes for one scenario/seed. Options: :episodes :max-steps
  :attention? :tm? :credit :critic :teacher? :modulators :seed :trace-every
  :trace-atom :advantage-baseline (R1/R3) :advantage-scale (R3)
  :reward-centering (R2)."
  [scenario {:keys [seed episodes max-steps attention? tm? credit critic teacher? modulators
                    advantage-baseline advantage-scale reward-centering
                    extra-fn extra-width tm-size
                    trace-every trace-atom telemetry-fn]
             :or {seed 1 episodes 1 max-steps 200 attention? true tm? true}}]
  (let [config (assoc scenario :seed seed :teacher? (boolean teacher?))
        scenario (cond-> scenario
                   credit (update :credit merge credit))
        fs (long (or (:frame-skip scenario) 4))
        env (denv/sidecar-env config)
        {:keys [agent groups space tm-state]} (agent/make-agent
                                               env scenario
                                               {:seed seed
                                                :attention? attention?
                                                :tm? tm?
                                                :modulators modulators
                                                :critic critic
                                                :advantage-baseline advantage-baseline
                                                :advantage-scale advantage-scale
                                                :reward-centering reward-centering
                                                :extra-fn extra-fn
                                                :extra-width (long (or extra-width 0))
                                                :tm-size tm-size})]
    (try
      (loop [agent agent
             ep 0
             step-in-ep 0
             ep-reward 0.0
             ep-actions {}
             ep-drives []
             ep-focus []
             ep-done? false
             episodes-out []
             total 0]
        (let [max-steps (long max-steps)
              episodes (long episodes)]
          (if (or (>= ep episodes) (>= total 200000))
            {:episodes episodes-out
             :summary (summarize-episodes scenario :agent seed episodes-out)}
            (let [obs (:obs agent)
                  drives (drives-for agent obs)
                  step-t0 (when telemetry-fn (System/nanoTime))
                  [agent' info] (loop/step! agent false)
                  step-ms (when telemetry-fn
                            (/ (double (- (System/nanoTime) (long step-t0))) 1.0e6))
                  shaped (double (:env-reward info 0.0))
                  reward (double (or (get-in info [:env-info :raw-reward]) shaped))
                  composed (double (:reward info 0.0))
                  actions (:actions info)
                  step-in-ep' (inc step-in-ep)
                  ep-reward' (+ ep-reward reward)
                  ep-actions' (action-counts-update ep-actions actions)
                  ep-drives' (conj ep-drives (reduce + 0.0 (vals drives)))
                  ep-focus' (conj ep-focus (vec (:focus info)))
                  done? (boolean (:done? info))
                  episode-end? (or done? (>= step-in-ep' max-steps))
                  line (when (and trace-atom (pos? (or trace-every 0))
                                   (zero? (mod step-in-ep' (long trace-every))))
                         {:scenario (:id scenario) :policy :agent :seed seed
                          :config-hash (:config-hash scenario)
                          :episode ep :decision step-in-ep'
                          :actions (vec actions)
                          :probs (mapv (fn [p] (mapv #(/ (Math/round (* 1000.0 (double %))) 1000.0) p))
                                       (:probs info))
                          :items (vec (keys (:items obs)))
                          :selected (if (:attention agent')
                                      (vec (agent/present-focus (:attention agent')
                                                                (:items obs {}) drives))
                                      (vec (keys (:items obs))))
                          :item-saliences (into {} (for [[k it] (:items obs)]
                                                     [(name k) (/ (Math/round (* 1000.0 (double (:salience it 0.0)))) 1000.0)]))
                          :reward reward :shaped-reward shaped :composed-reward composed
                          :episode-reward ep-reward'
                          :drives (into {} (map (fn [[k v]] [(name k) v]) drives))
                          :phase (name (or (get-in agent' [:obs :phase]) :unknown))
                          :focus (vec (:focus info))
                          :tau (:tau info) :eta (:eta info)})
                  _ (when line (swap! trace-atom conj line))
                  _ (when telemetry-fn
                      (telemetry-fn {:event :step
                                     :episode ep :step step-in-ep'
                                     :agent agent' :space space :tm-state tm-state
                                     :info info :obs obs
                                     :elapsed-ms step-ms
                                     :scenario scenario :seed seed}))]
              (if episode-end?
                (let [rec {:scenario (:id scenario) :policy :agent :seed seed
                           :config-hash (:config-hash scenario)
                           :episode ep :reward ep-reward' :steps step-in-ep'
                           :frames (* step-in-ep' fs)
                           :done? done? :reached? (threshold-hit? scenario ep-reward')
                           :action-counts ep-actions
                           :mean-drive (mean ep-drives')
                           :min-drive (when (seq ep-drives') (reduce min ep-drives'))
                           :focus-count (count (distinct (mapcat identity ep-focus')))
                           :attention? attention?
                           :feature-width (+ (:n space) (long (or extra-width 0)))
                           :base-feature-width (:n space)
                           :where-width (long (or extra-width 0))}
                      _ (when telemetry-fn
                          (telemetry-fn {:event :episode-end
                                         :row rec :episode ep :total total
                                         :agent agent' :space space
                                         :tm-state tm-state
                                         :scenario scenario :seed seed}))
                      episodes-out (conj episodes-out rec)]
                  (if (>= (inc ep) episodes)
                    {:episodes episodes-out
                     :summary (summarize-episodes scenario :agent seed episodes-out)}
                    (let [agent'' (if done?
                                    agent'
                                    (reset-agent-episode agent' env))]
                      (recur agent'' (inc ep) 0 0.0 {} [] [] false
                             episodes-out (inc total)))))
                (recur agent' ep step-in-ep' ep-reward' ep-actions' ep-drives'
                       ep-focus' done? episodes-out (inc total)))))))
      (finally (denv/close-env! env)))))

;; --- baseline trials ----------------------------------------------------------------------

(defn run-baseline
  "Run random/scripted/linear-q baseline episodes for one scenario/seed."
  [scenario policy {:keys [seed episodes max-steps]
                    :or {seed 1 episodes 1 max-steps 200}}]
  (let [config (assoc scenario :seed seed)
        fs (long (or (:frame-skip scenario) 4))
        env (denv/sidecar-env config)
        groups (actions/make-groups (:action-groups scenario))
        space (agent/make-space)
        random-fn (when (= policy :random)
                    (baselines/random-policy groups (+ 1000 seed)))
        scripted-fn (when (= policy :scripted)
                      (baselines/scripted-policy scenario groups))
        lq0 (when (= policy :linear-q)
              (baselines/make-linear-q groups space (:n space)
                                       (merge {:eta 0.05 :lambda 0.8 :gamma 0.95
                                               :epsilon 0.1 :epsilon-min 0.02
                                               :epsilon-decay 0.9995}
                                              (:baseline scenario))))
        obs0 (env/reset-env env)]
    (try
      (loop [lq lq0 ep 0 step-in-ep 0 ep-reward 0.0 ep-actions {}
             episodes-out [] total 0 obs obs0]
        (let [max-steps (long max-steps)
              episodes (long episodes)]
          (if (or (>= ep episodes) (>= total 200000))
            {:episodes episodes-out
             :summary (summarize-episodes scenario policy seed episodes-out)}
            (let [phi (when lq (baselines/feature-vector-for lq obs))
                  [lq-act action] (cond
                                    random-fn [nil (random-fn obs)]
                                    scripted-fn [nil (scripted-fn obs)]
                                    lq (baselines/linear-q-act lq phi)
                                    :else [nil []])
                  res (env/step-env env action)
                  next-obs (:observation res)
                  shaped (double (:reward res 0.0))
                  reward (double (get-in res [:info :raw-reward] shaped))
                  done? (boolean (:done? res))
                  lq' (if lq-act
                        (let [nphi (if done? (long-array 0)
                                       (baselines/feature-vector-for lq-act next-obs))]
                          (baselines/linear-q-update lq-act phi action shaped nphi done?))
                        nil)
                  step-in-ep' (inc step-in-ep)
                  ep-reward' (+ ep-reward reward)
                  ep-actions' (action-counts-update ep-actions action)
                  episode-end? (or done? (>= step-in-ep' max-steps))]
              (if episode-end?
                (let [rec {:scenario (:id scenario) :policy policy :seed seed
                           :config-hash (:config-hash scenario)
                           :episode ep :reward ep-reward' :steps step-in-ep'
                           :frames (* step-in-ep' fs)
                           :done? done? :reached? (threshold-hit? scenario ep-reward')
                           :action-counts ep-actions
                           :feature-width (:n space)}
                      episodes-out (conj episodes-out rec)]
                  (if (>= (inc ep) episodes)
                    {:episodes episodes-out
                     :summary (summarize-episodes scenario policy seed episodes-out)}
                    (let [obs' (env/reset-env env)
                          lq'' (when lq' (baselines/linear-q-reset-traces! lq'))]
                      (recur lq'' (inc ep) 0 0.0 {} episodes-out (inc total) obs'))))
                (recur lq' ep step-in-ep' ep-reward' ep-actions'
                       episodes-out (inc total) next-obs))))))
      (finally (denv/close-env! env)))))

(defn summarize-episodes [scenario policy seed episodes]
  (let [rewards (map :reward episodes)
        steps (map :steps episodes)
        reached (filter :reached? episodes)
        fs (long (or (:frame-skip scenario) 4))]
    {:scenario (:id scenario) :policy policy :seed seed
     :config-hash (:config-hash scenario)
     :episodes (count episodes)
     :mean-reward (mean rewards)
     :sd-reward (stddev rewards)
     :mean-steps (mean steps)
     :mean-frames (mean (map #(* (long (:steps % 0)) fs) episodes))
     :reached (count reached)
     :threshold (:threshold scenario)
     :first-reach-frames (first-reach-frames episodes fs)
     :action-totals (reduce (fn [acc e]
                              (reduce (fn [a [[i act] n]]
                                        (update a (str i ":" act)
                                                (fnil + 0) (long n)))
                                      acc (:action-counts e)))
                            {} episodes)
     :feature-width (some :feature-width episodes)}))

;; --- latency and async smoke --------------------------------------------------------------

(defn- arr-stats [^doubles values]
  (let [n (alength values)
        sorted (java.util.Arrays/copyOf values n)
        _ (java.util.Arrays/sort sorted)
        total (loop [i 0 s 0.0] (if (< i n) (recur (inc i) (+ s (aget values i))) s))]
    {:n n
     :mean (/ total (double (max 1 n)))
     :median (quantile-arr sorted 0.5)
     :p95 (quantile-arr sorted 0.95)
     :p99 (quantile-arr sorted 0.99)
     :max (if (pos? n) (aget sorted (dec n)) 0.0)}))

(defn measure-latency
  "Measure end-to-end agent decision latency and the sidecar/classify/
  action-encode/agent-compute breakdown for one scenario and frame-skip.
  Optional :agent-opts are merged into agent/make-agent options."
  [scenario {:keys [steps seed frame-skip agent-opts]
             :or {steps 400 seed 1}}]
  (let [steps (long steps)
        scenario (cond-> scenario frame-skip (assoc :frame-skip (long frame-skip)))
        fs (long (or (:frame-skip scenario) 4))
        config (assoc scenario :seed seed)
        base (denv/sidecar-env config)
        metrics (atom {:env-ns 0 :reset-ns 0 :reset-count 0})
        wrapped (reify env/Env
                  (reset-env [_]
                    (let [t0 (System/nanoTime)
                          r (env/reset-env base)]
                      (swap! metrics update :reset-ns + (- (System/nanoTime) t0))
                      (swap! metrics update :reset-count inc)
                      r))
                  (step-env [_ a]
                    (let [t0 (System/nanoTime)
                          r (env/step-env base a)]
                      (swap! metrics update :env-ns + (- (System/nanoTime) t0))
                      r)))
        {:keys [agent space]} (agent/make-agent wrapped config
                                                 (merge {:seed seed} agent-opts))
        total-v (atom [])
        env-v (atom [])
        reset-v (atom [])]
    (try
      (let [agent (loop [agent agent i 0]
                    (if (< i 8)
                      (recur (first (loop/step! agent false)) (inc i))
                      agent))]
        (loop [agent agent i 0]
          (when (< i steps)
            (let [before (+ (long (:env-ns @metrics)) (long (:reset-ns @metrics)))
                  rc0 (long (:reset-count @metrics))
                  t0 (System/nanoTime)
                  [agent' _] (loop/step! agent false)
                  t1 (System/nanoTime)
                  after (+ (long (:env-ns @metrics)) (long (:reset-ns @metrics)))
                  rc1 (long (:reset-count @metrics))
                  ms (/ (double (- t1 t0)) 1e6)
                  ems (/ (double (- after before)) 1e6)]
              (if (> rc1 rc0)
                ;; Episode reset steps are reported separately; the per-decision
                ;; budget is for steady-state decisions.
                (swap! reset-v conj ms)
                (do (swap! total-v conj ms)
                    (swap! env-v conj ems)))
              (recur agent' (inc i))))))
      (let [total-ms (double-array @total-v)
            env-ms (double-array @env-v)
            n-dec (alength total-ms)
            agent-ms (double-array n-dec)
            _ (dotimes [i n-dec]
                (aset agent-ms i (max 0.0 (- (aget total-ms i) (aget env-ms i)))))
            e2e (arr-stats total-ms)
            env-s (arr-stats env-ms)
            agent-s (arr-stats agent-ms)
            reset-ms (when (seq @reset-v)
                       (arr-stats (double-array @reset-v)))
              ;; Sidecar-only / classify / action-encode microbenchmarks.
              env2 (denv/sidecar-env config)
              _ (env/reset-env env2)
              groups (actions/make-groups (:action-groups scenario))
              still (action-for-turn groups :still)
              jactions (into {} (for [[g v] (actions/actions-map groups still)]
                                  [(name g) (if (keyword? v) (name v) v)]))
              n2 (min 120 steps)
              side-ms (double-array n2)
              class-ms (double-array n2)
              enc-ms (double-array n2)
              prev (atom nil)
              actual (loop [k 0 tries 0]
                       (if (or (>= k n2) (>= tries (* 20 n2)))
                         k
                         (let [t0 (System/nanoTime)
                               raw (denv/raw-step! env2 jactions)
                               t1 (System/nanoTime)
                               obs (classify/observe raw config @prev)
                               t2 (System/nanoTime)
                               _ (reset! prev (classify/record-observation obs))
                               _ (actions/actions-map groups still)
                               t3 (System/nanoTime)]
                           (aset side-ms k (/ (double (- t1 t0)) 1e6))
                           (aset class-ms k (/ (double (- t2 t1)) 1e6))
                           (aset enc-ms k (/ (double (- t3 t2)) 1e6))
                           (if (:done raw)
                             (do (env/reset-env env2)
                                 (reset! prev nil)
                                 (recur (inc k) (inc tries)))
                             (recur (inc k) (inc tries))))))
              _ (denv/close-env! env2)
              side-s (arr-stats (java.util.Arrays/copyOf side-ms actual))
              class-s (arr-stats (java.util.Arrays/copyOf class-ms actual))
              enc-s (arr-stats (java.util.Arrays/copyOf enc-ms actual))
              decisions-per-sec (/ 1000.0 (double (:mean e2e)))]
          {:scenario (:id scenario)
           :frame-skip fs
           :feature-width (+ (:n space) (long (or (:extra-width agent-opts) 0)))
           :base-feature-width (:n space)
           :steps steps
           :decisions n-dec
           :resets (count @reset-v)
           :reset-ms reset-ms
           :e2e e2e
           :env env-s
           :agent agent-s
           :sidecar side-s
           :classify class-s
           :action-encode enc-s
           :decisions-per-sec decisions-per-sec})
      (finally (denv/close-env! base)))))

(defn- latency-section [res]
  (let [e2e (:e2e res)
        env-s (:env res)
        agent-s (:agent res)
        side (:sidecar res)
        cls (:classify res)
        enc (:action-encode res)]
    (str "scenario " (name (:scenario res))
         " frame-skip " (:frame-skip res)
         " feature-width " (:feature-width res)
         " decisions " (:decisions res)
         " (episode resets reported separately: " (:resets res) ")\n"
         (format "end-to-end median %.3f ms, p95 %.3f ms, p99 %.3f ms, mean %.3f ms, max %.3f ms, %.1f decisions/s\n"
                 (double (:median e2e)) (double (:p95 e2e)) (double (:p99 e2e))
                 (double (:mean e2e)) (double (:max e2e))
                 (double (:decisions-per-sec res)))
         (format "budget median <= 2.000 ms %s, p99 <= 5.000 ms %s\n"
                 (if (<= (double (:median e2e)) 2.0) "PASS" "FAIL")
                 (if (<= (double (:p99 e2e)) 5.0) "PASS" "FAIL"))
         (format "breakdown (median / p99 ms):\n  sidecar round-trip + JSON decode %.3f / %.3f\n  classify + events %.3f / %.3f\n  action encode %.3f / %.3f\n  env-side total (sidecar + classify + encode) %.3f / %.3f\n  agent compute (features + attention + act + credit + critic + update) %.3f / %.3f\n"
                 (double (:median side)) (double (:p99 side))
                 (double (:median cls)) (double (:p99 cls))
                 (double (:median enc)) (double (:p99 enc))
                 (double (:median env-s)) (double (:p99 env-s))
                 (double (:median agent-s)) (double (:p99 agent-s)))
         (when-let [rs (:reset-ms res)]
           (format "  episode reset (new_episode, excluded from decision percentiles): median %.3f / p99 %.3f ms\n"
                   (double (:median rs)) (double (:p99 rs)))))))

;; --- CLI -----------------------------------------------------------------------------------

(defn- parse-seeds [s]
  (if s (mapv parse-long (str/split (str s) #","))
      nil))

(defn- parse-longs [s]
  (if s (mapv parse-long (str/split (str s) #","))
      nil))

(def ^:private ablation-configs
  {"default" {}
   "attention-off" {:attention? false}
   "tm-off" {:tm? false}
   "needs-only" {:credit {:w-drive 1.0 :w-env 0.0 :w-feedback 0.0}}
   "env-only" {:credit {:w-drive 0.0 :w-env 1.0 :w-feedback 0.0}}
   "teacher-only" {:credit {:w-drive 0.0 :w-env 0.0 :w-feedback 1.0}
                   :teacher? true}})

(defn- agent-run-opts [opts]
  (let [ab (get ablation-configs (or (:ablation opts) "default") {})
        attention? (and (not= "off" (:attention opts))
                        (not= false (:attention? ab)))
        tm? (and (not= "off" (:tm opts))
                 (not= false (:tm? ab)))
        ab (cond-> (merge ab {:attention? attention? :tm? tm?})
             (:advantage-baseline opts)
             (assoc :advantage-baseline
                    {:window (parse-long (str (:advantage-baseline opts)))})
             (:reward-centering opts)
             (assoc :reward-centering
                    {:clip (parse-double (str (:reward-centering opts)))}))]
    ab))

(defn- write-jsonl! [path rows]
  (when path
    (io/make-parents path)
    (spit path (str (str/join "\n" (map json/write-str rows)) "\n")))
  nil)

(defn- run-trial-command [opts]
  (let [scenario-id (keyword (or (:scenario opts) "basic"))
        scenario (merge (scenarios/load-scenario scenario-id)
                        (when (:max-steps opts) {:max-steps (parse-long (:max-steps opts))})
                        (when (:episodes opts) {:episodes (parse-long (:episodes opts))}))
        policy (keyword (or (:policy opts) "agent"))
        seeds (or (parse-seeds (:seeds opts)) (:seeds scenario))
        episodes (long (or (when (:episodes opts) (parse-long (:episodes opts)))
                           (:episodes scenario) 1))
        max-steps (long (or (when (:max-steps opts) (parse-long (:max-steps opts)))
                            (:max-steps scenario) 200))
        agent-opts (agent-run-opts opts)
        trace-atom (when (:trace opts) (atom []))
        results (vec
                 (for [seed seeds]
                   (if (= policy :agent)
                     (run-agent scenario (merge agent-opts
                                                {:seed seed :episodes episodes
                                                 :max-steps max-steps
                                                 :trace-every (some-> (:trace-every opts) parse-long)
                                                 :trace-atom trace-atom}))
                     (run-baseline scenario policy {:seed seed :episodes episodes
                                                    :max-steps max-steps}))))
        all-episodes (vec (mapcat :episodes results))]
    (write-jsonl! (:out opts) all-episodes)
    (when (and (:trace opts) trace-atom)
      (write-jsonl! (:trace opts) @trace-atom))
    (println "policy" policy "scenario" (:id scenario)
             "config-hash" (:config-hash scenario))
    (doseq [r results
            :let [s (:summary r)]]
      (println (format "seed %d mean-reward %.3f sd %.3f mean-steps %.1f reached %d/%d"
                       (long (:seed s)) (double (or (:mean-reward s) 0.0))
                       (double (or (:sd-reward s) 0.0))
                       (double (or (:mean-steps s) 0.0))
                       (long (:reached s 0)) (long (:episodes s 0)))))
    {:scenario (:id scenario) :policy policy
     :seeds seeds :episodes all-episodes
     :summary (summarize-episodes scenario policy :pooled all-episodes)}))

(defn -main [& args]
  (let [cmd (first args)
        opts (parse-args (rest args))]
    (case cmd
      "trial"
      (let [res (run-trial-command opts)]
        (println "pooled" (pr-str (:summary res)))
        (when (:summary-out opts)
          (io/make-parents (:summary-out opts))
          (spit (:summary-out opts) (pr-str (:summary res)))))

      "trace"
      (let [seeds (or (parse-seeds (:seeds opts)) [1 2 3 4 5])
            scenarios (if (:scenario opts)
                        [(scenarios/load-scenario (keyword (:scenario opts)))]
                        (scenarios/all-scenarios))
            trace-every (long (or (some-> (:trace-every opts) parse-long) 5))
            trace-atom (atom [])]
        (doseq [scenario scenarios
                seed seeds]
          (let [r (run-agent scenario {:seed seed
                                       :episodes (long (or (:episodes scenario) 12))
                                       :max-steps (long (or (:max-steps scenario) 200))
                                       :trace-every trace-every
                                       :trace-atom trace-atom})]
            (doseq [e (:episodes r)]
              (println (format "%-18s seed %d ep %d reward %.3f steps %d"
                               (name (:id scenario)) (long seed)
                               (long (:episode e)) (double (:reward e))
                               (long (:steps e)))))))
        (write-jsonl! (:out opts) @trace-atom)
        (println "wrote" (count @trace-atom) "trace rows"))

      "latency"
      (let [scenario (scenarios/load-scenario (keyword (or (:scenario opts) "defend_the_center")))
            steps (long (or (some-> (:steps opts) parse-long) 400))
            fss (or (parse-longs (:frame-skips opts)) [4])
            results (mapv #(measure-latency scenario {:steps steps :seed 1 :frame-skip %}) fss)
            txt (str/join "\n" (map latency-section results))]
        (println txt)
        (when (:out opts)
          (io/make-parents (:out opts))
          (spit (:out opts) (str txt "\n"))))

      "async-smoke"
      (let [scenario (scenarios/load-scenario (keyword (or (:scenario opts) "basic")))
            res (denv/async-smoke! scenario {:steps (long (or (some-> (:steps opts) parse-long) 80))
                                            :seed 1})
            summary (dissoc res :play_log)
            txt (json/write-str summary)]
        (println txt)
        (when (:out opts)
          (io/make-parents (:out opts))
          (spit (:out opts) (str (json/write-str res) "\n"))))

      "ablate"
      (let [seeds (or (parse-seeds (:seeds opts)) [1 2 3 4 5])
            ablations (mapv str (str/split (or (:ablations opts) "default,attention-off,tm-off,needs-only,env-only,teacher-only") #","))
            scenarios (if (:scenario opts)
                        [(scenarios/load-scenario (keyword (:scenario opts)))]
                        (scenarios/all-scenarios))
            eps-override (some-> (:episodes opts) parse-long)
            steps-override (some-> (:max-steps opts) parse-long)
            rows (vec
                  (for [scenario scenarios
                        ab ablations
                        seed seeds]
                    (let [ab-opts (get ablation-configs ab {})
                          eps (long (or eps-override (:episodes scenario) 12))
                          steps (long (or steps-override (:max-steps scenario) 160))
                          r (run-agent scenario (merge ab-opts
                                                       {:seed seed :episodes eps
                                                        :max-steps steps}))]
                      (doseq [e (:episodes r)]
                        (println (format "%-18s %-14s seed %d ep %d reward %.3f steps %d"
                                         (name (:id scenario)) ab (long seed)
                                         (long (:episode e)) (double (:reward e))
                                         (long (:steps e))))
                        (flush))
                      (assoc r :ablation ab))))
            episodes (vec (for [r rows
                                :let [ab (:ablation r)]
                                e (:episodes r)]
                            (assoc e :ablation ab)))
            summaries (vec (for [r rows]
                             (assoc (:summary r) :ablation (:ablation r))))]
        (write-jsonl! (:out opts) episodes)
        (when (:summary-out opts)
          (io/make-parents (:summary-out opts))
          (spit (:summary-out opts) (pr-str summaries)))
        (println "wrote" (count episodes) "ablation episodes"))

      "all"
      (let [seeds (or (parse-seeds (:seeds opts)) [1 2 3 4 5])
            policies (map keyword (str/split (or (:policies opts) "random,scripted,linear-q,agent") #","))
            scenarios (if (:scenario opts)
                        [(scenarios/load-scenario (keyword (:scenario opts)))]
                        (scenarios/all-scenarios))
            eps-override (some-> (:episodes opts) parse-long)
            steps-override (some-> (:max-steps opts) parse-long)
            rows (vec
                  (for [scenario scenarios
                        policy policies
                        seed seeds]
                    (let [eps (long (or eps-override (:episodes scenario) 1))
                          steps (long (or steps-override (:max-steps scenario) 200))
                          r (if (= policy :agent)
                              (run-agent scenario (merge (agent-run-opts opts)
                                                         {:seed seed
                                                          :episodes eps
                                                          :max-steps steps}))
                              (run-baseline scenario policy
                                            {:seed seed
                                             :episodes eps
                                             :max-steps steps}))]
                      (doseq [e (:episodes r)]
                        (println (format "%-18s %-8s seed %d ep %d reward %.3f steps %d reached %s"
                                         (name (:id scenario)) (name policy)
                                         (long seed) (long (:episode e))
                                         (double (:reward e)) (long (:steps e))
                                         (str (:reached? e))))
                        (flush))
                      r)))
            episodes (vec (mapcat :episodes rows))
            summaries (vec (map :summary rows))]
        (write-jsonl! (:out opts) episodes)
        (when (:summary-out opts)
          (io/make-parents (:summary-out opts))
          (spit (:summary-out opts) (pr-str summaries)))
        (println "wrote" (count episodes) "episodes"))

      (do
        (println "usage: doom.run {trial|trace|latency|async-smoke|ablate|all} [--scenario id] [--policy name] [--seeds 1,2,...] [--out file]")
        (System/exit 2)))))
