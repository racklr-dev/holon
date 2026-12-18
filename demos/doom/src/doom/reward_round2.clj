(ns doom.reward-round2
  "Bounded Round 2 diagnostic runner: combined critic (C1 TD(lambda), C2
  visit-scaled step) + R3 actor advantage scale/clip, plus amendment arms
  A5 independent channel normalization, conditional A6, and D1 no-TM critic
  diagnostic. Runs Doom basic raw+shaping traces (seeds 1-5 x 12 episodes),
  health/defend policy gates with mechanisms on, latency measurements, and
  paired-seed bootstrap reporting. No official scenario files or engine
  defaults change."
  (:require [clojure.data.json :as json]
            [clojure.edn :as edn]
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
(def final-third-start 8)
(def gamma 0.95)
(def boot-reps 10000)
(def boot-seed 20261217)
(def default-out "results/diagnostic-reward-robustness/round2")

(def r3-opts
  {:advantage-baseline {:window 101}
   :advantage-scale {:rate 0.05 :inner-clip 3.0 :floor 1.0 :clip 5.0}})

(defn critic-opts-for [critic-arm]
  (case critic-arm
    :c1 {:critic {:lambda 0.8}}
    :c2 {:critic {:visit-kappa 50}}
    nil nil))

(defn arm-spec
  "Arm spec by name. A4/A6 need :c1 or :c2 (the selected best critic arm)."
  [arm-name critic-arm]
  (let [c-opts (critic-opts-for critic-arm)
        c-label (case critic-arm :c1 "C1" :c2 "C2" nil)
        base
        {"a0-control" {:name "a0-control" :label "A0 control raw+shaping"
                       :mode :raw :health-defend? true}
         "shaped-only" {:name "shaped-only" :label "shaped-only"
                        :mode :shaped :health-defend? false}
         "a1-r3" {:name "a1-r3" :label "A1 R3 (R1 baseline + R3 scale/clip)"
                  :mode :raw :agent-opts r3-opts :health-defend? true}
         "a2-c1" {:name "a2-c1" :label "A2 C1 critic TD(lambda)"
                  :mode :raw :agent-opts {:critic {:lambda 0.8}}
                  :health-defend? true}
         "a3-c2" {:name "a3-c2" :label "A3 C2 visit-scaled critic step"
                  :mode :raw :agent-opts {:critic {:visit-kappa 50}}
                  :health-defend? true}
         "a4-best-critic+r3" (when c-opts
                               {:name "a4-best-critic+r3"
                                :label (str "A4 " c-label " + R3")
                                :mode :raw
                                :agent-opts (merge r3-opts c-opts)
                                :health-defend? true})
         "a5-channel-norm" {:name "a5-channel-norm"
                            :label "A5 independent channel normalization"
                            :mode :raw :credit {:channel-normalize true}
                            :health-defend? true}
         "a6-a4+channel-norm" (when c-opts
                                {:name "a6-a4+channel-norm"
                                 :label (str "A6 A4(" c-label ") + channel norm")
                                 :mode :raw
                                 :agent-opts (merge r3-opts c-opts)
                                 :credit {:channel-normalize true}
                                 :health-defend? true})
         "d1-no-tm" {:name "d1-no-tm"
                     :label "D1 no-TM critic diagnostic (tm? false)"
                     :mode :raw :tm? false :health-defend? false}}]
    (or (get base arm-name)
        (throw (ex-info "unknown or unresolved Round 2 arm"
                        {:arm arm-name :critic-arm critic-arm})))))

(defn- raw-basic []
  (-> (sc/load-scenario :basic)
      (dissoc :reward-mode)
      (assoc :config-hash "fnv1a32-527f6b86")))

(defn- arm-scenario [arm]
  (cond-> (case (:mode arm)
            :raw (raw-basic)
            :shaped (sc/load-scenario :basic))
    (:credit arm) (update :credit merge (:credit arm))))

(defn- arm-agent-opts [arm seed]
  (merge {:seed seed :attention? true :tm? (if (contains? arm :tm?)
                                             (:tm? arm)
                                             true)}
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

(defn- tm-share [space phi]
  (let [{:keys [offset width]} (get-in space [:blocks :tm])
        off (long (or offset 0))
        wid (long (or width 0))
        active (alength ^longs phi)
        tm-active (if (pos? wid)
                    (count (filter (fn [f]
                                     (let [f (long f)]
                                       (and (>= f off) (< f (+ off wid)))))
                                   phi))
                    0)]
    {:active active :tm-active tm-active
     :tm-share (if (pos? active) (/ (double tm-active) (double active)) 0.0)}))

(defn- decision-record
  [arm scenario seed ep step obs-before info agent-before agent-after groups space]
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
        ab (:advantage-baseline (:policy agent-after))
        phi (:phi info)
        feat (tm-share space phi)
        cn (:channel-ema (:credit agent-after))
        as-state (:advantage-scale-state info)]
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
             :channel-ema (when cn
                            {:drive (double (:drive cn 0.0))
                             :env (double (:env cn 0.0))
                             :feedback (double (:feedback cn 0.0))})
             :v-s (double (or (:v-s info) 0.0))
             :v-s2 (double (or (:v-s2 info) 0.0))
             :delta (double (or (:delta info) 0.0))
             :baseline (when ab (double (:baseline ab)))
             :advantage (double (or (:advantage info) 0.0))
             :update-signal (double (or (:update-signal info) 0.0))
             :clipped-advantage (double (or (:update-signal info)
                                            (:advantage info 0.0)))
             :advantage-scale-state as-state
             :critic-trace-norm (double (or (:critic-trace-norm info) 0.0))
             :critic-alpha-stats (:critic-alpha-stats info)
             :active-features (long (:active feat))
             :tm-active (long (:tm-active feat))
             :tm-share (double (:tm-share feat))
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
                  agent-before agent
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
                                       obs-before info agent-before agent'
                                       groups space)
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

(defn- kill-drift [decs]
  (let [ks (filter :kill? decs)
        rows (vec
              (for [ep (sort checkpoints)
                    :let [rs (filter #(= (long ep) (long (:episode %))) ks)]]
                {:episode ep
                 :n (count rs)
                 :mean-scale (mean (map :scale rs))
                 :mean-scaled-reward (mean (map :scaled-reward rs))
                 :mean-env-raw (mean (map :env-raw rs))
                 :mean-composed-raw (mean (map :composed-raw rs))}))
        active (filter #(pos? (long (:n %))) rows)
        means (map :mean-scaled-reward active)
        rng (if (> (count means) 1)
              (- (apply max means) (apply min means))
              0.0)]
    {:checkpoints rows :scaled-kill-range rng}))

(defn- critic-trace-summary [decs]
  (let [tn (map :critic-trace-norm decs)
        nz (filter #(> (double %) 0.0) tn)
        alphas (keep :critic-alpha-stats decs)
        alpha-n (map #(long (:n %)) alphas)]
    {:mean-trace-norm (mean tn)
     :max-trace-norm (if (seq tn) (apply max (map double tn)) 0.0)
     :nonzero-trace-decisions (count nz)
     :mean-nonzero-trace-norm (mean nz)
     :mean-alpha-n (mean alpha-n)
     :mean-alpha-mean (mean (keep #(:mean %) alphas))
     :min-alpha (if (seq alphas)
                  (apply min (map #(double (:min %)) alphas))
                  0.0)
     :max-alpha (if (seq alphas)
                  (apply max (map #(double (:max %)) alphas))
                  0.0)}))

(defn- feature-share-summary [decs]
  {:mean-active (mean (map :active-features decs))
   :mean-tm-active (mean (map :tm-active decs))
   :mean-tm-share (mean (map :tm-share decs))
   :n (count decs)})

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
        post (post-kill-window decs)
        quick-all (filter #(and (= :aligned (alignment-bin %))
                                (some? (:time-to-kill %))
                                (<= (long (:time-to-kill %)) 3))
                          decs)
        quick-final (filter #(and (>= (long (:episode %)) final-third-start)
                                  (= :aligned (alignment-bin %))
                                  (some? (:time-to-kill %))
                                  (<= (long (:time-to-kill %)) 3))
                            decs)]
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
      :quick-kill-aligned (agg-stats quick-all)
      :quick-kill-aligned-final-third (agg-stats quick-final)}
     :quick-kill-aligned (agg-stats quick-all)
     :quick-kill-aligned-final-third (agg-stats quick-final)
     :group-norms (group-norm-summary decs)
     :group-norms-aligned (group-norm-summary (filter #(= :aligned (alignment-bin %)) decs))
     :group-norms-misaligned (group-norm-summary (filter #(= :misaligned (alignment-bin %)) decs))
     :kill-drift (kill-drift decs)
     :critic-trace (critic-trace-summary decs)
     :feature-share (feature-share-summary decs)
     :spikes
     {:n (count spikes)
      :mean-env-raw (mean (map :env-raw spikes))
      :mean-shaping (mean (map :shaping spikes))
      :mean-scaled-reward (mean (map :scaled-reward spikes))
      :max-scaled-reward (if (seq spikes) (apply max (map :scaled-reward spikes)) 0.0)
      :mean-delta (mean (map :delta spikes))
      :mean-advantage (mean (map :advantage spikes))
      :mean-update-signal (mean (map :update-signal spikes))
      :mean-v-s (mean (map :v-s spikes))
      :mean-realized-return (mean (map :realized-return spikes))
      :mean-ema-after (mean (map :ema spikes))
      :mean-scale-after (mean (map :scale spikes))}
     :post-kill-window
     {:n (count post)
      :mean-advantage (mean (map :advantage post))
      :mean-update-signal (mean (map :update-signal post))
      :turn-update-norm (get-in (group-norm-summary post) ["turn" :mean-update-norm])
      :fire-update-norm (get-in (group-norm-summary post) ["fire" :mean-update-norm])
      :aligned-fraction (if (seq post)
                          (/ (double (count (filter #(= :aligned (alignment-bin %)) post)))
                             (double (count post)))
                          0.0)
      :mean-update-norm (mean (for [d post
                                    g ["turn" "fire"]]
                                (get-in d [:group-stats g :update-norm] 0.0)))}}))

(defn- ensure-dirs! [out-dir]
  (io/make-parents (str out-dir "/traces/x"))
  (io/make-parents (str out-dir "/arms/x")))

(defn run-basic-arm
  "Run one arm on basic raw+shaping with per-decision traces; writes
  <out>/traces/<name>-episodes-0-1-5-11.jsonl and <out>/arms/<name>-basic.edn.
  Returns the basic analysis map."
  ([arm-name] (run-basic-arm arm-name nil default-out))
  ([arm-name critic-arm] (run-basic-arm arm-name critic-arm default-out))
  ([arm-name critic-arm out-dir]
   (ensure-dirs! out-dir)
   (let [arm (arm-spec arm-name critic-arm)
         scenario (arm-scenario arm)
         per-seed (vec (for [seed seeds] (run-seed arm scenario seed)))
         episodes (vec (mapcat :episodes per-seed))
         checkpoints (vec (mapcat :checkpoints per-seed))
         decs (vec (mapcat :decisions per-seed))
         path (str out-dir "/traces/" arm-name "-episodes-0-1-5-11.jsonl")
         _ (write-jsonl! path checkpoints)
         result (assoc (analyze-arm arm episodes decs)
                       :trace-file path
                       :trace-rows (count checkpoints)
                       :decision-count (count decs))]
     (spit (str out-dir "/arms/" arm-name "-basic.edn") (pr-str result))
     (println (format "%-24s basic mean %8.3f reached %2d/60 steps %6.2f fire-on %.4f quick-all %+6.2f (n=%d) quick-final %+6.2f (n=%d) drift %.2f"
                      (:label arm)
                      (double (:mean-reward result))
                      (long (:reached result))
                      (double (:mean-steps result))
                      (double (:fire-on result))
                      (double (get-in result [:quick-kill-aligned :mean-bias]))
                      (long (get-in result [:quick-kill-aligned :n]))
                      (double (get-in result [:quick-kill-aligned-final-third :mean-bias]))
                      (long (get-in result [:quick-kill-aligned-final-third :n]))
                      (double (get-in result [:kill-drift :scaled-kill-range]))))
     (flush)
     result)))

(defn- run-env-scenario [arm scenario-key seed]
  (let [scenario (case scenario-key
                   :health_gathering (sc/load-scenario :health_gathering)
                   :defend_the_center (sc/load-scenario :defend_the_center))
        agent-opts (:agent-opts arm)
        opts (cond-> (merge {:seed seed :episodes episodes
                             :max-steps (long (:max-steps scenario))
                             :attention? true
                             :tm? (if (contains? arm :tm?) (:tm? arm) true)}
                            agent-opts)
               (:credit arm) (assoc :credit (:credit arm))
               (:reward-centering arm) (assoc :reward-centering (:reward-centering arm)))
        r (run/run-agent scenario opts)]
    (:episodes r)))

(defn- run-envs-arm
  "Run health_gathering and defend_the_center with mechanism options on;
  writes <out>/arms/<name>-envs.edn and episode JSONLs."
  ([arm-name] (run-envs-arm arm-name nil default-out))
  ([arm-name critic-arm] (run-envs-arm arm-name critic-arm default-out))
  ([arm-name critic-arm out-dir]
   (ensure-dirs! out-dir)
   (let [arm (arm-spec arm-name critic-arm)
         health-eps (vec (mapcat (fn [seed] (run-env-scenario arm :health_gathering seed)) seeds))
         defend-eps (vec (mapcat (fn [seed] (run-env-scenario arm :defend_the_center seed)) seeds))
         _ (write-jsonl! (str out-dir "/" arm-name "-health_gathering.jsonl") health-eps)
         _ (write-jsonl! (str out-dir "/" arm-name "-defend_the_center.jsonl") defend-eps)
         summarize (fn [eps]
                     {:n (count eps)
                      :mean-reward (mean (map :reward eps))
                      :sd-reward (sd (map :reward eps))
                      :mean-steps (mean (map :steps eps))
                      :reached (count (filter :reached? eps))
                      :fire-on (let [on (reduce + 0 (for [e eps]
                                                     (long (get (:action-counts e) [1 1] 0))))
                                     off (reduce + 0 (for [e eps]
                                                      (long (get (:action-counts e) [1 0] 0))))
                                     total (+ on off)]
                                 (if (pos? total) (/ (double on) (double total)) 0.0))})
         result {:arm arm-name :label (:label arm)
                 :health_gathering (summarize health-eps)
                 :defend_the_center (summarize defend-eps)}]
     (spit (str out-dir "/arms/" arm-name "-envs.edn") (pr-str result))
     (println (format "%-24s health mean %8.3f reached %2d/60 | defend mean %6.3f reached %2d/60"
                      (:label arm)
                      (double (get-in result [:health_gathering :mean-reward]))
                      (long (get-in result [:health_gathering :reached]))
                      (double (get-in result [:defend_the_center :mean-reward]))
                      (long (get-in result [:defend_the_center :reached]))))
     (flush)
     result)))

(defn run-envs
  ([arm-name] (run-envs arm-name nil default-out))
  ([arm-name critic-arm] (run-envs arm-name critic-arm default-out))
  ([arm-name critic-arm out-dir]
   (run-envs-arm arm-name critic-arm out-dir)))

(defn measure-arm-latency
  "Measure defend_the_center frame-skip 4, 1200 steps on a quiet host with the
  arm's mechanisms on; writes <out>/arms/<name>-latency.edn."
  ([arm-name] (measure-arm-latency arm-name nil default-out))
  ([arm-name critic-arm] (measure-arm-latency arm-name critic-arm default-out))
  ([arm-name critic-arm out-dir]
   (ensure-dirs! out-dir)
   (let [arm (arm-spec arm-name critic-arm)
         base (sc/load-scenario :defend_the_center)
         scenario (cond-> base
                    (:credit arm) (update :credit merge (:credit arm)))
         agent-opts (cond-> (merge (:agent-opts arm)
                                   (when (:reward-centering arm)
                                     {:reward-centering (:reward-centering arm)}))
                      (contains? arm :tm?) (assoc :tm? (:tm? arm)))
         res (run/measure-latency scenario {:steps 1200 :seed 1 :frame-skip 4
                                            :agent-opts agent-opts})
         summary {:arm arm-name :label (:label arm)
                  :scenario :defend_the_center :frame-skip 4 :steps 1200
                  :feature-width (:feature-width res)
                  :median-ms (get-in res [:e2e :median])
                  :p99-ms (get-in res [:e2e :p99])
                  :mean-ms (get-in res [:e2e :mean])
                  :agent-median-ms (get-in res [:agent :median])
                  :agent-p99-ms (get-in res [:agent :p99])
                  :decisions (:decisions res)
                  :resets (:resets res)}]
     (spit (str out-dir "/arms/" arm-name "-latency.edn") (pr-str summary))
     (println (format "%-24s latency median %.3f ms p99 %.3f ms (agent median %.3f ms p99 %.3f ms)"
                      (:label arm)
                      (double (:median-ms summary))
                      (double (:p99-ms summary))
                      (double (:agent-median-ms summary))
                      (double (:agent-p99-ms summary))))
     (flush)
     summary)))

(defn- read-edn-if [path]
  (when (.exists (io/file path))
    (edn/read-string (slurp path))))

(defn collect-arm-results
  "Read all per-arm basic/env/latency EDN artifacts from out-dir."
  [out-dir]
  (let [arm-names ["a0-control" "shaped-only" "a1-r3" "a2-c1" "a3-c2"
                   "a4-best-critic+r3" "a5-channel-norm"
                   "a6-a4+channel-norm" "d1-no-tm"]]
    (vec
     (for [name arm-names
           :let [basic (read-edn-if (str out-dir "/arms/" name "-basic.edn"))]
           :when basic]
       {:arm name
        :basic basic
        :envs (read-edn-if (str out-dir "/arms/" name "-envs.edn"))
        :latency (read-edn-if (str out-dir "/arms/" name "-latency.edn"))}))))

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

(defn paired-contrasts
  "Paired-seed bootstrap for every Round 2 arm vs raw control A0 and vs
  shaped-only (5 seed clusters, 10,000 resamples seed 20261217)."
  [out-dir]
  (let [results (collect-arm-results out-dir)
        by-arm (into {} (map (fn [r] [(:arm r) r]) results))
        score (fn [arm]
                (let [b (get-in by-arm [arm :basic])]
                  (when b
                    (mapv #(get-in b [:per-seed % :mean-reward]) seeds))))
        control (score "a0-control")
        shaped (score "shaped-only")
        arm-order ["a1-r3" "a2-c1" "a3-c2" "a4-best-critic+r3"
                   "a5-channel-norm" "a6-a4+channel-norm" "d1-no-tm"]]
    (vec
     (for [arm arm-order
           :let [s (score arm)]
           :when s
           base [["raw-control" control] ["shaped-only" shaped]]]
       (let [[bname bscore] base]
         (assoc (paired-bootstrap s bscore)
                :arm arm
                :contrast (str arm " - " bname)
                :base bname))))))

(defn- read-jsonl [path]
  (when (.exists (io/file path))
    (with-open [r (io/reader path)]
      (doall
       (for [line (line-seq r)
             :when (seq (str/trim line))]
         (json/read-str line :key-fn keyword))))))

(defn- outcome-bias [rows]
  (let [n (count rows)]
    {:n n
     :mean-v (mean (map :v-s rows))
     :mean-g (mean (map :realized-return rows))
     :mean-bias (mean (map #(- (double (:v-s %))
                               (double (:realized-return %)))
                          rows))}))

(defn checkpoint-outcome-reanalysis
  "Reanalyse committed checkpoint traces (episodes 0,1,5,11) by current/
  observed alignment and outcome. Quick-kill aligned V-G conditions on a
  future outcome and is NOT an accuracy measure."
  [out-dir arm]
  (let [path (str out-dir "/traces/" arm "-episodes-0-1-5-11.jsonl")
        rows (or (read-jsonl path) [])
        aligned (filter :aligned? rows)
        quick? (fn [r]
                 (let [ttk (:time-to-kill r)]
                   (and (some? ttk) (<= (long ttk) 3))))
        qk (filter quick? aligned)
        other (remove quick? aligned)]
    {:metric-label "outcome-conditioned quick-kill V-G (not an accuracy measure)"
     :scope "checkpoint episodes 0,1,5,11 pooled seeds 1-5"
     :all-aligned (outcome-bias aligned)
     :quick-kill-aligned (outcome-bias qk)
     :other-aligned (outcome-bias other)
     :all-states (outcome-bias rows)}))

(defn all-checkpoint-reanalyses [out-dir results]
  (into {}
        (for [r results
              :let [arm (:arm r)]]
          [arm (checkpoint-outcome-reanalysis out-dir arm)])))

(defn format-report [out-dir]
  (let [results (collect-arm-results out-dir)
        pairs (paired-contrasts out-dir)
        reanalysis (all-checkpoint-reanalyses out-dir results)]
    (with-out-str
      (println "=== Round 2 combined critic + R3 diagnostics ===")
      (println "Seeds 1-5 x 12 episodes; basic raw+shaping learning reward; health/defend official scenarios with mechanisms on.")
      (println "NOTE: 'outcome-conditioned quick-kill V-G (not an accuracy measure)' conditions on a future outcome (quick kill happened, ttk<=3) and cannot determine critic accuracy; the pre-registered gate 4 was ill-posed (see erratum in docs/REWARD-ROBUSTNESS.md).")
      (println)
      (println "Arm table:")
      (doseq [{:keys [arm basic envs latency]} results
              :let [h (:health_gathering envs)
                    d (:defend_the_center envs)
                    kk (get-in basic [:quick-kill-aligned])
                    kf (get-in basic [:quick-kill-aligned-final-third])
                    dr (get-in basic [:kill-drift :scaled-kill-range])
                    la latency]]
        (println (format "%-24s basic mean %8.3f reached %2d/60 steps %6.2f fire-on %.4f | health %s | defend %s"
                         arm
                         (double (:mean-reward basic)) (long (:reached basic))
                         (double (:mean-steps basic)) (double (:fire-on basic))
                         (if h (format "%8.3f reached %2d/60"
                                       (double (:mean-reward h))
                                       (long (:reached h)))
                             "n/a")
                         (if d (format "%6.3f reached %2d/60"
                                       (double (:mean-reward d))
                                       (long (:reached d)))
                             "n/a")))
        (println (format "  outcome-conditioned quick-kill V-G (not an accuracy measure) all-12 %+7.3f (n=%d) | final-third %+7.3f (n=%d) | kill-drift range %.3f | latency median %s p99 %s ms"
                         (double (:mean-bias kk)) (long (:n kk))
                         (double (:mean-bias kf)) (long (:n kf))
                         (double dr)
                         (if la (format "%.3f" (double (:median-ms la))) "-")
                         (if la (format "%.3f" (double (:p99-ms la))) "-"))))
      (println)
      (println "Outcome-conditioned checkpoint trace V-G reanalysis (NOT an accuracy measure; episodes 0,1,5,11):")
      (println "  columns: all aligned V-G (n) | quick-kill aligned V-G (n) | other aligned V-G (n) | all states V-G (n)")
      (doseq [{:keys [arm]} results
              :let [r (get reanalysis arm)]]
        (println (format "%-24s %+7.3f (n=%d) | %+7.3f (n=%d) | %+7.3f (n=%d) | %+7.3f (n=%d)"
                         arm
                         (double (get-in r [:all-aligned :mean-bias]))
                         (long (get-in r [:all-aligned :n]))
                         (double (get-in r [:quick-kill-aligned :mean-bias]))
                         (long (get-in r [:quick-kill-aligned :n]))
                         (double (get-in r [:other-aligned :mean-bias]))
                         (long (get-in r [:other-aligned :n]))
                         (double (get-in r [:all-states :mean-bias]))
                         (long (get-in r [:all-states :n])))))
      (println)
      (println "Critic V/G overall and by time-to-kill (V / G / V-G; ttk rows are outcome-conditioned descriptors, not accuracy):")
      (doseq [{:keys [arm basic]} results
              :let [c (:critic basic)]]
        (println (format "%-24s overall n=%d V=%+.2f G=%+.2f V-G=%+.2f corr=%+.2f"
                         arm (long (get-in c [:overall :n]))
                         (double (get-in c [:overall :mean-v]))
                         (double (get-in c [:overall :mean-return]))
                         (double (get-in c [:overall :mean-bias]))
                         (double (get-in c [:overall :corr]))))
        (doseq [k [:kill-now :ttk-1-3 :ttk-4-8 :no-kill]]
          (let [x (get-in c [:by-time-to-kill k])]
            (println (format "  %-10s n=%4d V=%+7.2f G=%+7.2f V-G=%+7.2f"
                             (name k) (long (:n x))
                             (double (:mean-v x)) (double (:mean-return x))
                             (double (:mean-bias x)))))))
      (println)
      (println "Kill-target drift by checkpoint episode (pooled kills across seeds):")
      (doseq [{:keys [arm basic]} results
              :let [d (:kill-drift basic)]]
        (println (format "%-24s scaled-kill range %.3f" arm
                         (double (:scaled-kill-range d))))
        (doseq [row (:checkpoints d)]
          (println (format "  ep %2d n=%d scale=%.3f scaled=%.3f env-raw=%+.2f composed=%+.2f"
                           (long (:episode row)) (long (:n row))
                           (double (:mean-scale row))
                           (double (:mean-scaled-reward row))
                           (double (:mean-env-raw row))
                           (double (:mean-composed-raw row))))))
      (println)
      (println "Group norms (aligned) and post-spike windows:")
      (doseq [{:keys [arm basic]} results
              :let [ga (:group-norms-aligned basic)
                    pk (:post-kill-window basic)]]
        (println (format "%-24s aligned turn/fire update %.5f/%.5f | spikes n=%d mean-scaled %.3f max %.3f | post-kill n=%d adv %+.3f update-sig %+.3f norm %.5f aligned %.3f"
                         arm
                         (double (get-in ga ["turn" :mean-update-norm] 0.0))
                         (double (get-in ga ["fire" :mean-update-norm] 0.0))
                         (long (get-in basic [:spikes :n]))
                         (double (get-in basic [:spikes :mean-scaled-reward]))
                         (double (get-in basic [:spikes :max-scaled-reward]))
                         (long (:n pk))
                         (double (:mean-advantage pk))
                         (double (:mean-update-signal pk))
                         (double (:mean-update-norm pk))
                         (double (:aligned-fraction pk)))))
      (println)
      (println "Critic traces / per-feature alpha / active & TM share:")
      (doseq [{:keys [arm basic]} results
              :let [ct (:critic-trace basic)
                    fs (:feature-share basic)]]
        (println (format "%-24s trace mean %.3f max %.3f nonzero %d | alpha mean %.4f range [%.4f,%.4f] | active %.1f tm-active %.1f tm-share %.3f"
                         arm
                         (double (:mean-trace-norm ct))
                         (double (:max-trace-norm ct))
                         (long (:nonzero-trace-decisions ct))
                         (double (:mean-alpha-mean ct))
                         (double (:min-alpha ct)) (double (:max-alpha ct))
                         (double (:mean-active fs)) (double (:mean-tm-active fs))
                         (double (:mean-tm-share fs)))))
      (println)
      (println "Paired-seed bootstrap (10,000 resamples seed 20261217, percentile 95% CI; per-seed diffs seeds 1..5):")
      (doseq [p pairs]
        (println (format "%-42s %+8.3f [%+8.3f,%+8.3f] [%s]"
                         (:contrast p) (double (:mean p))
                         (double (:lo p)) (double (:hi p))
                         (str/join "," (map #(format "%+.2f" (double %))
                                            (:per-seed p)))))))))

(defn- gate-notes [out-dir results]
  (let [by-arm (into {} (map (fn [r] [(:arm r) r]) results))
        quick-all (fn [arm] (get-in by-arm [arm :basic :quick-kill-aligned :mean-bias]))
        a2 (quick-all "a2-c1")
        a3 (quick-all "a3-c2")
        a2n (get-in by-arm ["a2-c1" :basic :quick-kill-aligned :n])
        a3n (get-in by-arm ["a3-c2" :basic :quick-kill-aligned :n])
        a2-wins? (<= (Math/abs (double a2)) (Math/abs (double a3)))
        chosen (if a2-wins? "C1 (A2)" "C2 (A3)")
        a5 (get by-arm "a5-channel-norm")
        a5b (:basic a5)
        a5e (:envs a5)
        drift (get-in a5b [:kill-drift :scaled-kill-range])
        bm (double (:mean-reward a5b))
        br (long (:reached a5b))
        hm (double (get-in a5e [:health_gathering :mean-reward]))
        hr (long (get-in a5e [:health_gathering :reached]))
        dm (double (get-in a5e [:defend_the_center :mean-reward]))
        dr (long (get-in a5e [:defend_the_center :reached]))
        basic-gate (and (>= bm -72.63) (>= br 27))
        health-gate (and (>= hm 469.73) (>= hr 29))
        defend-gate (and (>= dm 1.92) (>= dr 37))
        toys-file (io/file (str out-dir "/toys.edn"))
        toys (when (.exists toys-file) (edn/read-string (slurp toys-file)))
        a5-toys (first (filter #(= "A5 channel-norm" (:label %)) toys))
        toys-gate (boolean (and a5-toys (get-in a5-toys [:metrics :all-pass?])))
        drift-ok (<= (double drift) 3.0)
        policy-gates (and basic-gate health-gate defend-gate)
        a5-all (and drift-ok policy-gates toys-gate)]
    [(format "A4 historical selection (pre-registered on outcome-conditioned quick-kill V-G, not an accuracy measure; gate 4 later retracted as ill-posed): smaller |outcome-conditioned quick-kill V-G| over all 12 episodes: A2 C1 %+.6f (n=%d) vs A3 C2 %+.6f (n=%d); |bias| diff %.6f -> chosen %s; tie rule not needed. A4 = %s + R3 (same R1/R3 values as A1)."
             (double a2) (long a2n) (double a3) (long a3n)
             (Math/abs (- (Math/abs (double a2)) (Math/abs (double a3))))
             chosen chosen)
     (format "A6 conditional: A5 scaled-kill range %.4f <= 3.0: %s. A5 policy gates: basic %s (mean %.3f, reached %d/60), health %s (mean %.3f, reached %d/60), defend %s (mean %.3f, reached %d/60), toys/T6b gate %s. All gates required: %s -> A6 %s."
             (double drift) (if drift-ok "PASS" "FAIL")
             (if basic-gate "PASS" "FAIL") bm br
             (if health-gate "PASS" "FAIL") hm hr
             (if defend-gate "PASS" "FAIL") dm dr
             (if toys-gate "PASS" "FAIL")
             (if a5-all "PASS" "FAIL")
             (if (and drift-ok policy-gates toys-gate)
               "RUN"
               (str "SKIPPED ("
                    (str/join "; "
                              (cond-> []
                                (not drift-ok) (conj "A5 drift range > 3.0")
                                (not basic-gate) (conj "A5 basic gate 1 failed")
                                (not health-gate) (conj "A5 health gate 2 failed")
                                (not defend-gate) (conj "A5 defend gate 2 failed")
                                (not toys-gate) (conj "A5 toys gate 3 failed")))
                    ")")))]))

(defn write-report!
  ([out-dir] (write-report! out-dir {}))
  ([out-dir {:keys [extra-notes]}]
   (ensure-dirs! out-dir)
   (let [results (collect-arm-results out-dir)
         pairs (paired-contrasts out-dir)
         reanalysis (all-checkpoint-reanalyses out-dir results)
         metric-def "outcome-conditioned quick-kill V-G (not an accuracy measure)"
         erratum-note (str "Erratum: '" metric-def "' conditions on a future outcome "
                           "(quick kill happened, ttk<=3) and cannot determine critic "
                           "accuracy; the pre-registered gate 4 was ill-posed and its "
                           "failures are not evidence about C1/C2/propagation. "
                           "See docs/REWARD-ROBUSTNESS.md evaluation erratum.")
         text (str (format-report out-dir)
                   "\nMetric labels:\n"
                   (str "  outcome-conditioned quick-kill V-G (not an accuracy measure)\n")
                   (str "  " erratum-note "\n")
                   "\nPre-registered selection / conditional notes:\n"
                   (str/join "\n" (gate-notes out-dir results)) "\n"
                   (if (seq extra-notes)
                     (str "\n" (str/join "\n" extra-notes) "\n")
                     ""))
         toys-file (io/file (str out-dir "/toys.edn"))
         summary {:method {:seeds seeds :episodes episodes
                           :trace-checkpoints (vec (sort checkpoints))
                           :gamma gamma
                           :final-third-start final-third-start
                           :bootstrap {:reps boot-reps :seed boot-seed
                                       :clusters "5 seeds; paired seed-mean differences; percentile 95% CI"}
                           :critic-analysis-over "all 12 episodes per seed/arm"
                           :metric-label metric-def
                           :metric-note "Outcome-conditioned quick-kill V-G conditions on future quick kill and is NOT a critic-accuracy measure; gate 4 ill-posed (see evaluation erratum in docs/REWARD-ROBUSTNESS.md)."}
                  :metric-definitions {:outcome-conditioned-quick-kill-vg metric-def
                                       :erratum erratum-note}
                  :checkpoint-outcome-reanalysis reanalysis
                  :arms results
                  :paired pairs
                  :selection-notes (gate-notes out-dir results)
                  :toys (when (.exists toys-file) (edn/read-string (slurp toys-file)))}]
     (spit (str out-dir "/summary.edn") (pr-str summary))
     (spit (str out-dir "/report.txt") text)
     text)))

(defn -main [& args]
  (let [out-dir (or (System/getenv "DOOM_ROUND2_OUT") default-out)
        mode (or (System/getenv "DOOM_ROUND2_MODE")
                 (System/getenv "DOOM_ROUND2_ARM")
                 "report")
        critic-env (System/getenv "DOOM_ROUND2_CRITIC")
        critic-arm (case critic-env
                     "c1" :c1
                     "c2" :c2
                     nil)
        arm (or (System/getenv "DOOM_ROUND2_ARM") mode)]
    (case mode
      "basic" (run-basic-arm arm critic-arm out-dir)
      "envs" (run-envs arm critic-arm out-dir)
      "latency" (measure-arm-latency arm critic-arm out-dir)
      "report" (do (write-report! out-dir)
                   (print (slurp (str out-dir "/report.txt"))))
      (throw (ex-info "unknown DOOM_ROUND2_MODE" {:mode mode})))
    (flush)
    (System/exit 0)))
