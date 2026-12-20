(ns doom.shared-util
  "Shared Doom demo helpers (stats, bootstrap, CLI parsing, reward-round
  decision analysis, run-loop glue, and Q-value helpers). Consolidates helper
  families that were previously copied across demos/doom namespaces while
  preserving exact formulas, RNG usage, defaults, CLI parsing and public
  wrappers.

  Deliberately NOT consolidated here:
  - reward_round2/reward-traces decision-record: round2 records extra C1/C2/
    R3/A5 fields (:update-signal :channel-ema :critic-* :active-features
    :tm-* :advantage-scale-state) and takes agent-before/space; traces keeps
    the smaller record shape.
  - effectiveness-v2/v3/v4 -main and v3/v4 arm-scenario: each round has its
    own accepted arm specs, joint/anneal handling, and CLI subcommands.
  - phase8 vs spatial-eval fixture search dirs: both call fixture-file with
    their own candidate directory lists.
  - conv.clj strongest-bucket vs strongest-cell: different output shapes
    (:sector/:band vs :row/:col) and candidate domains.
  - run.clj mean/stddev vs shared mean/sd: run's mean returns nil for empty
    input and run's stddev is population SD (divide by n), not sample sd
    (divide by n-1).
  - demo Q helpers vs holon.agent.q/policy: engine q-values/max-q/argmax are
    private and engine files are outside the demo scope; baselines and
    modular share the demo-local implementations here.
  - stats/quantile/bootstrap copies in engine/bench/scripts (e.g.
    holon.region.calibration/paired-bootstrap with next-long RNG and
    :lower/:upper keys, spatial median, bench quantile) differ numerically or
    are outside demos/doom ownership; the demo helpers here preserve the
    accepted demo outputs exactly."
  (:require [clojure.data.json :as json]
            [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [doom.agent :as agent]
            [doom.env :as denv]
            [holon.agent.loop :as loop]
            [holon.rng :as rng]))


(def default-boot-reps 10000)
(def default-boot-seed 20261217)
(def default-episodes 12)
(def default-checkpoints #{0 1 5 11})
(def default-gamma 0.95)

;; --- statistics -------------------------------------------------------------

(defn mean [xs]
  (if (seq xs) (/ (reduce + 0.0 (map double xs)) (double (count xs))) 0.0))

(defn sd [xs]
  (if (<= (count xs) 1)
    0.0
    (let [mu (mean xs)
          variance (/ (reduce + 0.0
                              (map #(let [diff (- (double %) mu)] (* diff diff))
                                   xs))
                      (double (dec (count xs))))]
      (Math/sqrt variance))))

(defn median [xs]
  (let [sv (vec (sort (map double xs)))
        n (count sv)]
    (if (zero? n)
      0.0
      (if (odd? n)
        (double (nth sv (quot n 2)))
        (* 0.5 (+ (double (nth sv (dec (quot n 2))))
                  (double (nth sv (quot n 2)))))))))

(defn quantile-arr
  "Percentile on a pre-sorted double array; 0.0 when empty. Index is
  floor(p * (n - 1)) clamped to [0, n-1] (linear nearest-rank convention)."
  ^double [^doubles sorted ^double p]
  (let [n (alength sorted)]
    (if (pos? n)
      (let [i (max 0 (min (dec n) (long (Math/floor (* p (dec n))))))]
        (aget sorted i))
      0.0)))

(defn quantile-sorted
  "Percentile on a pre-sorted collection of numbers (0.0 empty)."
  [sorted p]
  (quantile-arr (double-array (map double sorted)) (double p)))

(defn quantile
  "Percentile over an unsorted collection of numbers (0.0 empty)."
  [xs p]
  (let [sv (vec (sort (map double xs)))
        n (count sv)]
    (if (pos? n)
      (let [i (max 0 (min (dec n) (long (Math/floor (* (double p) (dec n))))))]
        (double (nth sv i)))
      0.0)))

;; --- paired bootstrap -------------------------------------------------------

(defn paired-bootstrap-diffs
  "Paired percentile bootstrap over fixed diffs (10,000 resamples seed
  20261217 by default). The RNG call order and percentile convention match the
  original per-namespace copies."
  ([diffs] (paired-bootstrap-diffs diffs default-boot-seed default-boot-reps))
  ([diffs seed reps]
   (let [n (count diffs)
         r (rng/make-rng seed)
         boots (double-array reps)]
     (dotimes [i reps]
       (let [s (loop [k 0 acc 0.0]
                 (if (< k n)
                   (recur (inc k) (+ acc (double (nth diffs (rng/next-int! r n)))))
                   acc))]
         (aset boots i (/ s (double n)))))
     (java.util.Arrays/sort boots)
     {:mean (mean diffs)
      :lo (quantile-arr boots 0.025)
      :hi (quantile-arr boots 0.975)
      :per-seed diffs
      :reps reps
      :seed seed})))

(defn paired-bootstrap
  "Paired bootstrap over paired score vectors a - b."
  [a-scores b-scores]
  (paired-bootstrap-diffs (mapv - a-scores b-scores)
                          default-boot-seed default-boot-reps))

;; --- CLI / action / IO helpers ---------------------------------------------

(defn parse-args [args]
  (loop [xs args m {}]
    (if (seq xs)
      (let [k (first xs)]
        (if (str/starts-with? k "--")
          (recur (nnext xs) (assoc m (keyword (subs k 2)) (second xs)))
          (recur (next xs) m)))
      m)))

(defn action-counts-update [m actions]
  (reduce (fn [acc [i a]] (assoc acc [i a] (inc (long (get acc [i a] 0)))))
          m (map-indexed vector actions)))

(defn threshold-hit? [scenario episode-reward]
  (let [t (:threshold scenario)
        value (double (or (:value t) 0.0))]
    (if (= :>= (:op t :>=))
      (>= (double episode-reward) value)
      (<= (double episode-reward) value))))

(defn write-jsonl! [path rows]
  (io/make-parents path)
  (spit path (str (str/join "\n" (map json/write-str rows)) "\n")))

(defn action-for-turn
  "Action index vector for a policy group set with :turn set to turn and all
  other groups at their still/off value. Unknown group ids fall back to the
  first value; out-of-range falls back to index 0."
  [groups turn]
  (mapv (fn [{:keys [id values]}]
          (let [v (case id
                    :turn turn
                    :move :still
                    :fire :off
                    :strafe :still
                    :use :off
                    (first values))]
            (max 0 (.indexOf ^java.util.List (vec values) v))))
        groups))

(defn read-edn-dir
  "Read all .edn files under dir in sorted path order."
  [dir]
  (let [files (->> (file-seq (io/file dir))
                   (filter #(and (.isFile ^java.io.File %)
                                 (str/ends-with? (.getName ^java.io.File %) ".edn")))
                   sort)]
    (mapv #(edn/read-string (slurp %)) files)))

(defn fixture-file
  "Locate fixture name under the first existing candidate directory."
  [name dirs]
  (let [cands (map #(io/file % name) dirs)
        f (first (filter #(.exists ^java.io.File %) cands))]
    (when-not f (throw (ex-info "fixture not found" {:name name})))
    f))

;; --- reward-round decision analysis ----------------------------------------

(defn finalize-decisions [decs gamma]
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

(defn alignment-bin [d]
  (if-not (and (pos? (long (or (:enemy-count d) 0)))
               (some? (:enemy-bearing d)))
    :no-enemy
    (let [b (Math/abs (double (:enemy-bearing d)))]
      (cond (<= b 0.12) :aligned
            (<= b 0.35) :near
            :else :misaligned))))

(defn ttk-bin [d]
  (let [ttk (:time-to-kill d)]
    (cond
      (nil? ttk) :no-kill
      (zero? (long ttk)) :kill-now
      (<= (long ttk) 3) :ttk-1-3
      (<= (long ttk) 8) :ttk-4-8
      :else :ttk-9+)))

(defn episode-bin [ep]
  (cond (< ep 2) :ep0-1
        (< ep 5) :ep2-4
        (< ep 9) :ep5-8
        :else :ep9-11))

(defn agg-stats [decs]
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

(defn grouped [decs keyfn]
  (into {}
        (for [[k rs] (group-by keyfn decs)]
          [k (agg-stats rs)])))

(defn group-norm-summary [decs]
  (into {}
        (for [g ["turn" "fire"]]
          [g (let [ts (keep #(get-in % [:group-stats g :trace-norm]) decs)
                   us (keep #(get-in % [:group-stats g :update-norm]) decs)]
               {:mean-trace-norm (mean ts)
                :mean-update-norm (mean us)
                :nonzero-updates (count (filter #(> (double %) 0.0) us))
                :n (count decs)})])))

(defn post-kill-window
  ([decs] (post-kill-window decs default-episodes))
  ([decs episode-count]
   (let [by-se (group-by (juxt :seed :episode) decs)
         windows
         (for [[seed eps] (group-by :seed decs)
               ep (range 0 (dec episode-count))
               :let [cur (sort-by :decision (get by-se [seed ep]))
                     nxt (sort-by :decision (get by-se [seed (inc ep)]))]
               :when (and (some :kill? cur) (seq nxt))]
           (take 3 nxt))]
     (vec (mapcat identity windows)))))

(defn kill-drift
  ([decs] (kill-drift decs default-checkpoints))
  ([decs checkpoints]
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
     {:checkpoints rows :scaled-kill-range rng})))

(defn critic-trace-summary [decs]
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

(defn feature-share-summary [decs]
  {:mean-active (mean (map :active-features decs))
   :mean-tm-active (mean (map :tm-active decs))
   :mean-tm-share (mean (map :tm-share decs))
   :n (count decs)})

(defn analyze-arm
  "Arm-level decision analysis. Default shape matches reward-traces; with
  :extended? true matches reward-round2 (adds final-third quick-kill,
  kill-drift, critic-trace, feature-share, update-signal means)."
  ([arm episodes decs]
   (analyze-arm arm episodes decs {}))
  ([arm episodes decs {:keys [extended? final-third-start episode-count checkpoints]
                       :or {extended? false
                            final-third-start 8
                            episode-count default-episodes
                            checkpoints default-checkpoints}}]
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
         post (post-kill-window decs episode-count)
         quick-all (filter #(and (= :aligned (alignment-bin %))
                                 (some? (:time-to-kill %))
                                 (<= (long (:time-to-kill %)) 3))
                           decs)]
     (if extended?
       (let [quick-final (filter #(and (>= (long (:episode %)) final-third-start)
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
          :kill-drift (kill-drift decs checkpoints)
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
                                     (get-in d [:group-stats g :update-norm] 0.0)))}})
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
         :quick-kill-aligned (agg-stats quick-all)}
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
                                   (get-in d [:group-stats g :update-norm] 0.0)))}}))))

(defn run-seed-agent
  "Shared reward-round episode/decision runner. :arm-agent-opts and
  :record-fn supply the namespace-specific policy options and decision record;
  :reset-episode supplies doom.run/reset-agent-episode (passed in to avoid a
  namespace cycle). Default protocol constants match the frozen reward rounds
  (12 episodes, checkpoints 0/1/5/11, gamma 0.95)."
  [arm scenario seed {:keys [arm-agent-opts record-fn reset-episode
                             episode-count checkpoints gamma]
                      :or {episode-count default-episodes
                           checkpoints default-checkpoints
                           gamma default-gamma}}]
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
              episodes-n (long episode-count)]
          (if (>= ep episodes-n)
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
                  dec (record-fn arm scenario seed ep step-in-ep'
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
                  (if (>= (inc ep) episodes-n)
                    {:episodes episode-rows'
                     :checkpoints checkpoint-rows'
                     :decisions all-decs'}
                    (let [agent'' (if done?
                                    agent'
                                    (reset-episode agent' env))]
                      (recur agent'' (inc ep) 0 0.0 {} [] episode-rows'
                             checkpoint-rows' all-decs'))))
                (recur agent' ep step-in-ep' ep-reward' ep-actions' decs'
                       episode-rows checkpoint-rows all-decs))))))
      (finally (denv/close-env! env)))))

;; --- effectiveness v3/v4 agent runner --------------------------------------

(defn run-agent-seed
  "Shared v3/v4 arm/scenario/seed runner. scenario is built by the caller via
  its round-specific arm-scenario; reset-episode supplies
  doom.run/reset-agent-episode to avoid a namespace cycle."
  [scenario scenario-id arm seed episodes-n block-size-n reset-episode]
  (let [config (assoc scenario :seed seed :teacher? false)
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
                               :done? done? :reached? (threshold-hit? scenario ep-reward')
                               :block (* bs (quot ep bs))
                               :action-counts ep-actions
                               :feature-width (:n space)}
                          out' (conj out rec)]
                      (if (>= (inc ep) eps)
                        out'
                        (let [agent'' (if done?
                                        agent'
                                        (reset-episode agent' env))]
                          (recur agent'' (inc ep) 0 0.0 {} out'))))
                    (recur agent' ep step-in-ep' ep-reward' ep-actions' out)))))]
        {:scenario scenario-id :arm arm :seed seed :episodes rows})
      (finally (denv/close-env! env)))))

;; --- demo Q helpers (shared by baselines and modular) ----------------------

(defn q-values ^doubles [g ^longs phi n]
  (let [na (long (:actions g))
        ^doubles w (:w g)
        out (double-array na)]
    (dotimes [a na]
      (let [off (* a n)]
        (aset out a (loop [i 0 s 0.0]
                      (if (< i (alength phi))
                        (recur (inc i) (+ s (aget w (+ off (aget phi i)))))
                        s)))))
    out))

(defn max-q ^double [g ^longs phi n]
  (let [qs (q-values g phi n)]
    (loop [a 1 m (aget qs 0)]
      (if (< a (alength qs))
        (recur (inc a) (Math/max m (aget qs a)))
        m))))

(defn argmax-doubles ^long [^doubles vals]
  (let [na (alength vals)]
    (loop [a 1 bi 0 bv (aget vals 0)]
      (if (< a na)
        (let [v (aget vals a)]
          (recur (inc a) (if (> v bv) a bi) (if (> v bv) v bv)))
        bi))))
