(ns holon.bench.arbiter-a1
  "A1 generic competing-priorities toy benchmark for holon.agent.arbiter.
  Domain-free: three needs, four contexts, three actions, two phases P1/P2.
  Runner: jolt -A:bench -m holon.bench.arbiter-a1 [out-dir]."
  (:require [clojure.java.io :as io]
            [holon.agent.arbiter :as arb]
            [holon.bench.spatial-eval :as ev]
            [holon.rng :as rng]))

(set! *unchecked-math* true)

(def seeds [1 2 3 4 5])
(def p1 [[0.95 0.50 0.10]
         [0.10 0.95 0.50]
         [0.50 0.10 0.95]
         [0.50 0.95 0.10]])
(def p2 [[0.10 0.50 0.95]
         [0.50 0.95 0.10]
         [0.95 0.10 0.50]
         [0.10 0.95 0.50]])

(def train-episodes 120)
(def pre-train-episodes 100)
(def steps-per-episode 100)
(def eval-episodes 250)
(def block-size 10)
(def pre-eval-seed-offset 10000)
(def post-eval-seed-offset 20000)
(def arbiter-seed-offset 1000)
(def boot-seed 20261217)
(def boot-reps 10000)
(def default-out-dir "bench/results/arbiter-a1")

(def arms
  ["bayes-arbiter" "bayes-no-forget" "bayes-greedy"
   "bayes-no-conjunction" "bayes-no-context" "bayes-no-need"
   "fixed-headroom-avg" "fixed-urgency" "myopic-oracle"])

(def arm-specs
  {"bayes-arbiter"
   {:type :arbiter :mode :full :feature-width 30
    :explore :thompson :tau 1.0 :forget 0.999
    :prior-var 0.01 :sigma2 0.02}
   "bayes-no-forget"
   {:type :arbiter :mode :full :feature-width 30
    :explore :thompson :tau 1.0 :forget 1.0
    :prior-var 0.01 :sigma2 0.02}
   "bayes-greedy"
   {:type :arbiter :mode :full :feature-width 30
    :explore :greedy :tau 1.0 :forget 0.999
    :prior-var 0.01 :sigma2 0.02}
   "bayes-no-conjunction"
   {:type :arbiter :mode :no-conjunction :feature-width 8
    :explore :thompson :tau 1.0 :forget 0.999
    :prior-var 0.01 :sigma2 0.02}
   "bayes-no-context"
   {:type :arbiter :mode :no-context :feature-width 6
    :explore :thompson :tau 1.0 :forget 0.999
    :prior-var 0.01 :sigma2 0.02}
   "bayes-no-need"
   {:type :arbiter :mode :no-need :feature-width 5
    :explore :thompson :tau 1.0 :forget 0.999
    :prior-var 0.01 :sigma2 0.02}
   "fixed-headroom-avg" {:type :fixed-headroom}
   "fixed-urgency" {:type :fixed-urgency}
   "myopic-oracle" {:type :myopic-oracle}})

;; --- pure helpers ------------------------------------------------------------

(defn- mean [xs]
  (if (seq xs)
    (/ (reduce + 0.0 (map double xs)) (double (count xs)))
    0.0))

(defn D
  "Need deficit D(h) = sum_i (1-h_i)^2."
  [h]
  (reduce + 0.0
          (map (fn [x]
                 (let [d (- 1.0 (double x))]
                   (* d d)))
               h)))

(defn bucket
  "Own-need bucket b = min(4, floor(5*h))."
  [h]
  (min 4 (long (Math/floor (* 5.0 (double h))))))

(defn context-bits
  "Context bits [s1 s2] with s1=(c>=2), s2=c mod 2."
  [c]
  [(if (>= (long c) 2) 1 0) (mod (long c) 2)])

(defn candidate-features
  "Sparse distinct feature indices for candidate/action a with pre-step h,
  context c under the arm's feature mode."
  [arm-key h c a]
  (let [mode (get-in arm-specs [arm-key :mode])
        c (long c)
        a (long a)
        b (bucket (double (nth h a)))]
    (case mode
      :full [0 (+ 1 b) (+ 6 c) (+ 10 (* 4 b) c)]
      :no-conjunction
      (let [[s1 s2] (context-bits c)
            base [0 (+ 1 b)]]
        (cond-> base
          (= 1 (long s1)) (conj 6)
          (= 1 (long s2)) (conj 7)))
      :no-context [0 (+ 1 b)]
      :no-need [0 (+ 1 c)]
      (throw (ex-info "unknown feature mode" {:mode mode})))))

(defn features-by-id
  "Map candidate id 0..2 -> sparse feature indices for pre-step h, context c."
  [arm-key h c]
  {0 (candidate-features arm-key h c 0)
   1 (candidate-features arm-key h c 1)
   2 (candidate-features arm-key h c 2)})

(defn start-episode
  "Draw independent initial needs h_i = 0.55 + 0.20*U(0,1) from env RNG."
  [env-rng]
  (mapv (fn [_] (+ 0.55 (* 0.20 (double (rng/next-double! env-rng)))))
        (range 3)))

(defn env-step
  "One environment step given pre-step h, action a, sampled context c, phase
  matrix, and env RNG. Decays all needs by 0.05, consumes exactly one uniform
  draw for the Bernoulli success regardless of action, applies +0.5 on success,
  and returns {:h :reward :critical? :success?}."
  [h action c pmatrix env-rng]
  (let [hd (mapv (fn [x] (max 0.0 (- (double x) 0.05))) h)
        u (double (rng/next-double! env-rng))
        p (double (get-in pmatrix [(long c) (long action)]))
        success? (< u p)
        h-after (if success?
                  (assoc hd (long action)
                         (min 1.0 (+ (double (nth hd action)) 0.5)))
                  hd)]
    {:h h-after
     :reward (- (D h) (D h-after))
     :critical? (boolean (some #(< (double %) 0.10) h-after))
     :success? success?}))

(defn- argmax-lowest [vals]
  (let [v (vec vals)]
    (loop [a 1 bi 0 bv (double (nth v 0))]
      (if (< a (count v))
        (let [x (double (nth v a))]
          (recur (inc a) (if (> x bv) a bi) (if (> x bv) x bv)))
        bi))))

(defn- argmin-lowest [vals]
  (let [v (vec vals)]
    (loop [a 1 bi 0 bv (double (nth v 0))]
      (if (< a (count v))
        (let [x (double (nth v a))]
          (recur (inc a) (if (< x bv) a bi) (if (< x bv) x bv)))
        bi))))

(defn fixed-urgency-action [h]
  (argmin-lowest h))

(defn fixed-headroom-action [h]
  (let [hd (mapv (fn [x] (max 0.0 (- (double x) 0.05))) h)
        dh (D h)
        dhd (D hd)
        vals (mapv (fn [a]
                     (let [hs (assoc hd (long a)
                                     (min 1.0 (+ (double (nth hd a)) 0.5)))]
                       (- dh (+ (* 0.5 (D hs)) (* 0.5 dhd)))))
                   (range 3))]
    (argmax-lowest vals)))

(defn myopic-oracle-action [h c pmatrix]
  (let [hd (mapv (fn [x] (max 0.0 (- (double x) 0.05))) h)
        dh (D h)
        dhd (D hd)
        vals (mapv (fn [a]
                     (let [hs (assoc hd (long a)
                                     (min 1.0 (+ (double (nth hd a)) 0.5)))
                           p (double (get-in pmatrix [(long c) (long a)]))]
                       (- dh (+ (* p (D hs)) (* (- 1.0 p) dhd)))))
                   (range 3))]
    (argmax-lowest vals)))

;; --- training/evaluation -----------------------------------------------------

(defn- greedy-arbiter-action [arb-state features-by-id]
  (first (arb/select (assoc arb-state :explore :greedy) features-by-id)))

(defn- make-arm-state [arm-key seed]
  (let [spec (get arm-specs arm-key)]
    (if (= :arbiter (:type spec))
      (let [a (arb/make-arbiter (assoc spec :seed (+ (long seed)
                                                     (long arbiter-seed-offset))))]
        (reduce arb/add-candidate a [0 1 2]))
      nil)))

(defn- choose-action
  "Training action selection. Returns [state' action chosen-features]. For
  arbiter arms state' has select RNG advanced; features are pre-step."
  [arm-key spec state h c pmatrix]
  (case (:type spec)
    :arbiter
    (let [fb (features-by-id arm-key h c)
          [state' info] (arb/select state fb)
          a (long (:chosen info))]
      [state' a (get fb a)])
    :fixed-headroom [state (fixed-headroom-action h) nil]
    :fixed-urgency [state (fixed-urgency-action h) nil]
    :myopic-oracle [state (myopic-oracle-action h c pmatrix) nil]
    (throw (ex-info "unknown arm type" {:arm arm-key}))))

(defn- eval-episode
  [arm-key spec state phase-matrix eval-rng]
  (let [h0 (start-episode eval-rng)]
    (loop [step 0 h h0 ret 0.0 crit 0]
      (if (< step (long steps-per-episode))
        (let [c (long (rng/next-int! eval-rng 4))
              action
              (case (:type spec)
                :arbiter (:chosen (second (arb/select
                                           (assoc state :explore :greedy)
                                           (features-by-id arm-key h c))))
                :fixed-headroom (fixed-headroom-action h)
                :fixed-urgency (fixed-urgency-action h)
                :myopic-oracle (myopic-oracle-action h c phase-matrix))
              r (env-step h action c phase-matrix eval-rng)]
          (recur (inc step) (:h r) (+ ret (double (:reward r)))
                 (if (:critical? r) (inc (long crit)) crit)))
        {:return ret :critical-steps crit}))))

(defn- evaluate
  "Evaluate current state greedily on 250 fresh episodes with separate env RNG
  seed offset. No updates; returns mean return and critical-step fraction."
  [arm-key spec state phase-matrix env-seed]
  (let [r (rng/make-rng (long env-seed))
        n (long eval-episodes)
        res (loop [ep 0 returns [] crit 0]
              (if (< ep n)
                (let [e (eval-episode arm-key spec state phase-matrix r)]
                  (recur (inc ep) (conj returns (double (:return e)))
                         (+ crit (long (:critical-steps e)))))
                {:returns returns :crit crit}))
        total-steps (* n (long steps-per-episode))]
    {:mean-return (mean (:returns res))
     :critical-step-fraction (/ (double (:crit res)) (double (max 1 total-steps)))
     :episode-returns (:returns res)}))

(defn- training-episode
  [arm-key spec state phase-matrix env-rng]
  (let [h0 (start-episode env-rng)]
    (loop [step 0 h h0 state state ret 0.0 crit 0]
      (if (< step (long steps-per-episode))
        (let [c (long (rng/next-int! env-rng 4))
              [state' action chosen-fs]
              (choose-action arm-key spec state h c phase-matrix)
              r (env-step h action c phase-matrix env-rng)
              ret' (+ ret (double (:reward r)))
              crit' (if (:critical? r) (inc (long crit)) crit)
              state'' (if (= :arbiter (:type spec))
                        (arb/observe state' action chosen-fs (:reward r))
                        state')]
          (recur (inc step) (:h r) state'' ret' crit'))
        {:return ret :critical-steps crit :state state}))))

(defn- block-means [xs]
  (let [n (long block-size)]
    (mapv mean (partition n xs))))

(defn run-arm-seed
  "Run one arm and seed per frozen A1 protocol: 100 P1 + 20 P2 training
  episodes (12,000 steps); pre-change P1 and post-change P2 eval (250 fresh
  episodes each, separate env RNG seeds); greedy posterior-mean eval."
  [arm-key seed]
  (let [spec (get arm-specs arm-key)
        _ (when-not spec
            (throw (ex-info "unknown A1 arm" {:arm arm-key})))
        seed (long seed)
        env-rng (rng/make-rng seed)
        state0 (make-arm-state arm-key seed)]
    (loop [ep 0 state state0 returns [] crit 0 pre nil]
      (if (< ep (long train-episodes))
        (let [phase-mat (if (< ep (long pre-train-episodes)) p1 p2)
              tr (training-episode arm-key spec state phase-mat env-rng)
              returns' (conj returns (double (:return tr)))
              crit' (+ crit (long (:critical-steps tr)))
              state' (:state tr)
              pre' (if (= ep 99)
                     (evaluate arm-key spec state' p1
                               (+ seed (long pre-eval-seed-offset)))
                     pre)]
          (recur (inc ep) state' returns' crit' pre'))
        (let [post (evaluate arm-key spec state p2
                             (+ seed (long post-eval-seed-offset)))
              total-steps (* (long train-episodes) (long steps-per-episode))]
          {:arm arm-key
           :seed seed
           :arm-spec spec
           :pre (assoc pre :episodes (long eval-episodes))
           :post (assoc post :episodes (long eval-episodes))
           :training {:episodes (long train-episodes)
                      :returns returns
                      :block-means (block-means returns)
                      :critical-step-fraction
                      (/ (double crit) (double (max 1 total-steps)))}})))))

;; --- contrasts/gates ---------------------------------------------------------

(defn paired-diff-ci
  "Paired-seed bootstrap CI (a - b), 10,000 resamples, seed 20261217,
  percentile 95% CI; same procedure as the accepted benchmark harness."
  [a-values b-values]
  (ev/paired-ci (vec a-values) (vec b-values)))

(defn- phase-means [seed-results arm phase]
  (mapv #(double (get-in % [phase :mean-return]))
        (get seed-results arm)))

(defn- contrast [seed-results arm-a arm-b phase check-fn]
  (let [ci (paired-diff-ci (phase-means seed-results arm-a phase)
                           (phase-means seed-results arm-b phase))]
    (assoc ci
           :arm-a arm-a :arm-b arm-b :phase phase
           :passed? (boolean (check-fn (:lo ci))))))

(defn compute-gates
  "Compute pre-registered G1-G4 contrasts/gates from per-arm seed result
  vectors. All comparisons are arm A minus comparator on eval mean return."
  [seed-results]
  (let [g1a (contrast seed-results "bayes-arbiter" "fixed-headroom-avg"
                       :pre #(> (double %) 0.0))
        g1b (contrast seed-results "bayes-arbiter" "bayes-no-context"
                       :pre #(> (double %) 0.0))
        g2 (contrast seed-results "bayes-arbiter" "bayes-no-conjunction"
                     :pre #(> (double %) 0.0))
        g3a (contrast seed-results "bayes-arbiter" "bayes-no-forget"
                      :post #(> (double %) 0.0))
        g3b (contrast seed-results "bayes-arbiter" "bayes-no-forget"
                      :pre #(> (double %) -0.02))
        g3c (contrast seed-results "bayes-arbiter" "fixed-headroom-avg"
                      :post #(> (double %) 0.0))
        g4a (contrast seed-results "bayes-arbiter" "bayes-greedy"
                      :post #(> (double %) 0.0))
        g4b (contrast seed-results "bayes-arbiter" "bayes-greedy"
                      :pre #(> (double %) 0.0))]
    {:g1 {:passed? (and (:passed? g1a) (:passed? g1b))
          :pre-vs-fixed-headroom g1a
          :pre-vs-no-context g1b}
     :g2 {:passed? (:passed? g2)
          :pre-vs-no-conjunction g2}
     :g3 {:passed? (and (:passed? g3a) (:passed? g3b) (:passed? g3c))
          :post-vs-no-forget g3a
          :pre-vs-no-forget g3b
          :post-vs-fixed-headroom g3c}
     :g4 {:passed? (:passed? g4a)
          :post-vs-greedy g4a
          :pre-vs-greedy g4b}}))

;; --- latency and runner ------------------------------------------------------

(defn- quantile [sorted p]
  (let [n (count sorted)]
    (if (pos? n)
      (double (nth sorted (max 0 (min (dec n)
                                      (long (Math/floor (* (double p) (dec n))))))))
      0.0)))

(defn measure-latency
  "Pre-registered latency probe: bayes-arbiter width 30, 3 active candidates,
  1000 warmup + 2000 timed select+observe iterations."
  ([] (measure-latency {}))
  ([{:keys [warmup iterations seed]
     :or {warmup 1000 iterations 2000 seed 20261217}}]
   (let [spec (get arm-specs "bayes-arbiter")
         a0 (reduce arb/add-candidate
                    (arb/make-arbiter (assoc spec :seed seed))
                    [0 1 2])
         fb {0 [0 5 7 27] 1 [0 3 7 19] 2 [0 2 7 15]}
         run-once (fn [a]
                    (let [[a' info] (arb/select a fb)
                          chosen (:chosen info)]
                      (arb/observe a' chosen (get fb chosen) 0.05)))
         a-warm (loop [i 0 a a0]
                  (if (< i (long warmup))
                    (recur (inc i) (run-once a))
                    a))
         times (double-array iterations)]
     (loop [i 0 a a-warm]
       (when (< i (long iterations))
         (let [t0 (System/nanoTime)
               a' (run-once a)
               dt (/ (double (- (System/nanoTime) t0)) 1.0e6)]
           (aset times i dt)
           (recur (inc i) a'))))
     (let [tv (vec (map #(aget times %) (range iterations)))
           sv (vec (sort tv))]
       {:warmup (long warmup)
        :iterations (long iterations)
        :mean-ms (mean tv)
        :median-ms (quantile sv 0.5)
        :p99-ms (quantile sv 0.99)}))))

(defn run-all
  "Run all arms and seeds, returning {:by-arm {arm [seed-results]} :timing}."
  []
  (let [t0 (System/nanoTime)
        by-arm (into {}
                     (for [arm arms]
                       [arm (vec (for [seed seeds]
                                   (let [s0 (System/nanoTime)
                                         r (run-arm-seed arm seed)]
                                     (assoc r :timing
                                            {:run-ms (/ (double (- (System/nanoTime)
                                                                   s0))
                                                        1.0e6)}))))]))]
    {:by-arm by-arm
     :timing {:wall-ms (/ (double (- (System/nanoTime) t0)) 1.0e6)}}))

(defn- arm-summary [seed-results arm]
  (let [rs (get seed-results arm)
        pre (mapv #(get-in % [:pre :mean-return]) rs)
        post (mapv #(get-in % [:post :mean-return]) rs)
        pre-crit (mapv #(get-in % [:pre :critical-step-fraction]) rs)
        post-crit (mapv #(get-in % [:post :critical-step-fraction]) rs)
        blocks (mapv (fn [bi]
                       (mean (map #(get-in % [:training :block-means bi]) rs)))
                     (range (quot (long train-episodes) (long block-size))))]
    {:arm arm
     :arm-spec (get arm-specs arm)
     :pre-mean (mean pre)
     :post-mean (mean post)
     :pre-critical-step-fraction (mean pre-crit)
     :post-critical-step-fraction (mean post-crit)
     :per-seed {:pre-returns pre
                :post-returns post
                :pre-critical pre-crit
                :post-critical post-crit
                :training-block-means (mapv #(get-in % [:training :block-means]) rs)}
     :training-block-means (vec blocks)}))

(defn build-summary [run]
  (let [by-arm (:by-arm run)
        gates (compute-gates by-arm)
        latency (measure-latency)
        latency-pass? (and (<= (double (:median-ms latency)) 0.1)
                           (<= (double (:p99-ms latency)) 0.5))]
    {:experiment "A1"
     :seeds (vec seeds)
     :arms (vec arms)
     :arm-configs arm-specs
     :metrics {:pre-eval-episodes (long eval-episodes)
               :steps-per-episode (long steps-per-episode)
               :train-episodes (long train-episodes)
               :pre-train-episodes (long pre-train-episodes)
               :bootstrap {:reps (long boot-reps) :seed (long boot-seed)}}
     :arm-summaries (into {} (for [arm arms] [arm (arm-summary by-arm arm)]))
     :gates (assoc gates
                   :g5 {:passed? (boolean latency-pass?)
                        :latency-target {:median-ms 0.1 :p99-ms 0.5}
                        :latency latency
                        :latency-passed? (boolean latency-pass?)})
     :latency latency
     :timing (:timing run)}))

(defn- write-edn! [path value]
  (io/make-parents path)
  (spit path (str (pr-str value) "\n")))

(defn run-and-write!
  "Run all arms/seeds, latency probe, and write summary.edn plus per-arm-per-
  seed shards under out-dir. Returns summary."
  ([out-dir] (run-and-write! out-dir {}))
  ([out-dir opts]
   (let [run (run-all)
         summary (build-summary run)]
     (write-edn! (str out-dir "/summary.edn")
                 (assoc summary :out-dir out-dir))
     (doseq [arm arms
             r (get-in run [:by-arm arm])]
       (write-edn! (str out-dir "/shards/" arm "-seed" (:seed r) ".edn")
                   r))
     summary)))

(defn -main [& args]
  (let [out-dir (or (first args) default-out-dir)
        summary (run-and-write! out-dir)]
    (println "A1 summary written" (str out-dir "/summary.edn"))
    (println "gates" (pr-str
                      (into {}
                            (for [g [:g1 :g2 :g3 :g4 :g5]]
                              [g (get-in summary [:gates g :passed?])]))))
    (println "latency median ms" (get-in summary [:latency :median-ms])
             "p99 ms" (get-in summary [:latency :p99-ms]))
    (flush)))
