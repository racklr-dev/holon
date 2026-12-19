(ns doom.agent-test
  (:require [clojure.set :as set]
            [clojure.test :refer [deftest is testing]]
            [doom.actions :as actions]
            [doom.agent :as da]
            [doom.classify :as classify]
            [doom.env :as denv]
            [doom.run :as run]
            [doom.scenarios :as sc]
            [doom.test-util :as tu]
            [holon.agent.env :as env]
            [holon.agent.goals :as goals]
            [holon.agent.loop :as loop]
            [holon.agent.state :as state]))

(deftest feature-space-full-width
  (let [space (da/make-space)]
    (is (= 627 (:n space)) "full Doom feature width with all blocks")
    (is (= 256 (get-in space [:blocks :items :width])))
    (is (= 32 (get-in space [:blocks :events :width])))
    (is (= 256 (get-in space [:blocks :tm :width])))
    (is (= 22 (get-in space [:blocks :enemy-bearing :width])))
    (is (<= 256 (:n space) 1024))))

(deftest sparse-feature-encoding
  (let [space (da/make-space)
        states (tu/fixture-states "basic_states.jsonl")
        cfg (sc/load-scenario :basic)
        obs (classify/observe (first states) cfg)
        phi (da/feature-vector space obs)]
    (is (every? #(<= 0 % (dec (:n space))) phi))
    (is (= (vec (sort (distinct phi))) (vec phi)))
    (is (>= (alength ^longs ^longs phi) 20))
    (is (some #(>= % 256) phi) "scalar blocks encoded")
    (testing "different sector observations share item category bits but differ"
      (let [o-center (assoc-in obs [:scalars :health] 100.0)
            o-left (assoc-in (assoc-in obs [:items] {:enemy-left-near
                                                     {:code (classify/item-code :enemy :left :near)
                                                      :category :enemy :sector :left :distance :near
                                                      :salience 1.0 :novelty 1.0}})
                             [:targets :enemy-bearing] -0.3)
            phi-left (da/feature-vector space o-left)]
        (is (not= (vec phi) (vec phi-left)))
        (is (pos? (count (set/intersection (set phi) (set phi-left)))))))))

(deftest temporal-memory-context-caches-per-tick
  (let [space (da/make-space)
        ff (da/make-feature-fn space true)
        cfg (sc/load-scenario :basic)
        states (tu/fixture-states "basic_states.jsonl")
        obs0 (classify/observe (first states) cfg)
        a {:attention nil :needs [] :values {} :policy nil}
        f0 (ff a obs0 nil)
        f0-again (ff a obs0 nil)
        obs1 (classify/observe (second states) cfg (classify/record-observation obs0))
        f1 (ff a obs1 nil)
        f1-again (ff a obs1 nil)]
    (is (= (vec f0) (vec f0-again))
        "same tic observation returns cached TM context bits")
    (is (= (vec f1) (vec f1-again)))
    (is (not= (vec f0) (vec f1))
        "a new tic advances TM context")))

(defn- run-agent [agent n]
  (loop [a agent i 0 out []]
    (if (< i n)
      (let [[a' info] (loop/step! a)]
        (recur a' (inc i) (conj out info)))
      [a out])))

(deftest toy-agent-loop-and-plumbing
  (let [cfg (sc/load-scenario :basic)
        scenario (assoc cfg :seed 7)
        env1 (denv/toy-env scenario)
        {:keys [agent space groups]} (da/make-agent env1 scenario {:seed 7})
        [a1 infos] (run-agent agent 12)
        env2 (denv/toy-env scenario)
        agent2 (-> (da/make-agent env2 scenario {:seed 7}) :agent)]
    (is (= 2 (count groups)))
    (is (every? #(and (vector? (:actions %))
                      (every? (fn [[g x]] (< -1 (long x) (long (:actions g)))) (map vector groups (:actions %))))
                infos))
    (is (every? #(and (contains? % :env-info)
                      (contains? % :probs)
                      (contains? % :focus)
                      (contains? % :phi))
                infos))
    (is (every? #(number? (:reward %)) infos))
    (testing "same seed reproduces the same trajectory on the toy env"
      (let [[_ infos2] (run-agent agent2 12)]
        (is (= (mapv :actions infos) (mapv :actions infos2)))
        (is (= (mapv :reward infos) (mapv :reward infos2)))))
    (testing "attention focus is a subset of current items or fallback"
      (is (vector? (:focus (first infos)))))))

(deftest reward-decomposition-and-need-signs
  (let [cfg (sc/load-scenario :basic)
        states (tu/fixture-states "basic_states.jsonl")
        needs (:needs cfg)
        obs4 (classify/observe (nth states 4) cfg)
        obs5 (classify/observe (nth states 5) cfg (classify/record-observation obs4))
        vals4 (merge {:health 100 :ammo 1} (:need-values obs4))
        vals5 (merge {:health 100 :ammo 1} (:need-values obs5))
        goal-r (goals/goal-reward needs vals4 vals5 1.0)]
    (is (< (double (:aim (goals/drives needs vals4)))
           (double (:aim (goals/drives needs {:aim 0.5 :threat 1 :health 100 :ammo 1})))))
    (is (> (double (goals/goal-reward needs
                                      {:aim 0.5 :threat 1 :health 100 :ammo 1}
                                      {:aim 0.3 :threat 1 :health 100 :ammo 1} 1.0))
           7.9)
        "reducing aim error gives positive goal reward (D before - D after > 0)")
    (is (< (double (goals/goal-reward needs
                                      {:aim 0.3 :threat 1 :health 100 :ammo 1}
                                      {:aim 0.5 :threat 1 :health 100 :ammo 1} 1.0))
           0.0)
        "turning away from the target gives negative goal reward")
    (is (> (double goal-r) 3.9) "kill drops threat drive")
    (testing "env events for the same recorded kill sum to the shaping component"
      (let [er (:event-rewards cfg)
            evs (:events obs5)
            shaping (reduce + 0.0 (for [e [:hit :kill :damage-dealt :damage-taken]]
                                    (if (contains? evs e) (double (get er e 0.0)) 0.0)))]
        (is (= 6.0 shaping))
        (is (pos? (+ shaping goal-r)))))))

(deftest teacher-feedback-and-env-info-pass-through
  (let [info-env (reify env/Env
                   (reset-env [_] {:items {} :features (long-array [1]) :need-values {}})
                   (step-env [_ _]
                     {:observation {:items {} :features (long-array [1]) :need-values {}}
                      :reward 0.0 :done? false
                      :info {:events #{:kill} :raw-reward 0.0}}))
        a0 (loop/make-agent info-env
                            {:groups [{:id :act :actions 2}]
                             :n-inputs 2 :needs []
                             :policy {:eta 0.01 :tau 1.0}
                             :critic {:alpha 0.01 :gamma 0.9}
                             :credit {:w-drive 0.0 :w-env 0.0 :w-feedback 1.0}
                             :seed 3})
        [a1 info1] (loop/step! a0)
        [a2 info2] (loop/step! (loop/reinforce! a1 1.0))]
    (is (= {:events #{:kill} :raw-reward 0.0} (:env-info info1)))
    (is (= 0.0 (double (:reward info1))))
    (is (pos? (double (:reward info2)))
        "teacher feedback valence enters composed reward on the next step")
    (is (= {:events #{:kill} :raw-reward 0.0} (:env-info info2)))))

(deftest robustness-options-pass-through
  (let [scenario (sc/load-scenario :basic)
        e1 (denv/toy-env scenario)
        a1 (:agent (da/make-agent e1 scenario
                                   {:seed 5
                                    :advantage-baseline {:window 101}}))
        e2 (denv/toy-env scenario)
        a2 (:agent (da/make-agent e2 scenario
                                   {:seed 5
                                    :reward-centering {:clip 3.0}}))]
    (is (= 101 (get-in a1 [:policy :advantage-baseline :window])))
    (is (= [] (get-in a1 [:policy :advantage-baseline :history])))
    (is (= 3.0 (get-in a2 [:credit :reward-centering :clip])))
    (let [[a1a _] (loop/step! a1)
          [a1b _] (loop/step! a1a)
          [a2a _] (loop/step! a2)
          [a2b _] (loop/step! a2a)]
      (is (= 2 (count (get-in a1b [:policy :advantage-baseline :history]))))
      (is (number? (get-in a1b [:policy :advantage-baseline :baseline])))
      (is (number? (get-in a1b [:policy :advantage-baseline :last-advantage])))
      (is (= 2 (long (get-in a2b [:credit :reward-centering :samples]))))
      (is (number? (get-in a2b [:credit :reward-centering :loc]))))))

(deftest round2-options-pass-through
  (let [scenario (sc/load-scenario :basic)
        e3 (denv/toy-env (assoc scenario :seed 5))
        a3 (:agent (da/make-agent e3 (assoc scenario :seed 5)
                                   {:seed 5
                                    :critic {:lambda 0.8 :visit-kappa 50}}))
        e4 (denv/toy-env (assoc scenario :seed 5))
        a4 (:agent (da/make-agent e4 (assoc scenario :seed 5)
                                   {:seed 5
                                    :advantage-baseline {:window 101}
                                    :advantage-scale {:rate 0.05 :inner-clip 3.0
                                                      :floor 1.0 :clip 5.0}}))
        e5 (denv/toy-env (assoc scenario :seed 5))
        a5 (:agent (da/make-agent e5
                                   (update (assoc scenario :seed 5) :credit
                                           merge {:channel-normalize true})
                                   {:seed 5}))]
    (is (= 0.8 (double (:lambda (:critic a3)))))
    (is (= 50.0 (double (:visit-kappa (:critic a3)))))
    (is (= 101 (get-in a4 [:policy :advantage-baseline :window])))
    (is (= 5.0 (get-in a4 [:policy :advantage-scale :clip])))
    (is (contains? (:credit a5) :channel-ema))
    (let [[a3a _] (loop/step! (first (loop/step! a3)))
          [a4a _] (loop/step! (first (loop/step! a4)))
          [a5a _] (loop/step! (first (loop/step! a5)))]
      (is (seq (:traces (:critic a3a))))
      (is (some #(pos? (long %)) (:visits (:critic a3a))))
      (is (= 2 (long (get-in a4a [:policy :advantage-scale :samples]))))
      (is (some pos? (vals (:channel-ema (:credit a5a))))))))

(deftest adapter-manual-episode-reset-clears-traces
  (let [scenario (assoc (sc/load-scenario :basic) :seed 11)
        e (denv/toy-env scenario)
        {:keys [agent]} (da/make-agent e scenario
                                       {:seed 11 :tm? false
                                        :critic {:lambda 0.8}})
        [a _] (run-agent agent 3)]
    (is (some seq (vals (:traces (:policy a)))))
    (is (seq (:traces (:critic a))))
    (let [r (run/reset-agent-episode a e)]
      (is (every? empty? (vals (:traces (:policy r)))))
      (is (empty? (:traces (:critic r))))
      (is (contains? (set (get-in r [:obs :events])) :episode-start))
      (is (= 0.0 (double (:feedback r)))))))

(deftest teacher-feedback-applies-terminal-kill-not-next-episode
  (is (= 1.0 (denv/feedback-for {:teacher? true} #{:kill})))
  (is (= 0.0 (denv/feedback-for {:teacher? false} #{:kill})))
  (is (= 0.0 (denv/feedback-for {:teacher? true} #{:hit :shot})))
  (let [ep (atom 0)
        e (reify env/Env
            (reset-env [_]
              (swap! ep inc)
              {:features (long-array [0]) :need-values {}})
            (step-env [_ _]
              (let [events (if (= 1 @ep) #{:kill} #{})
                    fb (denv/feedback-for {:teacher? true} events)]
                (if (= 1 @ep)
                  {:observation {:features (long-array [0]) :need-values {}}
                   :reward 0.0 :done? true :feedback fb
                   :info {:events events :raw-reward 0.0}}
                  {:observation {:features (long-array [1]) :need-values {}}
                   :reward 0.0 :done? false :feedback fb
                   :info {:events events :raw-reward 0.0}}))))
        a0 (loop/make-agent e
                            {:groups [{:id :act :actions 2}]
                             :n-inputs 2 :seed 1
                             :policy {:eta 0.0 :tau 1.0}
                             :critic {:alpha 0.0 :gamma 0.0}
                             :credit {:w-drive 0.0 :w-env 0.0 :w-feedback 1.0
                                      :scale-floor 1.0}})
        [a1 i1] (loop/step! a0)
        [a2 i2] (loop/step! a1)]
    (is (= 1.0 (double (:reward i1)))
        "terminal kill feedback credits the kill transition")
    (is (= 0.0 (double (:reward i2)))
        "episode 2 is not credited by the previous terminal kill")
    (is (= 0.0 (double (:feedback a1))))
    (is (= 0.0 (double (:feedback a2))))))

(defn- tm-bits [space phi]
  (let [{:keys [offset width]} (get-in space [:blocks :tm])]
    (set (filter #(and (>= (long %) (long offset))
                       (< (long %) (+ (long offset) (long width))))
                 phi))))

(deftest context-sdr-includes-quantized-target-bearings
  (let [base (classify/observe (first (tu/fixture-states "basic_states.jsonl"))
                               (sc/load-scenario :basic))
        vary (fn [k v] (assoc-in base [:targets k] v))
        c0 (vec (da/context-sdr base))
        ce (vec (da/context-sdr (vary :enemy-bearing 0.8)))
        ch (vec (da/context-sdr (assoc-in base [:targets :health-bearing] -0.8)))
        ca (vec (da/context-sdr (assoc-in base [:targets :ammo-bearing] 0.8)))
        space (da/make-space)
        tm-features (fn [obs]
                      (let [ff (da/make-feature-fn space true)
                            a {:attention nil :needs [] :values {} :policy nil}]
                        (tm-bits space (ff a obs nil))))
        base-b (vary :enemy-bearing -0.8)
        enemy-b (vary :enemy-bearing 0.8)
        health-b (assoc-in base-b [:targets :health-bearing] -0.8)
        ammo-b (assoc-in base-b [:targets :ammo-bearing] 0.8)]
    (is (not= c0 ce))
    (is (not= c0 ch))
    (is (not= c0 ca))
    (is (not= (tm-features base-b) (tm-features enemy-b)))
    (is (not= (tm-features base-b) (tm-features health-b)))
    (is (not= (tm-features base-b) (tm-features ammo-b)))
    (is (= 627 (:n space)))))

(deftest doom-toy-checkpoint-mid-episode
  (let [scenario (assoc (sc/load-scenario :basic) :seed 11)
        env1 (denv/toy-env scenario)
        {:keys [agent space]} (da/make-agent env1 scenario {:seed 11 :tm? false})
        [a1 infos1] (run-agent agent 4)
        actions1 (mapv :actions infos1)
        saved-edn (state/state->edn (state/agent-state a1))
        [orig-after orig-log] (run-agent a1 8)
        env2 (denv/toy-env scenario)
        _ (doseq [act actions1] (env/step-env env2 act))
        fresh-ff (da/make-feature-fn space false)
        a2 (state/load-agent (state/edn->state saved-edn) env2 fresh-ff)
        [restored-after restored-log] (run-agent a2 8)]
    (is (= (mapv :actions orig-log) (mapv :actions restored-log)))
    (is (= (mapv :reward orig-log) (mapv :reward restored-log)))
    (is (= (mapv :focus orig-log) (mapv :focus restored-log)))
    (is (= (vec (:phi (first orig-log))) (vec (:phi (first restored-log)))))))

(defn- percentile [xs p]
  (let [sorted (sort xs)
        n (count sorted)
        i (max 0 (min (dec n) (long (Math/floor (* (double p) (dec n))))))]
    (double (nth sorted i))))

(deftest full-width-decision-latency-budget
  (let [scenario (assoc (sc/load-scenario :defend_the_center) :seed 3)
        env1 (denv/toy-env scenario)
        {:keys [agent space]} (da/make-agent env1 scenario {:seed 3})
        _ (is (= 627 (:n space)))
        agent (loop [a agent i 0]
                (if (< i 20) (recur (first (loop/step! a)) (inc i)) a))
        n 300
        times (loop [a agent i 0 acc []]
                (if (< i n)
                  (let [t0 (System/nanoTime)
                        [a' _] (loop/step! a)
                        ms (/ (double (- (System/nanoTime) t0)) 1e6)]
                    (recur a' (inc i) (conj acc ms)))
                  acc))
        med (percentile times 0.5)
        p99 (percentile times 0.99)]
    (println (format "full-width decision latency median %.3f ms p99 %.3f ms"
                     (double med) (double p99)))
    ;; wall-clock budgets are load-sensitive; keep the measurement visible but
    ;; gate the hard assertion under HOLON_PERF_ASSERT=1 for CI parallelism.
    (when (= "1" (System/getenv "HOLON_PERF_ASSERT"))
      (is (<= med 2.0) (str "median decision latency " med " ms > 2 ms budget"))
      (is (<= p99 5.0) (str "p99 decision latency " p99 " ms > 5 ms budget")))))
