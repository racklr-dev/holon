(ns holon.agent.loop-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.env :as env]
            [holon.agent.loop :as loop]
            [holon.agent.policy :as policy]
            [holon.agent.state :as state]
            [holon.agent.value :as value]))

(defn- seq-reward-env [rewards]
  (let [i (atom 0)]
    (reify env/Env
      (reset-env [_]
        (reset! i 0)
        {:features (long-array [0]) :need-values {}})
      (step-env [_ _]
        (let [k (long @i)
              r (double (nth rewards k 0.0))]
          (swap! i inc)
          {:observation {:features (long-array [0]) :need-values {}}
           :reward r :done? false})))))

(defn- diag-opts []
  {:groups [{:id :act :actions 2}]
   :n-inputs 1 :seed 1 :needs []
   :policy {:eta 0.1 :lambda 0.8 :gamma 0.95 :tau 1.0}
   :critic {:alpha 0.1 :gamma 0.5}
   :credit {:scale-rate 0.05 :scale-floor 1.0}})

(defn- approx? [a b]
  (< (Math/abs (- (double a) (double b))) 1e-9))

(deftest per-decision-diagnostics-values-and-bit-identity
  (let [a0 (loop/make-agent (seq-reward-env [2.0 -1.0]) (diag-opts))
        [a1 i1] (loop/step! a0)
        [a2 i2] (loop/step! a1)]
    (testing "critic values/TD/advantage and credit state are consistent"
      (is (approx? (:v-s i1) 0.0))
      (is (approx? (:v-s2 i1) 0.0))
      (is (approx? (:delta i1) 2.0))
      (is (approx? (:advantage i1) 2.0))
      (is (approx? (:v-s i2) 0.2))
      (is (approx? (:v-s2 i2) 0.2))
      (is (approx? (:delta i2) -1.1))
      (is (approx? (:advantage i2) -1.1))
      (is (approx? (get-in i2 [:credit-state :raw]) -1.0))
      (is (approx? (get-in i2 [:credit-state :ema]) 0.145))
      (is (approx? (get-in i2 [:credit-state :scale]) 1.0))
      (is (not (contains? (:credit-state i2) :loc)))
      (is (not (contains? (:credit-state i2) :dev)))
      (is (approx? (get-in a2 [:critic :weights 0]) 0.09)
          "critic updated from the TD error")
      (let [gs (get-in i2 [:group-stats :act])]
        (is (pos? (double (:trace-norm gs))))
        (is (approx? (:update-norm gs)
                     (* 0.1 (Math/abs -1.1) (double (:trace-norm gs)))))))
    (testing "info-only: state/learning bit-identical with and without keys"
      (let [run (fn [diag?]
                  (loop [a (loop/make-agent (seq-reward-env [2.0 -1.0 0.5 -0.5])
                                            (diag-opts))
                         i 0 infos []]
                    (if (< i 4)
                      (let [[a' info] (loop/step! a diag?)]
                        (recur a' (inc i) (conj infos info)))
                      [a infos])))
            [a-on infos-on] (run true)
            [a-off infos-off] (run false)]
        (is (every? #(contains? % :delta) infos-on))
        (is (every? #(not (contains? % :delta)) infos-off))
        (is (every? #(not (contains? % :credit-state)) infos-off))
        (is (= (mapv :actions infos-on) (mapv :actions infos-off)))
        (is (= (mapv :reward infos-on) (mapv :reward infos-off)))
        (is (= (state/encode (dissoc a-on :env))
               (state/encode (dissoc a-off :env))))))
    (testing "R2 credit-state exposes loc/dev; R1 advantage equals delta - baseline"
      (let [a-r2 (loop/make-agent (seq-reward-env [2.0 -1.0])
                                  (assoc-in (diag-opts) [:credit :reward-centering]
                                            {:clip 3.0}))
            [_ _] (loop/step! a-r2)
            [a2r i2r] (loop/step! (first (loop/step! a-r2)))]
        (is (number? (get-in i2r [:credit-state :loc])))
        (is (number? (get-in i2r [:credit-state :dev]))))
      (let [a-r1 (loop/make-agent (seq-reward-env [2.0 -1.0])
                                  (assoc (diag-opts) :advantage-baseline
                                         {:window 101}))
            [ar1 ir1] (loop/step! a-r1)
            [ar2 ir2] (loop/step! ar1)
            baseline (get-in ar2 [:policy :advantage-baseline :baseline])]
        (is (approx? (:advantage ir1) 0.0) "warm-start advantage 0")
        (is (approx? (:advantage ir2) (- (double (:delta ir2)) (double baseline))))))))

(defn- item-env []
  (reify env/Env
    (reset-env [_]
      {:items {:x {:code (long-array [1]) :salience 1.0 :novelty 1.0}}
       :features (long-array [1])
       :need-values {}})
    (step-env [_ action]
      {:observation {:items {:x {:code (long-array [1]) :salience 1.0 :novelty 1.0}}
                     :features (long-array [1])
                     :need-values {}}
       :reward (if (= 0 (first action)) 1.0 -1.0)
       :done? false})))

(deftest default-attention-config-keeps-focus-and-features
  (let [a (loop/make-agent (item-env)
                           {:groups [{:id :act :actions 2}]
                            :n-inputs 8 :seed 3
                            :attention {} :policy {:eta 0.05 :tau 1.0}
                            :critic {:gamma 0.0}})
        [a' info] (loop/step! a)]
    (is (seq (:focus info)) "attention with default config does not forget every new item")
    (is (pos? (alength ^longs (:phi info)))
        "empty focus falls through to a non-empty feature vector")
    (is (contains? (:items (:attention a')) :x))
    (is (>= (double (get-in a' [:attention :items :x :lti]))
            (double (get-in a' [:attention :lti-floor]))))))

(defn- bandit-env []
  (reify env/Env
    (reset-env [_] {:features (long-array [0]) :need-values {}})
    (step-env [_ action]
      {:observation {:features (long-array [0]) :need-values {}}
       :reward (if (= 0 (first action)) 1.0 -1.0)
       :done? false})))

(deftest modulators-option-changes-behavior-and-state-updates
  (let [mk (fn [mods]
             (loop/make-agent
              (bandit-env)
              {:groups [{:id :act :actions 2}]
               :n-inputs 1 :seed 2
               :policy {:eta 0.1 :lambda 0.5 :gamma 0.95 :tau 1.0}
               :critic {:gamma 0.0 :alpha 0.1}
               :modulators mods}))
        run-steps (fn [a n]
                    (reduce (fn [[a infos] _]
                              (let [[a' i] (loop/step! a)]
                                [a' (conj infos i)]))
                            [a []] (range n)))
        a-low (mk {:emo_resolution 0.2 :emo_competence 0.05
                   :emo_selection_threshold 0.0})
        a-high (mk {:emo_resolution 1.0 :emo_competence 0.95
                    :emo_selection_threshold 0.9})
        [a1 i1] (run-steps a-low 8)
        [a2 i2] (run-steps a-high 8)]
    (is (not= (:tau (first i1)) (:tau (first i2)))
        "modulator resolution changes policy temperature")
    (is (not= (:eta (first i1)) (:eta (first i2)))
        "modulator competence changes policy learning rate")
    (is (not= (mapv :actions i1) (mapv :actions i2))
        "different modulator settings lead to different action trajectories")
    (is (not= (vec (:mods (first i1))) (vec (:mods (first i2))))
        "modulator state is part of the loop state")
    (is (not= (:mods (first i1)) (:mods (first i2)))
        "modulator state after the first step differs between override settings")
    (is (= (:mods a1) (:mods (peek i1)))
        "updated modulators are stored in loop state")
    (is (not= (mapv vec (map #(vec (:weights %)) (:groups (:policy a1))))
              (mapv vec (map #(vec (:weights %)) (:groups (:policy a2)))))
        "modulated learning rates change learned policy weights")
    (testing "modulator state steps even without overrides"
      (let [a0 (loop/make-agent (bandit-env)
                                {:groups [{:id :act :actions 2}]
                                 :n-inputs 1 :seed 1})
            [a' info] (loop/step! a0)]
        (is (pos? (double (:base_age (:mods a'))))
            "modulators/step is called each loop step")
        (is (map? (:mods info)))))))

(deftest step-info-carries-env-info-and-action-probs
  (let [info-env (reify env/Env
                   (reset-env [_] {:features (long-array [0]) :need-values {}})
                   (step-env [_ _]
                     {:observation {:features (long-array [0]) :need-values {}}
                      :reward 0.0 :done? false
                      :info {:events #{:kill} :raw-reward -4.0}}))
        a (loop/make-agent info-env
                           {:groups [{:id :act :actions 3}]
                            :n-inputs 1 :seed 5
                            :critic {:gamma 0.0 :alpha 0.1}})
        [_ info] (loop/step! a)
        probs (:probs info)]
    (is (= {:events #{:kill} :raw-reward -4.0} (:env-info info))
        "environment info map is passed through untouched for adapters")
    (is (= 1 (count probs)))
    (is (= 3 (alength ^doubles (first probs))))
    (let [p ^doubles (first probs)]
      (is (< (Math/abs (- 1.0 (+ (aget p 0) (aget p 1) (aget p 2)))) 1e-6)
          "probabilities sum to one"))))

(defn- episode-reset-env
  "Two episodes: episode 1 starts at feature 0 and terminates on its first
  step; episode 2 starts at feature 1 and continues."
  [step-fn]
  (let [ep (atom 0)]
    (reify env/Env
      (reset-env [_]
        (swap! ep inc)
        {:features (long-array [(if (= 1 @ep) 0 1)]) :need-values {}})
      (step-env [_ action] (step-fn @ep action)))))

(defn- weights-of ^doubles [agent]
  (:weights (first (:groups (:policy agent)))))

(deftest eligibility-traces-clear-at-episode-boundary
  (let [e (episode-reset-env
           (fn [ep _]
             (if (= ep 1)
               {:observation {:features (long-array [0]) :need-values {}}
                :reward 1.0 :done? true}
               {:observation {:features (long-array [1]) :need-values {}}
                :reward 1.0 :done? false})))
        a0 (loop/make-agent e
                            {:groups [{:id :act :actions 2}]
                             :n-inputs 2 :seed 1
                             :policy {:eta 1.0 :lambda 1.0 :gamma 1.0 :tau 1.0}
                             :critic {:alpha 0.0 :gamma 0.0}
                             :credit {:w-drive 0.0 :w-env 1.0 :w-feedback 0.0
                                      :scale-floor 1.0}})
        [a1 i1] (loop/step! a0)]
    (is (= 1.0 (double (:reward i1))))
    (is (every? empty? (vals (:traces (:policy a1))))
        "terminal step clears all eligibility traces before episode 2")
    (let [w ^doubles (weights-of a1)
          ;; group layout is action-major: action0 {f0,f1}, action1 {f0,f1}.
          f0-before [(aget w 0) (aget w 2)]
          f1-before [(aget w 1) (aget w 3)]]
      (is (some #(not (zero? (double %))) f0-before)
          "terminal reward learned feature 0")
      (let [[a2 _] (loop/step! a1)
            w2 ^doubles (weights-of a2)]
        (is (= f0-before [(aget w2 0) (aget w2 2)])
            "episode 2 reward does not change feature 0 weight")
        (is (not= f1-before [(aget w2 1) (aget w2 3)])
            "episode 2 updates feature 1 on the new episode's trace")))))

(deftest clear-traces-helper-keeps-weights-and-step
  (let [p (policy/make-policy [{:id :act :actions 2}] 2
                           {:eta 1.0 :lambda 1.0 :gamma 1.0 :tau 0.0})
        [p1 _] (policy/act! p (long-array [0]) nil)
        w-before (vec (:weights (first (:groups p1))))
        p2 (policy/clear-traces p1)]
    (is (= 1 (long (:step p2))))
    (is (= w-before (vec (:weights (first (:groups p2))))))
    (is (every? empty? (vals (:traces p2))))))

(deftest env-feedback-applies-to-same-transition
  (let [n (atom 0)
        e (reify env/Env
            (reset-env [_] {:features (long-array [0]) :need-values {}})
            (step-env [_ _]
              (swap! n inc)
              {:observation {:features (long-array [0]) :need-values {}}
               :reward 0.0 :done? false
               :feedback (if (= 1 @n) 1.0 0.0)}))
        a0 (loop/make-agent e
                            {:groups [{:id :act :actions 2}]
                             :n-inputs 1 :seed 1
                             :policy {:eta 0.0 :tau 1.0}
                             :critic {:alpha 0.0 :gamma 0.0}
                             :credit {:w-drive 0.0 :w-env 0.0 :w-feedback 1.0
                                      :scale-floor 1.0}})
        [a1 i1] (loop/step! a0)
        [_ i2] (loop/step! a1)]
    (is (= 1.0 (double (:reward i1)))
        "env feedback (with pending feedback) enters the same transition credit")
    (is (= 0.0 (double (:feedback a1))))
    (is (= 0.0 (double (:reward i2)))
        "env feedback does not carry to the next transition")))

(deftest terminal-env-feedback-does-not-carry-to-next-episode
  (let [e (episode-reset-env
           (fn [ep _]
             (if (= ep 1)
               {:observation {:features (long-array [0]) :need-values {}}
                :reward 0.0 :done? true :feedback 1.0}
               {:observation {:features (long-array [1]) :need-values {}}
                :reward 0.0 :done? false :feedback 0.0})))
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
        "terminal-step env feedback credits the terminal transition")
    (is (= 0.0 (double (:feedback a1))))
    (is (= 0.0 (double (:reward i2)))
        "episode 2 starts with zero feedback")
    (is (= 0.0 (double (:feedback a2))))))

(deftest reinforce-still-injects-next-step-feedback
  (let [a0 (loop/make-agent (bandit-env)
                            {:groups [{:id :act :actions 2}]
                             :n-inputs 1 :seed 1
                             :policy {:eta 0.0 :tau 1.0}
                             :critic {:alpha 0.0 :gamma 0.0}
                             :credit {:w-drive 0.0 :w-env 0.0 :w-feedback 1.0
                                      :scale-floor 1.0}})
        [a1 i1] (loop/step! (loop/reinforce! a0 1.0))
        [_ i2] (loop/step! a1)]
    (is (= 1.0 (double (:reward i1))))
    (is (= 0.0 (double (:reward i2))))))

(deftest tau-schedule-loop-diagnostics-and-policy-retention
  (let [opts (assoc-in (diag-opts) [:policy :tau-schedule]
                       {:start 1.0 :end 0.4 :decisions 10})
        a0 (loop/make-agent (seq-reward-env [2.0 -1.0 0.5 -0.5]) opts)
        [a1 i1] (loop/step! a0)
        [a2 i2] (loop/step! a1)
        [a12 i12] (nth (iterate (fn [[a _]] (loop/step! a)) [a2 nil]) 9)]
    (is (approx? (:tau i1) 1.0))
    (is (approx? (:tau i2) 0.94))
    (is (contains? (:policy a2) :tau-schedule))
    (is (approx? (:tau i12) 0.4))
    (is (contains? (:policy a12) :tau-schedule))
    (is (approx? (policy/effective-tau (:policy a12) (inc (long (:step (:policy a12)))))
                 0.4))))

(defn- terminal-credit-env []
  (let [ep (atom 0)
        obs (fn [id code]
              {:items {id {:code (long-array [code]) :salience 0.0
                           :novelty 1.0}}
               :features (long-array [code]) :need-values {:energy 0.0}})]
    (reify env/Env
      (reset-env [_]
        (swap! ep inc)
        (if (= 1 @ep) (obs :x 0) (obs :y 1)))
      (step-env [_ _]
        (if (= 1 @ep)
          {:observation (assoc (obs :x 0) :need-values {:energy 0.8})
           :reward 2.0 :done? true}
          {:observation (obs :y 1) :reward 0.0 :done? false})))))

(deftest terminal-reward-credits-attention-without-episode-leak
  (let [need {:id :energy :setpoint 1.0 :range [0.5 1.5]
              :weight 1.0 :exponent 1.0 :floor -1.0}
        opts {:groups [{:id :act :actions 2}]
              :n-inputs 4 :seed 1 :needs [need]
              :attention {:budget 1 :fund 10.0 :sti 0.0 :wage-rate 0.5
                          :salience-rate 0.1 :assoc-rate 0.1 :bottom-up-rate 0.0
                          :rent-rate 0.0 :diffusion-rate 0.0 :lti-decay 0.0
                          :hebbian-rate 0.0 :lti-floor 0.0 :salience-decay 0.0}
              :policy {:eta 0.0 :lambda 0.8 :gamma 0.95 :tau 1.0}
              :critic {:alpha 0.0 :gamma 0.0}
              :credit {:w-drive 0.0 :w-env 1.0 :w-feedback 0.0
                       :scale-rate 0.0 :scale-floor 1.0}}
        a0 (loop/make-agent (terminal-credit-env) opts)
        [a1 i1] (loop/step! a0)]
    (is (:done? i1))
    (is (= 2.0 (double (:reward i1))))
    (is (= [:x] (vec (:focus i1))))
    (is (pos? (double (get-in a1 [:attention :items :x :salience])))
        "terminal reward learns salience for the terminal focus")
    (is (pos? (double (get-in a1 [:attention :items :x :learned-salience])))
        "terminal reward updates learned salience")
    (is (pos? (double (get-in a1 [:attention :assoc [:x :energy]])))
        "terminal outcome goals associate with the terminal focus")
    (is (> (double (get-in a1 [:attention :items :x :sti])) 5.0)
        "terminal reward pays wages to the terminal focus")
    (is (= 0.0 (double (:last-reward a1))))
    (is (= {} (:last-outcome-goals a1)))
    (let [sal-x (double (get-in a1 [:attention :items :x :salience]))
          assoc-x (double (get-in a1 [:attention :assoc [:x :energy]]))
          [a2 i2] (loop/step! a1)]
      (is (= 0.0 (double (:reward i2))))
      (is (zero? (double (get-in a2 [:attention :items :y :learned-salience])))
          "episode 2 item gets no terminal salience credit from episode 1")
      (is (zero? (double (get-in a2 [:attention :assoc [:y :energy]] 0.0)))
          "episode 2 item gets no terminal goal-association leak")
      (is (approx? (* 0.99 sal-x)
                   (double (get-in a2 [:attention :items :x :salience])))
          "terminal focus is not credited a second time in episode 2; learned salience only decays")
      (is (approx? (* 0.99 assoc-x)
                   (double (get-in a2 [:attention :assoc [:x :energy]])))))))

(defn- focus-switch-env []
  (reify env/Env
    (reset-env [_]
      {:items {:a {:code (long-array [0]) :salience 0.01 :novelty 1.0}}
       :features (long-array [0]) :need-values {}})
    (step-env [_ _]
      {:observation {:items {:b {:code (long-array [2]) :salience 1.0
                                 :novelty 1.0}}
                     :features (long-array [2]) :need-values {}}
       :reward 0.0 :done? false})))

(deftest phi2-bootstrap-uses-next-step-focus-and-phi
  (let [opts {:groups [{:id :act :actions 2}]
              :n-inputs 4 :seed 1
              :attention {:budget 1 :fund 100.0 :sti 0.0
                          :bottom-up-rate 1.0 :rent-rate 0.0
                          :diffusion-rate 0.0 :lti-decay 0.0
                          :hebbian-rate 0.0 :lti-floor 0.0
                          :salience-decay 0.0}
              :policy {:eta 0.0 :lambda 0.8 :gamma 0.95 :tau 1.0}
              :critic {:alpha 0.0 :gamma 0.5}}
        a0 (loop/make-agent (focus-switch-env) opts)
        w ^doubles (get-in a0 [:critic :weights])]
    (aset w 2 1.0)
    (let [[a1 i1] (loop/step! a0)
          [a2 i2] (loop/step! a1)]
      (is (= [:a] (vec (:focus i1))))
      (is (= [2] (vec (:phi i2))) "next step encodes the next focus :b")
      (is (approx? 1.0 (:v-s2 i1))
          "phi2 uses the next-state focus/features, not the current focus")
      (is (approx? (:v-s2 i1) (:v-s i2))
          "V(s') at step t matches V(s) at step t+1 with frozen critic weights")
      (is (approx? (:v-s2 i1) (value/estimate (:critic a1) (:phi i2)))))))

(defn- focus-subset-env []
  (reify env/Env
    (reset-env [_]
      {:items {:a {:code (long-array [0]) :salience 0.01 :novelty 1.0}}
       :features (long-array [0]) :need-values {}})
    (step-env [_ _]
      {:observation {:items {:b {:code (long-array [2]) :salience 1.0
                                 :novelty 1.0}
                             :c {:code (long-array [3]) :salience 0.05
                                 :novelty 1.0}}
                     :features (long-array [2 3]) :need-values {}}
       :reward 0.0 :done? false})))

(deftest phi2-bootstrap-encodes-attention-focus-subset
  (let [opts {:groups [{:id :act :actions 2}]
              :n-inputs 4 :seed 1
              :attention {:budget 1 :fund 100.0 :sti 0.0
                          :bottom-up-rate 1.0 :rent-rate 0.0
                          :diffusion-rate 0.0 :lti-decay 0.0
                          :hebbian-rate 0.0 :lti-floor 0.0
                          :salience-decay 0.0}
              :policy {:eta 0.0 :lambda 0.8 :gamma 0.95 :tau 1.0}
              :critic {:alpha 0.0 :gamma 0.5}}
        a0 (loop/make-agent (focus-subset-env) opts)
        w ^doubles (get-in a0 [:critic :weights])]
    (aset w 2 1.0)
    (aset w 3 5.0)
    (let [[a1 i1] (loop/step! a0)
          [_a2 i2] (loop/step! a1)]
      (is (= [:a] (vec (:focus i1))))
      (is (= [2] (vec (:phi i2))) "next step encodes only focused :b, not :c")
      (is (approx? 1.0 (:v-s2 i1))
          "phi2 encodes only the attention focus subset, not all next obs items")
      (is (approx? (:v-s2 i1) (:v-s i2))))))

(deftest encode-phi-validates-dedups-sorts-and-bounds-feature-indices
  (let [agent {:n-inputs 4}
        phi (fn [a obs] (vec (loop/encode-phi a obs nil)))]
    (is (= [0 2]
           (phi (assoc agent :feature-fn (fn [_ _] [2 0 2])) {}))
        "feature-fn indices are sorted and deduplicated")
    (is (= [0 1 3]
           (phi (assoc agent :feature-fn (fn [_ _] (long-array [3 1 3 0]))) {})))
    (is (= [] (phi (assoc agent :feature-fn (fn [_ _] [])) {}))
        "empty features are allowed")
    (is (= [1 2] (phi agent {:items {} :features (long-array [2 1 2])})))
    (is (= [] (phi agent {:items {} :features (long-array [])})))
    (is (= [1 3]
           (vec (loop/encode-phi (assoc agent :attention {})
                                 {:items {:x {:code (long-array [3 1 3])}}}
                                 [:x]))))
    (is (thrown? clojure.lang.ExceptionInfo
                 (loop/encode-phi (assoc agent :feature-fn (fn [_ _] [-1])) {} nil)))
    (is (thrown? clojure.lang.ExceptionInfo
                 (loop/encode-phi (assoc agent :feature-fn (fn [_ _] [4])) {} nil)))
    (is (thrown? clojure.lang.ExceptionInfo
                 (loop/encode-phi (assoc agent :feature-fn (fn [_ _] [0 4])) {} nil)))
    (is (thrown? clojure.lang.ExceptionInfo
                 (loop/encode-phi (assoc agent :feature-fn (fn [_ _] [1.5])) {} nil)))
    (is (thrown? clojure.lang.ExceptionInfo
                 (loop/encode-phi agent {:items {} :features (long-array [-1])} nil)))
    (is (thrown? clojure.lang.ExceptionInfo
                 (loop/encode-phi agent {:items {} :features (long-array [4])} nil)))
    (is (thrown? clojure.lang.ExceptionInfo
                 (loop/encode-phi (assoc agent :attention {})
                                  {:items {:x {:code (long-array [4])}}}
                                  [:x])))))

(deftest custom-feature-fn-receives-cycle-focus
  (let [seen (atom [])
        ffn (fn [agent obs focus]
              (swap! seen conj [(:attention agent) obs focus])
              (mapcat (fn [id] (get-in obs [:items id :code] [])) focus))
        env-inst (reify env/Env
                   (reset-env [_]
                     {:items {:a {:code (long-array [0]) :salience 0.2 :novelty 1.0}
                              :b {:code (long-array [1]) :salience 1.0 :novelty 1.0}}
                      :features (long-array [0 1]) :need-values {}})
                   (step-env [_ _]
                     {:observation {:items {:a {:code (long-array [0]) :salience 0.2 :novelty 1.0}
                                            :b {:code (long-array [1]) :salience 1.0 :novelty 1.0}}
                                    :features (long-array [0 1]) :need-values {}}
                      :reward 0.0 :done? false}))
        a0 (loop/make-agent env-inst
                            {:groups [{:id :act :actions 2}]
                             :n-inputs 2 :seed 1
                             :attention {:budget 1 :fund 10.0 :sti 0.0
                                         :bottom-up-rate 1.0 :rent-rate 0.0
                                         :diffusion-rate 0.0 :hebbian-rate 0.0
                                         :lti-floor 0.0}
                             :policy {:eta 0.0 :tau 1.0}
                             :critic {:alpha 0.0 :gamma 0.0}
                             :feature-fn ffn})
        [_ i1] (loop/step! a0)]
    (is (seq @seen) "3-arity custom feature-fn receives agent, obs and focus")
    (is (= [:b] (vec (:focus i1))))
    (is (= [:b] (vec (last (last @seen))))
        "focus argument matches the cycle focus")
    (is (= [1] (vec (:phi i1)))
        "custom feature-fn can encode only the focused item")
    (let [legacy (atom nil)
          a2 (loop/encode-phi
              (assoc a0 :feature-fn (fn [agent obs]
                                      (reset! legacy [(:focus agent) obs])
                                      [0]))
              {:items {} :features (long-array [0])} [:a])]
      (is (= [0] (vec a2)))
      (is (= [:a] (vec (first @legacy)))
          "2-arity legacy feature-fn still receives focus via agent map"))))

(deftest partial-observation-values-after-uses-values-before
  (let [env-inst (reify env/Env
                   (reset-env [_]
                     {:features (long-array [0])
                      :need-values {:health 70.0 :ammo 10.0}})
                   (step-env [_ _]
                     {:observation {:features (long-array [0])
                                    :need-values {:ammo 9.0}}
                      :reward 0.0 :done? false}))
        need-h {:id :health :setpoint 100.0 :range [70.0 100.0]
                :weight 1.0 :exponent 1.0 :floor nil}
        need-a {:id :ammo :setpoint 10.0 :range [5.0 10.0]
                :weight 1.0 :exponent 1.0 :floor nil :satiation? true}
        a0 (loop/make-agent env-inst
                            {:groups [{:id :act :actions 2}]
                             :n-inputs 1 :seed 1
                             :needs [need-h need-a]
                             :policy {:eta 0.0 :tau 1.0}
                             :critic {:alpha 0.0 :gamma 0.0}})
        a0' (assoc a0 :obs (assoc-in (:obs a0) [:need-values :health] 90.0))
        [a1 _] (loop/step! a0')]
    (is (= 90.0 (get-in a1 [:values :health]))
        "partial next observation preserves updated values-before")
    (is (= 9.0 (get-in a1 [:values :ammo])))))

(deftest terminal-attention-clears-prev-focus-and-observed-salience
  (let [ep (atom 0)
        obs (fn [sal code]
              {:items {:x {:code (long-array [code]) :salience sal :novelty 1.0}}
               :features (long-array [code]) :need-values {}})
        env-inst (reify env/Env
                   (reset-env [_]
                     (swap! ep inc)
                     (if (= 1 @ep) (obs 1.0 0) (obs 0.0 1)))
                   (step-env [_ _]
                     {:observation (obs 1.0 0)
                      :reward 0.0 :done? true}))
        ;; Episode 1 starts at reset obs, then terminates with reward 0 and a
        ;; high-salience terminal observation; reset clears transient attention.
        a0 (loop/make-agent env-inst
                            {:groups [{:id :act :actions 2}]
                             :n-inputs 2 :seed 1
                             :attention {:budget 1 :fund 10.0 :sti 0.0
                                         :salience-rate 0.1 :bottom-up-rate 0.0
                                         :rent-rate 0.0 :diffusion-rate 0.0
                                         :hebbian-rate 0.0 :lti-floor 0.0
                                         :salience-decay 0.5}
                             :policy {:eta 0.0 :tau 1.0}
                             :critic {:alpha 0.0 :gamma 0.0}})
        [a1 i1] (loop/step! a0)]
      (is (:done? i1))
      (is (empty? (:prev-focus (:attention a1)))
          "episode reset clears pending reward focus")
      (is (approx? 0.0 (get-in a1 [:attention :items :x :observed-salience]))
          "episode reset clears transient observed salience")
      (is (approx? (get-in a1 [:attention :items :x :learned-salience])
                   (get-in a1 [:attention :items :x :salience])))))

(deftest outcome-goals-use-per-need-drive-deltas
  (let [env-inst (reify env/Env
                   (reset-env [_]
                     {:items {:x {:code (long-array [0]) :salience 1.0 :novelty 1.0}}
                      :features (long-array [0])
                      :need-values {:energy 0.8 :other 0.9}})
                   (step-env [_ _]
                     {:observation
                      {:items {:x {:code (long-array [0]) :salience 1.0 :novelty 1.0}}
                       :features (long-array [0])
                       :need-values {:energy 0.3 :other 0.9}}
                      :reward 5.0 :done? false}))
        energy {:id :energy :setpoint 1.0 :range [0.5 1.0]
                :weight 1.0 :exponent 1.0 :floor nil}
        other {:id :other :setpoint 1.0 :range [0.5 1.0]
               :weight 1.0 :exponent 1.0 :floor nil}
        a0 (loop/make-agent env-inst
                            {:groups [{:id :act :actions 2}]
                             :n-inputs 1 :seed 1
                             :needs [energy other]
                             :attention {:budget 1 :fund 10.0 :sti 0.0
                                         :assoc-rate 0.1 :salience-rate 0.1
                                         :wage-rate 0.1 :bottom-up-rate 0.0
                                         :rent-rate 0.0 :diffusion-rate 0.0
                                         :hebbian-rate 0.0 :lti-floor 0.0}
                             :policy {:eta 0.0 :tau 1.0}
                             :critic {:alpha 0.0 :gamma 0.0}})
        [a1 _i1] (loop/step! a0)
        [a2 _i2] (loop/step! a1)]
    ;; energy drive rises from 0 to 0.2; delta = before - after = -0.2.
    (is (approx? -0.2 (get-in a1 [:last-outcome-goals :energy])))
    (is (approx? 0.0 (get-in a1 [:last-outcome-goals :other])))
    (is (approx? 0.02 (get-in a2 [:attention :assoc [:x :energy]]))
        "negative drive delta still strengthens goal association by magnitude")
    (is (not= 5.0 (get-in a1 [:last-outcome-goals :other]))
        "outcome-goals are not a scalar reward broadcast")))

(deftest duplicate-feature-indices-deduped-before-native-policy-updates
  (let [mk (fn [ffn]
             (loop/make-agent
              (bandit-env)
              {:groups [{:id :act :actions 2}]
               :n-inputs 4 :seed 3
               :policy {:eta 0.1 :lambda 0.8 :gamma 0.95 :tau 1.0}
               :critic {:alpha 0.0 :gamma 0.0}
               :credit {:w-drive 0.0 :w-env 1.0 :w-feedback 0.0
                        :scale-rate 0.0 :scale-floor 1.0}
               :feature-fn ffn}))
        run (fn [a n]
              (reduce (fn [a _] (first (loop/step! a))) a (range n)))
        a-dup (run (mk (fn [_ _] (long-array [2 0 2]))) 6)
        a-uniq (run (mk (fn [_ _] (long-array [0 2]))) 6)]
    (is (= (mapv #(vec (:weights %)) (:groups (:policy a-dup)))
           (mapv #(vec (:weights %)) (:groups (:policy a-uniq))))
        "duplicate feature indices do not double trace/weight updates")
    (is (= (state/encode (:traces (:policy a-dup)))
           (state/encode (:traces (:policy a-uniq)))))
    (is (thrown? clojure.lang.ExceptionInfo
                 (loop/step! (mk (fn [_ _] [-1])))))
    (is (thrown? clojure.lang.ExceptionInfo
                 (loop/step! (mk (fn [_ _] [4])))))
    (let [a0 (mk (fn [_ _] []))
          [a1 i1] (loop/step! a0)]
      (is (zero? (alength ^longs (:phi i1)))
          "empty feature vector runs through the native kernels safely")
      (is (every? zero? (vec (:weights (first (:groups (:policy a1))))))))))
