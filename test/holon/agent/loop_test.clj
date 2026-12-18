(ns holon.agent.loop-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.env :as env]
            [holon.agent.loop :as loop]
            [holon.agent.policy :as policy]))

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
               :n-inputs 1 :seed 11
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
