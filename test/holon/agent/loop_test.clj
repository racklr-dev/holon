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
