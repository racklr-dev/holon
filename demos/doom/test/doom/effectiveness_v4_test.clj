(ns doom.effectiveness-v4-test
  (:require [clojure.test :refer [deftest is testing]]
            [doom.actions :as actions]
            [doom.agent :as agent]
            [doom.baselines :as baselines]
            [doom.effectiveness-v4 :as v4]
            [doom.env :as denv]
            [doom.run :as run]
            [doom.scenarios :as sc]
            [holon.agent.loop :as loop]
            [holon.agent.q :as q]))

(defn- arr= [^doubles a ^doubles b]
  (and (= (alength a) (alength b))
       (every? true? (map (fn [i] (< (Math/abs (- (aget a (long i)) (aget b (long i)))) 1e-12))
                          (range (alength a))))))

(defn- q-trace-array ^doubles [qa group-idx g n]
  (let [na (long (:actions g))
        out (double-array (* na n))]
    (doseq [[a f] (q/trace-keys qa group-idx)
            :let [a (long a) f (long f)]]
      (when (and (>= a 0) (< a na) (>= f 0) (< f n))
        (aset out (+ (* a n) f)
              (double (:v (q/trace-entry qa group-idx a f) 0.0)))))
    out))

(deftest v4-arm-scenarios-copy-only-fixed-values
  (is (= ["q-actor" "q-actor+joint" "tau-anneal" "tau-anneal+eps0.1" "tau-anneal+joint"]
         (v4/arm-names)))
  (let [official (sc/load-scenario :defend_the_center)
        ta (v4/arm-scenario :defend_the_center "tau-anneal")
        taj (v4/arm-scenario :defend_the_center "tau-anneal+joint")
        tae (v4/arm-scenario :defend_the_center "tau-anneal+eps0.1")
        qa (v4/arm-scenario :defend_the_center "q-actor")
        qaj (v4/arm-scenario :defend_the_center "q-actor+joint")]
    (is (= "fnv1a32-42f1f773" (:config-hash official)))
    (is (= {:start 1.0 :end 0.4 :decisions 6000}
           (get-in ta [:policy :tau-schedule])))
    (is (= 1 (count (:action-groups taj))))
    (is (= :compound (:id (first (:action-groups taj)))))
    (is (= 0.1 (get-in tae [:policy :epsilon])))
    (is (= {:start 1.0 :end 0.4 :decisions 6000}
           (get-in tae [:policy :tau-schedule])))
    (is (true? (get-in qa [:policy :q-actor])))
    (is (= 0.01 (get-in qa [:policy :eta])))
    (is (= 0.1 (get-in qa [:policy :epsilon])))
    (is (= 17 (get-in qa [:policy :rng-seed])))
    (is (= 1 (count (:action-groups qaj))))
    (is (= official (v4/arm-scenario :defend_the_center "default")))))

(deftest q-actor-rule-equals-linear-q-baseline-on-toy-sequence
  (let [groups (actions/make-groups (:action-groups (sc/load-scenario :basic)))
        space (agent/make-space)
        n (:n space)
        opts {:eta 0.01 :lambda 0.8 :gamma 0.95 :epsilon 0.0
              :epsilon-min 0.0 :epsilon-decay 0.9995 :rng-seed 17}
        lq0 (baselines/make-linear-q groups space n opts)
        qa0 (q/make-q-actor groups n opts)
        phis [(long-array [0 1 2]) (long-array [3 4 5])
              (long-array [1 5 9]) (long-array [2 4 8]) (long-array [0 9])]
        rew [1.0 -0.5 2.0 0.25 1.5]]
    (loop [i 0 lq lq0 qa qa0]
      (if (< i 60)
        (let [phi (nth phis (mod i (count phis)))
              nphi (nth phis (mod (inc i) (count phis)))
              [lq1 acts-lq] (baselines/linear-q-act lq phi)
              [qa1 acts-qa] (q/act qa phi)
              r (double (nth rew (mod i (count rew))))
              done? (zero? (mod (inc i) 17))
              lq2 (baselines/linear-q-update lq1 phi acts-lq r
                                             (if done? (long-array 0) nphi) done?)
              qa2 (q/update qa1 phi acts-qa r (if done? (long-array 0) nphi) done?)
              lq2 (if done? (baselines/linear-q-reset-traces! lq2) lq2)
              qa2 (if done? (q/clear-traces qa2) qa2)]
          (is (= acts-lq acts-qa) (str "actions at step " i))
          (is (< (Math/abs (- (double (:epsilon lq2)) (double (:epsilon qa2)))) 1e-12))
          (is (= (long (:steps lq2)) (long (:steps qa2))))
          (doseq [gi (range (count (:groups lq2)))
                  :let [gl (nth (:groups lq2) gi)
                        gq (nth (:groups qa2) gi)]]
            (is (arr= (:w gl) (:w gq)) (str "weights step " i))
            (is (arr= (:tr gl) (q-trace-array qa2 gi gq (:n-inputs qa2)))
                (str "traces step " i)))
          (recur (inc i) lq2 qa2))
        true))))

(deftest q-actor-loop-uses-composed-reward-and-default-is-off
  (let [scenario (sc/load-scenario :basic)
        q-scenario (v4/arm-scenario :basic "q-actor")
        env (denv/toy-env scenario)
        envq (denv/toy-env q-scenario)
        plain-agent (:agent (agent/make-agent env scenario
                                              {:seed 1 :attention? false :tm? false}))
        q-agent (:agent (agent/make-agent envq q-scenario
                                         {:seed 1 :attention? false :tm? false}))
        [qa info] (loop [i 0 ag q-agent last-info nil]
                    (if (>= i 80)
                      [ag last-info]
                      (let [[ag' info'] (loop/step! ag true)
                            nonzero? (some (fn [g]
                                             (some #(not (zero? (double %))) (:w g)))
                                           (:groups (:q-actor ag')))]
                        (if nonzero?
                          [ag' info']
                          (recur (inc i) ag' info')))))]
    (is (nil? (:q-actor plain-agent)))
    (is (some? (:q-actor q-agent)))
    (is (some? (:q-actor qa)))
    (is (= 2 (count (:actions info))))
    (is (contains? (:env-info info) :actions-map))
    (is (every? (fn [g] (some #(not (zero? (double %))) (:w g)))
                (:groups (:q-actor qa)))
        "Q weights updated from composed reward")))


(deftest reset-agent-episode-clears-q-actor-traces
  (let [q-scenario (v4/arm-scenario :basic "q-actor")
        env (denv/toy-env q-scenario)
        q-agent (:agent (agent/make-agent env q-scenario
                                          {:seed 1 :attention? false :tm? false}))
        [qa _] (loop/step! q-agent false)
        q-before (:q-actor qa)
        weights-before (mapv (fn [g] (vec (:w g))) (:groups q-before))
        nonzero-before? (some (fn [gi]
                                (some (fn [[a f]]
                                        (let [e (q/trace-entry q-before gi a f)]
                                          (and (some? e)
                                               (not (zero? (double (:v e 0.0)))))))
                                      (q/trace-keys q-before gi)))
                              (range (count (:groups q-before))))
        reset (run/reset-agent-episode qa env)
        q-after (:q-actor reset)]
    (is nonzero-before?)
    (is (every? (fn [g] (empty? (:tr g))) (:groups q-after)))
    (is (= weights-before (mapv (fn [g] (vec (:w g))) (:groups q-after))))))
