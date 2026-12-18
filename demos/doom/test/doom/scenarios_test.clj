(ns doom.scenarios-test
  (:require [clojure.test :refer [deftest is testing]]
            [doom.agent :as agent]
            [doom.env :as denv]
            [doom.run :as run]
            [doom.scenarios :as sc]
            [holon.agent.env :as env]
            [holon.agent.loop :as loop]))

(deftest basic-scenarios-use-shaped-only-learning-reward
  (let [hashes {:basic "fnv1a32-5b25066f"
                :basic_pixels "fnv1a32-f5a3d495"}]
    (doseq [id [:basic :basic_pixels]]
      (let [s (sc/load-scenario id)]
        (testing (str (name id) " uses shaped-only learning reward by design")
          (is (= :shaped-only (:reward-mode s)))
          (is (= (get hashes id) (:config-hash s))
              "scenario file is byte-identical to the original pre-registration")))))
  (testing "health_gathering and defend_the_center keep raw+shaping"
    (doseq [id [:health_gathering :defend_the_center]]
      (let [s (sc/load-scenario id)]
        (is (nil? (:reward-mode s)))))))

(deftest reward-for-shaped-only-and-event-shaping
  (let [basic (sc/load-scenario :basic)
        pix (sc/load-scenario :basic_pixels)
        health (sc/load-scenario :health_gathering)]
    (doseq [c [basic pix]]
      (testing (str (:id c) " wandering step carries zero env reward")
        (is (= 0.0 (denv/reward-for c -4.0 #{}))))
      (testing (str (:id c) " kill carries event shaping, not raw reward")
        (is (= 6.0 (denv/reward-for c 97.0 #{:hit :kill :damage-dealt})))
        (is (= 5.0 (denv/reward-for c 97.0 #{:kill})))
        (is (= -0.2 (denv/reward-for c 5.0 #{:damage-taken}))))
      (testing "shaped-only is explicit on the scenario and opt-in behavior is retained"
        (is (= :shaped-only (:reward-mode c)))
        (is (= -4.0 (denv/reward-for (assoc c :reward-mode nil) -4.0 #{}))
            "raw+shaping remains available as an explicit alternate mode")))
    (testing "health_gathering already used raw+shaping"
      (is (= 4.0 (denv/reward-for health 4.0 #{}))))))

(defn- fake-raw-env
  "Toy env wrapper that returns explicit raw rewards/events while the learning
  reward follows `reward-for` and raw reward stays in :info/:raw-reward."
  [scenario raws events-seq]
  (let [base (denv/toy-env scenario)
        calls (atom 0)]
    (reify env/Env
      (reset-env [_]
        (reset! calls 0)
        (env/reset-env base))
      (step-env [_ action]
        (let [res (env/step-env base action)
              i (long @calls)
              raw (double (nth raws i))
              evs (nth events-seq i)
              _ (swap! calls inc)]
          (assoc res
                 :reward (denv/reward-for scenario raw evs)
                 :done? (= i (dec (count raws)))
                 :feedback 0.0
                 :info {:raw-reward raw :events evs}))))))

(deftest run-agent-without-tracker-options-keeps-default-width
  (let [basic (sc/load-scenario :basic)
        e (fake-raw-env basic [-4.0 100.0] [#{} #{:hit :kill}])]
    (with-redefs [denv/sidecar-env (fn [_] e)]
      (let [r (run/run-agent basic {:seed 1 :episodes 1 :max-steps 2
                                    :attention? false :tm? false})
            ep (first (:episodes r))]
        (is (= 2 (:steps ep)))
        (is (= 627 (:feature-width ep))
            "default Doom path without tracker options stays on 627-bit input")))))

(deftest raw-reward-remains-evaluation-target-in-env-info-and-episode-threshold
  (let [basic (sc/load-scenario :basic)]
    (testing "wandering then kill: learning rewards shaped-only, episode reward raw"
      (let [e (fake-raw-env basic [-4.0 100.0] [#{} #{:hit :kill}])]
        (with-redefs [denv/sidecar-env (fn [_] e)]
          (let [r (run/run-agent basic {:seed 1 :episodes 1 :max-steps 2
                                        :attention? false :tm? false})
                ep (first (:episodes r))]
            (is (= 2 (:steps ep)))
            (is (= 96.0 (double (:reward ep)))
                "episode reward is raw simulator reward, not shaped-only")
            (is (true? (:reached? ep))))))
      (testing "agent step info still carries :env-info/:raw-reward and shaped reward separately"
        (let [e (fake-raw-env basic [-4.0 100.0] [#{} #{:hit :kill}])
              {:keys [agent]} (agent/make-agent e basic {:seed 1 :attention? false :tm? false})
              [_ info] (loop/step! agent)]
          (is (= -4.0 (get-in info [:env-info :raw-reward])))
          (is (= 0.0 (double (:env-reward info)))))))
    (testing "negative raw rewards fail the threshold even when shaped reward is zero"
      (let [e (fake-raw-env basic [-4.0 -4.0] [#{} #{}])]
        (with-redefs [denv/sidecar-env (fn [_] e)]
          (let [r (run/run-agent basic {:seed 1 :episodes 1 :max-steps 2
                                        :attention? false :tm? false})
                ep (first (:episodes r))]
            (is (= -8.0 (double (:reward ep))))
            (is (false? (:reached? ep)))))))))
