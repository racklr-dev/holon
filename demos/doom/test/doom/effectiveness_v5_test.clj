(ns doom.effectiveness-v5-test
  (:require [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [clojure.test :refer [deftest is testing]]
            [doom.effectiveness-v5 :as v5]
            [doom.env :as denv]
            [doom.scenarios :as sc]
            [holon.telemetry :as tel]))

(defn- mk [m r]
  {:mean-reward (double m)
   :reached (long r)
   :n 300
   :per-seed (into {}
                   (for [seed [1 2 3 4 5]]
                     [seed {:n 60 :mean-reward (double m) :reached (long r)}]))})

(defn- v2sum []
  {:long
   {:summary
    {:basic {:scripted (mk 57.0266666 287)
             :linear-q (mk -72.08 164)
             :random (mk -142.696 108)}
     :health_gathering {:linear-q (mk 516.2666666 194)
                        :scripted (mk 457.64 105)
                        :random (mk 396.626 67)}
     :defend_the_center {:linear-q (mk 5.873333 251)
                         :scripted (mk 0.976666 79)
                         :random (mk 0.58 52)}}}})

(defn- arm-rows [basic health defend]
  {"arbiter-needs-env" {:basic basic
                        :health_gathering health
                        :defend_the_center defend}
   "arbiter-needs-env-greedy" {:basic basic
                               :health_gathering health
                               :defend_the_center defend}
   "arbiter-needs-env-explore" {:basic basic
                                :health_gathering health
                                :defend_the_center defend}
   "modular-fixed" {:basic basic
                    :health_gathering health
                    :defend_the_center defend}})

(deftest v5-official-scenarios-and-arms-frozen
  (is (= ["arbiter-needs-env" "arbiter-needs-env-greedy"
          "arbiter-needs-env-explore" "modular-fixed"]
         v5/arms))
  (is (= ["arbiter-needs-env" "arbiter-needs-env-greedy"
          "arbiter-needs-env-explore"]
         v5/candidate-arms))
  (is (= "modular-fixed" v5/control-arm))
  (is (= :thompson (get-in v5/arm-specs ["arbiter-needs-env" :explore-mode])))
  (is (= :greedy (get-in v5/arm-specs ["arbiter-needs-env-greedy" :explore-mode])))
  (is (true? (get-in v5/arm-specs ["arbiter-needs-env-explore" :include-explore?])))
  (is (false? (get-in v5/arm-specs ["modular-fixed" :arbiter?])))
  (is (= "fnv1a32-5b25066f" (:config-hash (sc/load-scenario :basic))))
  (is (= "fnv1a32-e3db6126"
         (:config-hash (sc/load-scenario :health_gathering))))
  (is (= "fnv1a32-42f1f773"
         (:config-hash (sc/load-scenario :defend_the_center))))
  (doseq [s [:basic :health_gathering :defend_the_center]
          :let [sc (sc/load-scenario s)]]
    (is (= {:eta 0.01 :lambda 0.8 :gamma 0.95 :epsilon 0.1
            :epsilon-min 0.02 :epsilon-decay 0.9995}
           (:baseline sc)))
    (is (seq (:needs sc))))
  (testing "module order per scenario/arm"
    (let [basic (sc/load-scenario :basic)
          defend (sc/load-scenario :defend_the_center)]
      (doseq [arm ["arbiter-needs-env" "arbiter-needs-env-greedy"
                   "modular-fixed"]]
        (is (= [:env :threat :aim] (v5/module-ids-for-arm basic arm)))
        (is (= [:env :health :ammo :aim]
               (v5/module-ids-for-arm defend arm))))
      (is (= [:env :threat :aim :explore]
             (v5/module-ids-for-arm basic "arbiter-needs-env-explore")))
      (is (= [:env :health :ammo :aim :explore]
             (v5/module-ids-for-arm defend "arbiter-needs-env-explore")))))
  (testing "engine arbiter stays generic (no Doom/domain tokens)"
    (let [path (first (filter #(.exists (io/file %))
                              ["src/holon/agent/arbiter.clj"
                               "../../src/holon/agent/arbiter.clj"
                               "../../../src/holon/agent/arbiter.clj"]))
          src (str/lower-case (slurp path))]
      (is (some? path))
      (is (not (re-find #"doom|scenario|health|ammo|enemy|threat|pickup|defend|gathering"
                        src))))))

(deftest v5-runner-wiring-fields-module-counts-and-determinism
  (let [scenario (sc/load-scenario :basic)
        run-one (fn [arm seed]
                  (let [env (denv/toy-env scenario)]
                    (v5/run-episodes scenario arm env
                                     {:seed seed :episodes 2
                                      :max-steps 20 :block-size 12})))
        r1 (run-one "arbiter-needs-env" 2)
        r2 (run-one "arbiter-needs-env" 2)
        rows (:episodes r1)]
    (is (= rows (:episodes r2)) "same seed deterministic episode rows")
    (is (= 2 (count rows)))
    (doseq [[i row] (map-indexed vector rows)]
      (is (= :basic (:scenario row)))
      (is (= "arbiter-needs-env" (:arm row)))
      (is (= :arbiter (:policy row)))
      (is (= [:env :threat :aim] (:modules row)))
      (is (= 2 (:seed row)))
      (is (= i (:episode row)))
      (is (= 20 (:steps row)))
      (is (= 80 (:frames row)))
      (is (= 627 (:feature-width row)))
      (is (= "fnv1a32-5b25066f" (:config-hash row)))
      (is (contains? row :reward))
      (is (contains? row :done?))
      (is (contains? row :reached?))
      (is (= 0 (:block row)))
      (is (contains? row :module-counts))
      (is (= 20 (reduce + 0 (vals (:module-counts row)))))
      (is (= 40 (reduce + 0 (vals (:action-counts row))))
          "two groups per decision -> 2*steps actions"))
    (testing "fixed control and explore arm wiring"
      (let [d (v5/run-episodes scenario "modular-fixed" (denv/toy-env scenario)
                               {:seed 2 :episodes 1 :max-steps 5
                                :block-size 12})
            c (v5/run-episodes scenario "arbiter-needs-env-explore"
                               (denv/toy-env scenario)
                               {:seed 2 :episodes 1 :max-steps 5
                                :block-size 12})
            drow (first (:episodes d))
            crow (first (:episodes c))]
        (is (= :modular (:policy drow)))
        (is (= [:env :threat :aim] (:modules drow)))
        (is (not (contains? drow :module-counts)))
        (is (= :arbiter (:policy crow)))
        (is (= [:env :threat :aim :explore] (:modules crow)))
        (is (contains? (:module-counts crow) :explore))
        (is (= 5 (reduce + 0 (vals (:module-counts crow)))))))))

(deftest v5-cli-telemetry-sink-parity-for-edn-and-jsonl-flags
  (let [dir (str (System/getProperty "java.io.tmpdir")
                 "/v5-cli-telemetry-test-" (System/nanoTime))
        learner (v5/make-arm-learner (sc/load-scenario :basic)
                                     "arbiter-needs-env" 1)
        ev {:event :episode-end :learner learner
            :module-ids [:env :threat :aim]
            :row {:scenario :basic :arm "arbiter-needs-env" :seed 1
                  :episode 0 :reward 1.0 :steps 1 :reached? true
                  :action-counts {}}}
        run-sink (fn [opts tag]
                   (let [sink (v5/cli-telemetry-sink
                               (cond-> {}
                                 (:telemetry-out opts)
                                 (assoc :telemetry-out (str dir "/" tag ".edn"))
                                 (:telemetry-jsonl opts)
                                 (assoc :telemetry-jsonl (str dir "/" tag ".jsonl"))))]
                     (is (some? sink))
                     ((:callback sink) ev)
                     ((:write! sink))
                     sink))]
    (try
      (.mkdirs (java.io.File. dir))
      (testing "both flags write EDN vector and JSONL"
        (run-sink {:telemetry-out :edn :telemetry-jsonl :jsonl} "both")
        (is (= 1 (count (edn/read-string (slurp (str dir "/both.edn"))))))
        (is (= 1 (count (tel/read-jsonl (str dir "/both.jsonl"))))))
      (testing "jsonl-only flag alone activates telemetry and writes JSONL"
        (run-sink {:telemetry-jsonl :jsonl} "jsonl")
        (is (not (.exists (java.io.File. (str dir "/jsonl.edn")))))
        (is (= 1 (count (tel/read-jsonl (str dir "/jsonl.jsonl"))))))
      (testing "edn-only flag writes EDN only"
        (run-sink {:telemetry-out :edn} "edn")
        (is (= 1 (count (edn/read-string (slurp (str dir "/edn.edn"))))))
        (is (not (.exists (java.io.File. (str dir "/edn.jsonl"))))))
      (testing "no flags returns nil sink"
        (is (nil? (v5/cli-telemetry-sink {}))))
      (finally
        (doseq [f (reverse (file-seq (java.io.File. dir)))]
          (.delete ^java.io.File f))))))

(deftest v5-adoption-rule-branches-floors-tiebreak-and-control-finding
  (let [pass-basic (mk 50.0 260)
        pass-health (mk 516.0 190)
        pass-defend (mk 5.9 260)
        fail-basic (mk -10.0 100)
        fail-health (mk 450.0 80)
        fail-defend (mk 1.0 60)
        base-sum (arm-rows pass-basic pass-health pass-defend)]
    (testing "passing candidate adopted via branch A; control not needed"
      (let [sum (assoc-in base-sum ["modular-fixed" :basic] fail-basic)
            res (v5/v5-adoption sum (v2sum))]
        (is (some? (:adopted-arm res)))
        (is (some #{"arbiter-needs-env" "arbiter-needs-env-greedy"
                    "arbiter-needs-env-explore"}
                  [(:adopted-arm res)]))
        (is (false? (:control-alone-would-pass? res)))))
    (testing "failing candidates + passing control reports finding, no adoption"
      (let [sum (merge (arm-rows fail-basic fail-health fail-defend)
                       {"modular-fixed" {:basic pass-basic
                                         :health_gathering pass-health
                                         :defend_the_center pass-defend}})
            res (v5/v5-adoption sum (v2sum))]
        (is (nil? (:adopted-arm res)))
        (is (false? (:adopted? res)))
        (is (true? (:control-alone-would-pass? res)))))
    (testing "tie-break highest health, then defend, then lex arm"
      (let [rows (arm-rows (mk 50.0 260) (mk 520.0 190) (mk 5.9 260))
            sum (-> rows
                    (assoc-in ["arbiter-needs-env" :defend_the_center]
                              (mk 5.9 260))
                    (assoc-in ["arbiter-needs-env-greedy" :defend_the_center]
                              (mk 6.0 260))
                    (assoc-in ["arbiter-needs-env-explore" :defend_the_center]
                              (mk 6.0 260)))
            res (v5/v5-adoption sum (v2sum))]
        (is (= "arbiter-needs-env-explore" (:adopted-arm res))
            "lex tie between greedy and explore at equal health/defend")
        (let [res2 (v5/v5-adoption
                    (assoc-in sum ["arbiter-needs-env-greedy" :health_gathering]
                              (mk 530.0 190))
                    (v2sum))]
          (is (= "arbiter-needs-env-greedy" (:adopted-arm res2))
              "highest health mean wins"))))
    (testing "no candidate passes and control fails -> no adoption"
      (let [sum (arm-rows fail-basic fail-health fail-defend)
            res (v5/v5-adoption sum (v2sum))]
        (is (nil? (:adopted-arm res)))
        (is (false? (:adopted? res)))
        (is (false? (:control-alone-would-pass? res)))))))
