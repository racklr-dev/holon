(ns doom.telemetry-test
  (:require [clojure.java.io :as io]
            [clojure.string :as str]
            [clojure.test :refer [deftest is testing]]
            [doom.agent :as agent]
            [doom.baselines :as baselines]
            [doom.env :as denv]
            [doom.modular :as mod]
            [doom.scenarios :as sc]
            [doom.size-sweep :as size-sweep]
            [doom.telemetry :as telemetry]
            [holon.agent.loop :as loop]
            [holon.columns.temporal-memory :as tm]
            [holon.telemetry :as tel]))

(defn- approx-val [a b tol]
  (< (Math/abs (- (double a) (double b))) (double tol)))

(deftest tm-size-parameterization-preserves-default-and-scales-opt-in
  (testing "default feature space/context unchanged"
    (is (= 627 (:n (agent/make-space))))
    (let [obs {:items {} :scalars {} :events #{} :phase :explore :targets {}}
          sdr (agent/context-sdr obs)]
      (is (= 11 (alength ^longs sdr)))
      (is (every? #(< (long %) 64) (vec sdr)))
      (is (= 256 (get-in (agent/make-space) [:blocks :tm :width])))))
  (testing "opt-in tm-size scales context SDR and TM feature block"
    (let [space (agent/make-space {:tm-cells (* 128 8)})
          obs {:items {} :scalars {:health 100.0} :events #{} :phase :combat
               :targets {:enemy-bearing 0.0}}
          sdr (agent/context-sdr obs 128)
          cfg (sc/load-scenario :basic)
          {:keys [agent tm-state space]} (agent/make-agent
                                          (denv/toy-env cfg) cfg
                                          {:seed 3 :tm-size {:columns 128
                                                             :cells-per-column 8}})]
      (is (= (+ 371 (* 128 8)) (:n space)))
      (is (every? #(< (long %) 128) (vec sdr)))
      (is (some #(>= (long %) 64) (vec sdr))
          "scaled context uses columns beyond the 64-column baseline width")
      (let [[a1 _] (loop/step! agent)
            tm-cur (:tm @tm-state)]
        (is (contains? tm-cur :active-cells))
        (is (pos? (alength ^longs (tm/get-active-cells tm-cur))))))))

(deftest health-predicate-rejects-unhealthy-doom-snapshots
  (let [healthy {:temporal-memory {:kind :temporal-memory
                                   :activity {:burst-rate 0.1 :prediction-accuracy 0.9}
                                   :live-cells 100 :used-cells 20 :unused-cells 80
                                   :dead-cells 0
                                   :connections {:basal {:segments {:synapse-cap-bounded? false}}}}}
        unhealthy (-> healthy
                       (assoc-in [:temporal-memory :used-cells] 95)
                       (assoc-in [:temporal-memory :unused-cells] 5)
                       (assoc-in [:temporal-memory :activity :burst-rate] 0.9))]
    (is (true? (size-sweep/entry-healthy? {:full-snapshots [healthy]})))
    (is (false? (size-sweep/entry-healthy? {:full-snapshots [unhealthy]})))))

(deftest linear-q-and-modular-snapshots
  (let [lq (baselines/make-linear-q [{:id :a :actions 2}] (agent/make-space) 8
                                     {:eta 0.1})
        lq1 (baselines/linear-q-update lq (long-array [0 2]) [1] 1.0
                                       (long-array [1]) false)
        ls (telemetry/linear-q-snapshot lq1)]
    (is (= :linear-q (:kind ls)))
    (is (= tel/schema-version (:schema-version ls)))
    (is (= 16 (:trace-capacity ls)))
    (is (>= (:trace-nonzero ls) 2))
    (is (> (:trace-occupancy ls) 0.0))
    (is (> (:trace-norm ls) 0.0))
    (is (= 1 (count (:groups ls)))))
  (let [sc (sc/load-scenario :basic)
        learner (-> (mod/make-learner sc [:env :threat :aim]
                                      {:arbiter? true :seed 1})
                    (mod/reset-episode {:items {} :scalars {} :events #{} :phase :explore
                                        :targets {} :need-values {}}))
        obs {:items {} :scalars {:health 100.0 :ammo-frac 1.0} :events #{} :phase :explore
             :targets {} :need-values {}}
        [l1 info] (mod/prepare-step learner obs)
        res {:observation obs :reward 1.0 :done? false :info {}}
        l2 (mod/finish-step l1 obs obs res (:actions info) info)
        ms (telemetry/modular-learner-snapshot l2)
        rec (telemetry/v5-telemetry-record l2
                                           {:scenario :basic :arm "arbiter-needs-env"
                                            :seed 1 :episode 0
                                            :action-counts {[0 0] 3 [0 1] 1}}
                                           {[0 0] 3 [0 1] 1}
                                           [:env :threat :aim])]
    (is (= :modular-learner (:kind ms)))
    (is (= [:env :threat :aim] (:module-ids ms)))
    (is (= 627 (:feature-width ms)))
    (is (pos? (:trace-capacity ms)))
    (is (= 3 (count (:modules ms))))
    (is (= :arbiter (:kind (:arbiter ms))))
    (is (= :v5-episode-telemetry (:kind rec)))
    (is (contains? rec :indicators))
    (is (number? (:action-entropy rec)))))

(deftest default-agent-episode-telemetry
  (let [sc (sc/load-scenario :basic)
        env (denv/toy-env sc)
        {:keys [agent space tm-state]} (agent/make-agent env sc {:seed 5})
        [a1 _] (loop/step! agent)
        [a2 _] (loop/step! a1)
        row {:scenario :basic :seed 5 :episode 1 :action-counts {[0 0] 2 [1 1] 2}}
        rec (telemetry/agent-episode-telemetry a2 space tm-state row)]
    (is (= :episode-telemetry (:kind rec)))
    (is (= tel/schema-version (:schema-version rec)))
    (is (= 627 (get-in rec [:config :feature-width])))
    (is (= :temporal-memory (get-in rec [:snapshots :temporal-memory :kind])))
    (is (= :policy (get-in rec [:snapshots :policy :kind])))
    (is (= :value (get-in rec [:snapshots :value :kind])))
    (is (contains? rec :indicators))
    (is (number? (:action-entropy rec)))))

(deftest step-and-episode-telemetry-records-and-state-bytes
  (let [sc (sc/load-scenario :basic)
        env (denv/toy-env sc)
        {:keys [agent space tm-state]} (agent/make-agent env sc {:seed 5})
        [a1 info1] (loop/step! agent true)
        step-rec (telemetry/step-telemetry-record sc 5 a1 info1 0 1 0.5)
        row {:scenario :basic :seed 5 :episode 0
             :action-counts {[0 0] 2 [1 1] 2}}
        ep-rec (telemetry/agent-episode-telemetry a1 space tm-state row)]
    (testing "real agent-step records carry schema/kind/actions/reward and probability entropy"
      (is (= tel/schema-version (:schema-version step-rec)))
      (is (= :agent-step (:kind step-rec)))
      (is (= :basic (:scenario step-rec)))
      (is (= 5 (:seed step-rec)))
      (is (= 0 (:episode step-rec)))
      (is (= 1 (:step step-rec)))
      (is (seq (:actions step-rec)))
      (is (number? (:reward step-rec)))
      (is (>= (:action-entropy step-rec) 0.0))
      (is (> (:action-entropy step-rec) 0.0)
          "probabilities yield non-zero entropy"))
    (testing "state bytes include agent arrays plus TM arrays"
      (is (pos? (:tm-state-bytes ep-rec)))
      (is (pos? (:agent-state-bytes ep-rec)))
      (is (= (:total-state-bytes ep-rec)
             (+ (:tm-state-bytes ep-rec) (:agent-state-bytes ep-rec))))
      (is (= (:state-bytes ep-rec) (:total-state-bytes ep-rec)))
      (let [sc2 (sc/load-scenario :basic)
            big (agent/make-agent (denv/toy-env sc2) sc2
                                  {:seed 5 :tm-size {:columns 128 :cells-per-column 8}})
            [big-a _] (loop/step! (:agent big) true)
            big-ep (telemetry/agent-episode-telemetry
                    big-a (:space big) (:tm-state big) row)]
        (is (> (:agent-state-bytes big-ep) (:agent-state-bytes ep-rec))
            "agent state bytes scale with feature width")
        (is (> (:total-state-bytes big-ep) (:total-state-bytes ep-rec)))))))

(deftest example-run-entry-and-cli-files-roundtrip
  (let [sc (sc/load-scenario :basic)
        env (denv/toy-env sc)
        {:keys [agent space tm-state]} (agent/make-agent env sc {:seed 5})
        [a1 _] (loop/step! agent true)
        row {:scenario :basic :seed 5 :episode 0 :reward 1.0 :steps 1
             :action-counts {[0 0] 1 [1 1] 1}}
        ep (telemetry/agent-episode-telemetry a1 space tm-state row)
        fake-res {:summary {:n 1 :mean-reward 1.0 :reached 1 :episodes 1}
                  :episodes [row]}
        telemetry {:episodes [ep] :steps [{:decision-ms 0.4} {:decision-ms 0.8}]}
        entry (telemetry/example-run-entry sc 5 fake-res telemetry)]
    (is (= :run-entry (:kind entry)))
    (is (some? (:snapshots entry)))
    (is (some? (:indicators entry)))
    (is (some? (:config entry)))
    (is (pos? (long (:state-bytes entry))))
    (is (= [0.4 0.8] (:latency-ms entry)))
    (let [dir (str (System/getProperty "java.io.tmpdir")
                   "/doom-example-cli-test-" (System/nanoTime))
          f (io/file dir "run.edn")
          out (str dir "/report.html")]
      (try
        (.mkdirs (io/file dir))
        (spit f (str (pr-str entry) "\n"))
        (telemetry/-main "report" "--dir" dir "--files" "run.edn"
                         "--out" out "--title" "Example CLI")
        (is (.exists (io/file out)))
        (is (str/includes? (slurp out) "Example CLI"))
        (is (str/includes? (slurp out) (:label entry)))
        (finally
          (doseq [ff (reverse (file-seq (io/file dir)))]
            (.delete ^java.io.File ff)))))))

(defn- fake-v5-rec [episode occ]
  {:schema-version 1 :kind :v5-episode-telemetry
   :scenario :basic :arm "arbiter-needs-env" :seed 1 :episode episode
   :reward 1.0 :steps 5 :reached? true :module-ids [:env] :action-entropy 0.5
   :indicators {:schema-version 1 :kind :capacity-indicators
                :rl {:q-trace-occupancy occ :q-cap-hit-groups 0}}
   :learner {:schema-version 1 :kind :modular-learner :feature-width 627
             :module-ids [:env] :trace-capacity 100 :trace-nonzero (* occ 100)
             :trace-occupancy occ :trace-norm 10.0
             :modules {:env {:trace-capacity 100 :trace-nonzero (long (* occ 100))
                             :trace-occupancy occ :trace-norm 10.0
                             :group-weights [{:mean 1.0 :n 10} {:mean 3.0 :n 10}]}}
             :arbiter {:schema-version 1 :kind :arbiter :active-count 1 :clock 10
                       :candidates {:env {:mu-summary {:max 0.1 :mean 0.05}
                                          :var-summary {:mean 0.007 :max 0.01}}}}}})

(deftest v5-telemetry-aggregation-and-report-reproducible
  (let [dir (str (System/getProperty "java.io.tmpdir")
                 "/v5-aggregate-test-" (System/nanoTime))
        raw-dir (str dir "/raw")
        res-dir (str dir "/results")
        shards-dir (str res-dir "/shards")]
    (try
      (.mkdirs (java.io.File. raw-dir))
      (.mkdirs (java.io.File. shards-dir))
      (tel/write-edn-lines! (str raw-dir "/arm-basic-arbiter-needs-env-1-tel.edn")
                            [(fake-v5-rec 0 0.05) (fake-v5-rec 1 0.10)])
      (tel/write-edn-lines! (str raw-dir "/arm-basic-arbiter-needs-env-2-tel.edn")
                            [(assoc (fake-v5-rec 0 0.10) :seed 2)
                             (assoc (fake-v5-rec 1 0.15) :seed 2)])
      (let [summaries (telemetry/aggregate-v5-telemetry raw-dir)]
        (is (= 2 (count summaries)))
        (is (every? #(= :v5-telemetry-shard-summary (:kind %)) summaries))
        (is (= [:basic "arbiter-needs-env"] 
               ((juxt :scenario :arm) (first summaries))))
        (let [s (first summaries)]
          (is (= 2 (:episodes s)))
          (is (approx-val 0.075 (get-in s [:trace-occupancy :mean]) 1e-12))
          (is (approx-val 2.0 (get-in s [:modules :env :weight-mean :mean]) 1e-12))
          (is (= 1 (get-in s [:arbiter :active-count])))
          (is (approx-val 0.10 (get-in s [:arbiter :posterior-mu-max-mean :mean]) 1e-12)))
        (is (= summaries (telemetry/aggregate-v5-telemetry raw-dir)))
        (testing "results-dir artifacts are deterministic and report runs render"
          (let [summary {:arms {:summary {"arbiter-needs-env"
                                          {:basic {:mean-reward 1.0 :reached 1 :n 2}
                                           :health_gathering {:mean-reward 1.0 :reached 1 :n 2}
                                           :defend_the_center {:mean-reward 1.0 :reached 1 :n 2}}}}
                         :adoption {:adopted-arm nil :adopted? false}}
                latency {"arbiter-needs-env" {:end-to-end {:median-ms 0.4 :p99-ms 0.8}}}
                shard {:episodes [{:episode 0 :reward 1.0 :reached? true}]}]
            (spit (str res-dir "/summary.edn") (str (pr-str summary) "\n"))
            (spit (str res-dir "/latency.edn") (str (pr-str latency) "\n"))
            (doseq [s [1 2 3 4 5]
                    scenario ["basic" "health_gathering" "defend_the_center"]
                    arm ["arbiter-needs-env" "arbiter-needs-env-greedy"
                         "arbiter-needs-env-explore" "modular-fixed"]]
              (spit (str shards-dir "/arm-" scenario "-" arm "-" s ".edn")
                    (str (pr-str shard) "\n")))
            (let [runs (telemetry/v5-report-runs summaries summary latency shards-dir)
                  run (first runs)
                  out1 (telemetry/write-v5-telemetry-report!
                        summaries res-dir {:title "v5 telemetry test"})
                  a (slurp (str res-dir "/telemetry-summary.edn"))
                  b (slurp (str res-dir "/report.html"))]
              (is (= 12 (count runs)))
              (is (= :run-entry (:kind run)))
              (is (= "arbiter-needs-env / basic" (:label run)))
              (is (seq (get-in run [:snapshots :q-actor :groups])))
              (is (contains? (:indicators run) :rl))
              (is (= [0.4 0.8] (:latency-ms run)))
              (is (map? (:learning-diagnostics run)))
              (is (clojure.string/includes? (slurp (str res-dir "/report.html"))
                                            "Learning health diagnostics"))
              (is (= 1 (count (tel/read-edn-lines (str res-dir "/telemetry-summary.edn"))))
                  "aggregation writes summaries as EDN lines")
              (is (= 2 (count (tel/read-jsonl (str res-dir "/telemetry-summary.jsonl")))))
              (is (.exists (io/file (str res-dir "/report.html"))))
              (telemetry/write-v5-telemetry-report! summaries res-dir {:title "v5 telemetry test"})
              (is (= a (slurp (str res-dir "/telemetry-summary.edn"))))
              (is (= b (slurp (str res-dir "/report.html"))))
              (is (= 2 (:written out1)))))))
      (finally
        (doseq [f (reverse (file-seq (io/file dir)))]
          (.delete ^java.io.File f))))))

(deftest sweep-artifacts-persist-episode-summaries
  (let [snap {:temporal-memory {:kind :temporal-memory
                                :activity {:burst-rate 0.1 :prediction-accuracy 0.9}
                                :live-cells 100 :used-cells 20 :unused-cells 80
                                :dead-cells 0 :state-bytes 10
                                :connections {:basal {:segments {:synapse-cap-bounded? false}}}}}
        res {:scenario :basic :config-hash "h" :episodes 2 :seeds [1]
             :configs [{:size 256 :columns 64 :cells-per-column 4}]
             :summary {:primary-metric :reward :configs {} :comparisons {}}
             :sweep {:schema-version 1 :kind :sweep
                     :results [{:config {:size 256 :columns 64 :cells-per-column 4}
                                :seed 1 :metrics {:reward 1.0}
                                :elapsed-ms 2.0 :state-bytes 100
                                :snapshot (:temporal-memory snap)
                                :snapshots snap
                                :telemetry {:episodes 2
                                            :episode-summaries [{:episode 0 :reward 1.0}
                                                                {:episode 1 :reward 2.0}]}}]}}
        artifacts (size-sweep/sweep-artifacts res)]
    (is (= 1 (count (:records artifacts))))
    (is (= 2 (count (:episode-summaries (first (:records artifacts))))))
    (is (some? (:indicators (first (:records artifacts)))))))

(deftest file-artifacts-roundtrip
  (let [dir (str (System/getProperty "java.io.tmpdir")
                 "/doom-telemetry-test-" (System/nanoTime))
        recs [{:schema-version 1 :kind :test :scenario "smoke" :episode 0}
              {:schema-version 1 :kind :test :scenario "smoke" :episode 1}]
        out (telemetry/write-telemetry-artifacts! dir "events" recs)
        html (telemetry/render-report
              [{:label "smoke" :scenario "smoke" :seed 1
                :summary {:mean-reward 1.0 :reached 1 :n 1}
                :episodes [{:episode 0 :reward 1.0 :reached? true}]}]
              (str dir "/report.html") "Smoke report")]
    (try
      (is (= recs (tel/read-edn-lines (:edn out))))
      (is (= 2 (count (tel/read-jsonl (:jsonl out)))))
      (is (.exists (io/file html)))
      (is (str/includes? (slurp html) "Smoke report"))
      (finally
        (doseq [f (reverse (file-seq (io/file dir)))] (.delete ^java.io.File f))))))

(deftest doom-size-sweep-telemetry-summary-and-artifacts
  (is (= 256 (:size (first size-sweep/default-configs))))
  (is (some #(and (= 64 (:columns %)) (= 4 (:cells-per-column %)))
            size-sweep/default-configs))
  (let [ep-tels
        [{:snapshots {:temporal-memory {:activity {:burst-rate 0.25
                                                   :prediction-accuracy 0.75}
                                        :used-cells 20 :unused-cells 40
                                        :dead-cells 0
                                        :connections {:basal {:capacities {:live-synapses 100}}}
                                        :state-bytes 500}
                      :policy {:trace-occupancy 0.1}
                      :value {:trace-occupancy 0.2}
                      :attention {:focus-count 2}}
          :indicators {:x true}
          :scenario :basic :seed 1 :episode 0
          :episode-row {:reward 2.0 :steps 5}
          :action-entropy 0.5}]
        ts (size-sweep/telemetry-summary ep-tels)]
    (is (< (Math/abs (- 0.25 (get-in ts [:metrics :tm-burst-rate]))) 1e-12))
    (is (< (Math/abs (- 20.0 (get-in ts [:metrics :tm-used-cells]))) 1e-12))
    (is (= 1 (get-in ts [:telemetry :episodes])))
    (is (= 500 (:state-bytes ts)))))

(deftest learning-diagnostics-on-doom-shapes
  (testing "Doom size-sweep episode-summary rows populate series/capacity"
    (let [rows (vec (for [i (range 6)]
                      {:reward (double (inc i))
                       :tm-burst-rate 0.2
                       :tm-used-cells 30
                       :tm-unused-cells 70
                       :tm-dead-cells 0
                       :tm-prediction-accuracy 0.8
                       :action-entropy 0.5
                       :policy-trace-occupancy 0.1
                       :critic-trace-occupancy 0.2
                       :critic-trace-norm 1.0}))
          d (tel/learning-diagnostics rows)]
      (is (= :learning-diagnostics (:kind d)))
      (is (= :improving (get-in d [:progress :status])))
      (is (= :headroom (get-in d [:capacity :status])))
      (is (= 6 (count (get-in d [:series :prediction-accuracy]))))
      (is (= 6 (count (get-in d [:series :trace-norm]))))
      (is (= 6 (count (get-in d [:capacity :series :headroom]))))))
  (testing "real agent episode telemetry extracts nested snapshot series"
    (let [sc (sc/load-scenario :basic)
          env (denv/toy-env sc)
          {:keys [agent space tm-state]} (agent/make-agent env sc {:seed 5})
          [a1 _] (loop/step! agent true)
          rec (telemetry/agent-episode-telemetry
               a1 space tm-state
               {:scenario :basic :seed 5 :episode 0 :reward 1.0 :steps 1
                :action-counts {[0 0] 1 [1 1] 1}})
          d (tel/learning-diagnostics [rec])]
      (is (= :insufficient-data (get-in d [:progress :status])))
      (is (number? (get-in d [:series :reward 0])))
      (is (number? (get-in d [:series :burst-rate 0])))
      (is (number? (get-in d [:series :prediction-accuracy 0])))
      (is (number? (get-in d [:series :action-entropy 0])))
      (is (number? (get-in d [:series :used-fraction 0])))
      (is (= :insufficient-data (get-in d [:capacity :status])))))
  (testing "example run entry includes learning diagnostics"
    (let [sc (sc/load-scenario :basic)
          env (denv/toy-env sc)
          {:keys [agent space tm-state]} (agent/make-agent env sc {:seed 5})
          [a1 _] (loop/step! agent true)
          row {:scenario :basic :seed 5 :episode 0 :reward 1.0 :steps 1
               :action-counts {[0 0] 1 [1 1] 1}}
          ep (telemetry/agent-episode-telemetry a1 space tm-state row)
          entry (telemetry/example-run-entry
                 sc 5 {:summary {:n 1 :mean-reward 1.0 :reached 1 :episodes 1}
                       :episodes [row]}
                 {:episodes [ep] :steps [{:decision-ms 0.4}]})]
      (is (map? (:learning-diagnostics entry)))
      (is (= :insufficient-data (get-in entry [:learning-diagnostics :progress :status]))))))


(deftest learning-diagnostics-on-v5-episode-records
  (let [rows (vec (for [i (range 6)]
                    (assoc (dissoc (fake-v5-rec i 0.05) :indicators)
                           :reward (double (inc i)))))]
    (is (every? #(nil? (:indicators %)) rows))
    (let [d (tel/learning-diagnostics rows)]
      (is (= :learning-diagnostics (:kind d)))
      (is (= :improving (get-in d [:progress :status])))
      (is (= :headroom (get-in d [:capacity :status])))
      (is (every? #(< (Math/abs (- 0.05 (double %))) 1e-12)
                  (get-in d [:series :trace-occupancy])))
      (is (= 6 (get-in d [:capacity :observations]))))))

(deftest size-sweep-parse-configs
  (is (= [{:size 256 :columns 64 :cells-per-column 4}
          {:size 1024 :columns 64 :cells-per-column 16}
          {:size 1024 :columns 128 :cells-per-column 8}]
         (size-sweep/parse-configs "64x4,64x16,128x8")))
  (is (thrown? Exception (size-sweep/parse-configs "32x4"))
      "context SDR requires at least 64 columns")
  (is (thrown? Exception (size-sweep/parse-configs "64")))
  (is (thrown? Exception (size-sweep/parse-configs "64x0"))))
