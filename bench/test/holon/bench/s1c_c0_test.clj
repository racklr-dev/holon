(ns holon.bench.s1c-c0-test
  (:require [clojure.test :refer [deftest is testing]]
            [clojure.string :as str]
            [holon.bench.s1c-c0-fixtures :as fixtures]
            [holon.bench.s1c-c0-calibration :as cal]
            [holon.bench.s1c-c0-bench :as bench]
            [holon.bench.s1c-c0 :as runner]
            [holon.region.state :as st]))

(deftest c0-bench-fixtures
  (is (fn? fixtures/col-window-boundary))
  (is (fn? cal/predicted-stream))
  (is (fn? bench/reference-fixture))
  (let [{:keys [state arbiter columns regions edges channels candidates]}
        (bench/reference-fixture 601)]
    (is (= 64 columns)) (is (= 8 regions)) (is (= 256 edges))
    (is (= 16 channels)) (is (= 8 candidates))
    (is (= 64 (count (:columns state))))
    (is (= 8 (count (:regions state))))
    (is (= 8 (count (:candidates state))))
    (is (= 8 (count (:active arbiter))))
    (is (= 256 (count (:edges (:affinity state))))))
  (testing "candidate psi 4 distinct features within width"
    (let [fs (bench/candidate-features 7 8)]
      (doseq [[_ v] fs]
        (is (= 4 (count v)))
        (is (= 4 (count (distinct v))))
        (is (every? #(<= 0 % 39) v))))))

(defn- timing-key? [k]
  (and (or (keyword? k) (symbol? k) (string? k))
       (let [s (str/lower-case (name k))]
         (boolean (or (re-find #"(^|[-_./])(time|ms|ns|duration|elapsed|wall|bytes)($|[-_./])" s)
                      (re-find #"(time|duration|elapsed|wall|bytes)$" s))))))

(defn- timing-keys-in [x]
  (cond
    (map? x) (vec (mapcat (fn [[k v]]
                            (concat (when (timing-key? k) [k])
                                    (timing-keys-in v)))
                          x))
    (sequential? x) (vec (mapcat timing-keys-in x))
    :else []))

(deftest token-scan-reader-tokenization
  (let [scan (runner/token-scan)]
    (is (= 14 (:files scan)))
    (is (:clean scan))
    (is (empty? (:token-violations scan)))
    (is (empty? (:import-violations scan))))
  (let [clean (runner/scan-text
               "clean.clj"
               "(ns holon.region.clean \"doom bnm holon.bench\"\n  (:require [holon.region.ids :as ids]\n            [holon.lattice.calibrate :as cal]))\n; doom bnm healthgathering\n(def x :region-id)\n(def s \"doom :country\")\n")
        bad (runner/scan-text
             "bad.clj"
             "(ns holon.region.bad (:require [holon.bench.s1c-c0 :as r]))\n(def :doom 1)\n(defn bnm [])\n(def :health-gathering 2)\n(def ^:enemy md 3)\n")]
    (is (:clean clean))
    (is (not (:clean bad)))
    (is (seq (:token-violations bad)))
    (is (seq (:import-violations bad)))
    (is (some #(= :forbidden-compound (:kind %)) (:token-violations bad)))
    (is (some #(= ":enemy" (:token %)) (:token-violations bad)))
    (is (some #(= 'holon.bench.s1c-c0 (:require %)) (:import-violations bad)))))

(defn- synthetic-calibration-all []
  {:predicted
   {:rows [{:seed 501 :n 11400 :availability-misses 600 :cold-start-abstentions 500
            :ece 0.015 :raw-ece 0.12 :dlog-raw 0.1 :dlog-context 0.05
            :dlog-marginal 0.12 :dbrier-raw 0.02 :dbrier-context 0.01
            :dbrier-marginal 0.03}
           {:seed 502 :n 11400 :availability-misses 600 :cold-start-abstentions 500
            :ece 0.012 :raw-ece 0.12 :dlog-raw 0.1 :dlog-context 0.05
            :dlog-marginal 0.12 :dbrier-raw 0.02 :dbrier-context 0.01
            :dbrier-marginal 0.03}
           {:seed 503 :n 11400 :availability-misses 600 :cold-start-abstentions 500
            :ece 0.019 :raw-ece 0.13 :dlog-raw 0.1 :dlog-context 0.05
            :dlog-marginal 0.12 :dbrier-raw 0.02 :dbrier-context 0.01
            :dbrier-marginal 0.03}]
    :bootstrap {}}
   :burst
   {:rows [{:seed 504 :n 11500 :abstentions 0 :ece 0.018 :dlog 0.25 :dbrier 0.11}
           {:seed 505 :n 11500 :abstentions 0 :ece 0.013 :dlog 0.25 :dbrier 0.11}
           {:seed 506 :n 11500 :abstentions 0 :ece 0.018 :dlog 0.25 :dbrier 0.11}]
    :log-bootstrap {} :brier-bootstrap {}}
   :anomaly
   {:rows [{:seed 507 :n-null 99900 :abstentions 100 :detection 0.904
            :fpr {0.01 0.01 0.05 0.05 0.10 0.10}
            :first-fields {:p-tail 0.5 :anomaly-log-likelihood (Math/log 0.5)
                           :anomaly-score (- (Math/log 0.5))}}
           {:seed 508 :n-null 99900 :abstentions 100 :detection 0.922
            :fpr {0.01 0.01 0.05 0.05 0.10 0.10}
            :first-fields {:p-tail 0.5 :anomaly-log-likelihood (Math/log 0.5)
                           :anomaly-score (- (Math/log 0.5))}}
           {:seed 509 :n-null 99900 :abstentions 100 :detection 0.906
            :fpr {0.01 0.01 0.05 0.05 0.10 0.10}
            :first-fields {:p-tail 0.5 :anomaly-log-likelihood (Math/log 0.5)
                           :anomaly-score (- (Math/log 0.5))}}]}
   :readout
   {:rows [{:seed 510 :n 11500 :abstentions 100 :ece-flat 0.012 :ece-top 0.024
            :coverage {0.5 0.50 0.8 0.80 0.9 0.90 0.95 0.95}
            :dlog-uniform 0.1 :dlog-raw 0.2}
           {:seed 511 :n 11500 :abstentions 100 :ece-flat 0.015 :ece-top 0.029
            :coverage {0.5 0.50 0.8 0.80 0.9 0.90 0.95 0.95}
            :dlog-uniform 0.1 :dlog-raw 0.2}
           {:seed 512 :n 11500 :abstentions 100 :ece-flat 0.008 :ece-top 0.035
            :coverage {0.5 0.50 0.8 0.80 0.9 0.90 0.95 0.95}
            :dlog-uniform 0.1 :dlog-raw 0.2}]
    :uniform-bootstrap {} :raw-bootstrap {}}
   :interval
   {:rows [{:seed 513 :n 12000
            :coverage {0.5 0.51 0.8 0.81 0.9 0.91 0.95 0.95}
            :pit-bins [0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1]
            :precision-norm runner/expected-precision-norm}
           {:seed 514 :n 12000
            :coverage {0.5 0.51 0.8 0.81 0.9 0.91 0.95 0.95}
            :pit-bins [0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1]
            :precision-norm runner/expected-precision-norm}
           {:seed 515 :n 12000
            :coverage {0.5 0.51 0.8 0.81 0.9 0.91 0.95 0.95}
            :pit-bins [0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1]
            :precision-norm runner/expected-precision-norm}]}
   :cusum
   {:rows [{:seed 516 :first-alarm 2504 :delay 4 :false-alarms 0}
           {:seed 517 :first-alarm 2504 :delay 4 :false-alarms 0}
           {:seed 518 :first-alarm 2504 :delay 4 :false-alarms 0}]}})

(defn- synthetic-perf-raw []
  (let [scaling
        (mapv (fn [[case seed R C M bytes]]
                {:case case :seed seed :regions R :channels C :candidates M
                 :n 200 :median-ms 1.0 :mean-ms 1.1 :p99-ms 2.0
                 :state-bytes bytes :max-degree 8 :edge-count (* 32 R)
                 :slot-count (+ R C) :pass? true})
              [["r8-c16-m8" 800 8 16 8 1000]
               ["r64-c16-m8" 801 64 16 8 8000]
               ["r256-c16-m8" 802 256 16 8 32000]
               ["r8-c64-m8" 803 8 64 8 4000]
               ["r8-c16-m32" 804 8 16 32 4000]
               ["r256-c64-m32" 805 256 64 32 40000]])]
    {:singleton {:n 2000 :median-ms 0.05 :mean-ms 0.06 :p99-ms 0.2
                 :target-median-ms 0.1 :target-p99-ms 0.5 :pass? true
                 :extra-key 1}
     :epoch {:n 1000 :median-ms 0.4 :mean-ms 0.4 :p99-ms 1.5 :pass? true
             :extra-key 1}
     :scaling scaling
     :checkpoint {:bytes 91542 :n 100 :mean-ms 5.0 :median-ms 4.0 :p99-ms 9.0
                  :pass? true :extra-key 1}}))

(deftest artifact-schemas-and-honest-checks
  (testing "summary exact schema/checks and no token-scan"
    (let [checks-all (zipmap runner/check-keys (repeat true))
          counts {:reference-columns 64 :reference-regions 8 :reference-edges 256
                  :reference-channels 16 :reference-candidates 8
                  :reference-events 3000
                  :calibration-trials {:predicted 34200 :burst 34500
                                       :anomaly 299700 :readout 34500
                                       :interval 36000 :cusum 15000}}
          s (runner/summary-artifact {:checks checks-all :counts counts})]
      (is (= #{:schema-version :c0-prereg-revision :contract-revision
               :contract-commit :contract-errata-commit :status :checks :counts}
             (set (keys s))))
      (is (not (contains? s :token-scan)))
      (is (= (set runner/check-keys) (set (keys (:checks s)))))
      (is (= :pass (:status s)))
      (is (empty? (timing-keys-in s)))
      (is (= :fail (:status (runner/summary-artifact
                             {:checks (assoc checks-all :row-5b false)
                              :counts counts}))))))
  (testing "rows exact top-level keys"
    (let [r11 {:checks {:predicted true :burst true :anomaly true
                        :readout true :interval true :cusum true
                        :cold-start true}}
          rows (runner/rows-artifact
                {:r5 {:checks {} :pass? true}
                 :r8 {:checks {} :pass? true}
                 :r11 r11
                 :ref {:counts {:columns 64 :regions 8 :edges 256 :channels 16
                                :candidates 8 :events 3000}}})]
      (is (= #{:schema-version :row-5b :row-8b :row-11b-summary
               :row-21b-reference}
             (set (keys rows))))
      (is (empty? (timing-keys-in rows)))))
  (testing "calibration exact vectors with per-seed :seed/:pass?"
    (let [all (synthetic-calibration-all)
          c1 (runner/calibration-artifact all)
          c2 (runner/calibration-artifact all)]
      (is (= #{:schema-version :predicted :burst :anomaly :readout :interval :cusum}
             (set (keys c1))))
      (doseq [k runner/calibration-conditions]
        (is (vector? (get c1 k)))
        (is (= 3 (count (get c1 k))))
        (doseq [row (get c1 k)]
          (is (number? (:seed row)))
          (is (boolean? (:pass? row)))
          (is (:pass? row) (str k " row should pass: " row))))
      (is (empty? (timing-keys-in c1)))
      (is (= (runner/canonical c1) (runner/canonical c2)))
      (let [bad (assoc-in all [:predicted :rows 0 :ece] 0.5)
            cb (runner/calibration-artifact bad)]
        (is (false? (get-in cb [:predicted 0 :pass?])))))))

(deftest perf-artifact-schema-timing-key-exemptions
  (let [p (runner/normalize-perf (synthetic-perf-raw))
        sing (:singleton p)
        ep (:epoch p)
        cp (:checkpoint p)]
    (is (= #{:schema-version :singleton :epoch :scaling :checkpoint}
           (set (keys p))))
    (is (= #{:n :median-ms :mean-ms :p99-ms :target-median-ms
             :target-p99-ms :pass?}
           (set (keys sing))))
    (is (= #{:n :median-ms :mean-ms :p99-ms :target-median-ms
             :target-p99-ms :pass?}
           (set (keys ep))))
    (is (= 2000 (:n sing)))
    (is (= 1000 (:n ep)))
    (is (= #{:bytes :median-ms :p99-ms :target-median-ms
             :target-max-bytes :pass?}
           (set (keys cp))))
    (is (not (contains? cp :mean-ms)))
    (is (not (contains? cp :n)))
    (is (= 6 (count (:scaling p))))
    (is (= 1000 (get-in p [:scaling 0 :state-bytes])))
    (doseq [row (:scaling p)]
      (is (= #{:case :seed :regions :channels :candidates :median-ms :mean-ms
               :p99-ms :state-bytes :edge-count :slot-count :pass?}
             (set (keys row))))
      (is (not (contains? row :n)))
      (is (pos? (:state-bytes row)))
      (is (:pass? row))))
    (testing "pass flags are recomputed from actual limits"
      (let [bad (-> (synthetic-perf-raw)
                    (assoc-in [:singleton :median-ms] 1.0)
                    (assoc-in [:epoch :p99-ms] 3.0)
                    (assoc-in [:checkpoint :median-ms] 60.0)
                    (assoc-in [:scaling 0 :max-degree] 99))
            pb (runner/normalize-perf bad)]
        (is (false? (get-in pb [:singleton :pass?])))
        (is (false? (get-in pb [:epoch :pass?])))
        (is (false? (get-in pb [:checkpoint :pass?])))
        (is (false? (get-in pb [:scaling 0 :pass?]))))))

(deftest deterministic-replay-artifacts
  (let [r5a (runner/row5b)
        r5b (runner/row5b)
        affa (runner/row8b-affinity)
        affb (runner/row8b-affinity)]
    (is (= (runner/canonical r5a) (runner/canonical r5b)))
    (is (= (runner/canonical affa) (runner/canonical affb)))
    (is (:pass? r5a))
    (is (:pass? affa))))

(deftest scaling-guard-accepts-sparse-arbiter-and-linear-bounds
  (let [r8 (bench/scaling-case 8 16 8 800)]
    (is (true? (:pass? r8))
        "R=8 scaling fixture satisfies sparse-arbiter, cap, linear-memory and final-state guards")
    (is (= 256 (:edge-count r8)))
    (is (= 24 (:slot-count r8)))
    (is (pos? (long (:state-bytes r8))))))

(deftest scaling-revision-3-schedule-r256-no-transitions
  (testing "Revision 3 active-region schedule keeps revisit gap <=128"
    (is (= [0 128] (vec (bench/scaling-active-regions 256 1))))
    (is (= [0] (vec (bench/scaling-active-regions 8 1))))
    (is (= [0] (vec (bench/scaling-active-regions 64 1)))))
  (testing "R=256 warmup100+timed200 has exact counts and zero structural epochs"
    (let [fx (bench/scaling-fixture 256 16 8 802)
          s (reduce (fn [st t] (st/commit st (bench/scaling-event 256 16 t)))
                    (:state fx) (range 1 301))]
      (is (= 2048 (count (:columns s))))
      (is (= 256 (count (:regions s))))
      (is (= 8192 (count (:edges (:affinity s)))))
      (is (= 272 (count (:slots (:codespace s)))))
      (is (= [0 0] [(:region-map-epoch s 0) (:output-epoch s 0)]))
      (is (empty? (:ledger s))))))
