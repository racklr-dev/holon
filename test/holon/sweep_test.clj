(ns holon.sweep-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.sweep :as sweep]
            [holon.telemetry :as tel]))

(deftest grid-expansion-is-deterministic-and-ordered
  (is (= [{:a 1 :b 10} {:a 1 :b 20} {:a 2 :b 10} {:a 2 :b 20}]
         (sweep/grid-configs (array-map :a [1 2] :b [10 20]))))
  (is (= [{:a 1} {:a 2}]
         (sweep/grid-configs [[:a [1 2]]])))
  (is (= [{}] (sweep/grid-configs {}))))

(deftest sweep-runs-seeds-and-records-metrics-telemetry-timing
  (let [calls (atom [])
        sw (sweep/run-sweep
            {:grid (array-map :size [1 2] :bias [0])
             :seeds [1 2]
             :run-fn (fn [config seed]
                       (swap! calls conj [config seed])
                       {:metrics {:reward (+ (double (:size config))
                                             (* 0.1 (double seed)))}
                        :telemetry {:state-bytes 42}
                        :state-bytes 42
                        :snapshot {:x (long-array 2)}})})
        sum (sweep/summarize-sweep sw {:primary-metric :reward
                                       :metrics [:reward]
                                       :seed 7 :reps 50
                                       :healthy-fn (fn [_] true)})
        rec (sweep/capacity-recommendation sum)]
    (is (= :sweep (:kind sw)))
    (is (= 4 (count (:results sw))))
    (is (= [[{:size 1 :bias 0} 1] [{:size 1 :bias 0} 2]
            [{:size 2 :bias 0} 1] [{:size 2 :bias 0} 2]]
           @calls))
    (is (every? #(contains? % :elapsed-ms) (:results sw)))
    (is (= :sweep-summary (:kind sum)))
    (is (= 2 (count (:configs sum))))
    (is (true? (get-in sum [:comparisons (pr-str (sorted-map :bias 0 :size 1))
                           :baseline?])))
    (is (= :capacity-recommendation (:kind rec)))
    (is (= {:size 2 :bias 0} (get-in rec [:recommended :config]))
        "best-performing config is selected when smaller is strictly worse")
    (let [runs (sweep/sweep->report-runs sw sum)]
      (is (= 2 (count runs)))
      (is (every? #(contains? % :summary) runs))
      (is (every? #(map? (:latency-ms %)) runs))
      (is (every? #(contains? (:latency-ms %) :p50) runs)))))

(deftest non-inferiority-and-healthy-headroom-selection
  (let [sw {:schema-version 1 :kind :sweep
            :configs [{:size 1 :healthy true} {:size 2 :healthy false}
                      {:size 4 :healthy true}]
            :seeds [1 2 3]
            :results
            (vec
             (for [[cfg vals] [[{:size 1 :healthy true} [1.0 1.0 1.0]]
                               [{:size 2 :healthy false} [10.0 10.0 10.0]]
                               [{:size 4 :healthy true} [1.1 1.0 0.9]]]
                   [i v] (map-indexed vector vals)]
               {:schema-version 1 :kind :sweep-result :config cfg :seed (inc i)
                :metrics {:reward v} :state-bytes 10 :elapsed-ms 1.0
                :result {}}))}
        sum (sweep/summarize-sweep sw {:primary-metric :reward
                                       :metrics [:reward]
                                       :seed 7 :reps 50
                                       :healthy-fn #(:healthy %)})
        rec (sweep/capacity-recommendation sum)]
    (testing "baseline is config 1; unhealthy config 2 excluded even with high reward"
      (is (nil? (some #(= 2 (get-in % [:config :size])) (:candidates sum)))))
    (testing "smallest healthy non-inferior config is selected (baseline size 1)"
      (is (= 1 (get-in rec [:recommended :config :size]))))
    (testing "unhealthy baseline is skipped in favor of a healthy tied config"
      (let [sw-h (assoc sw :configs [{:size 1 :healthy false}
                                     {:size 2 :healthy false}
                                     {:size 4 :healthy true}])
            sum-h (sweep/summarize-sweep sw-h {:primary-metric :reward
                                               :metrics [:reward] :seed 7 :reps 50
                                               :healthy-fn #(:healthy %)})]
        (is (= 4 (-> (sweep/capacity-recommendation sum-h)
                     (get-in [:recommended :config :size]))))))
    (testing "smallest-tied breaks by size when multiple non-inferior candidates"
      (let [sw2 (assoc sw :configs [{:size 1 :healthy true} {:size 2 :healthy true}])
            results2 (vec (for [[cfg v] [[{:size 1 :healthy true} 1.0]
                                         [{:size 2 :healthy true} 1.0]]
                                s [1 2 3]]
                            {:config cfg :seed s :metrics {:reward v}
                             :state-bytes 10 :elapsed-ms 1.0}))
            sum2 (sweep/summarize-sweep (assoc sw :configs (:configs sw2) :results results2)
                                        {:primary-metric :reward :metrics [:reward]
                                         :seed 7 :reps 50
                                         :healthy-fn #(:healthy %)})]
        (is (= 1 (-> (sweep/capacity-recommendation sum2)
                     (get-in [:recommended :config :size]))))))))

(deftest entry-health-predicate-rejects-unhealthy-configs
    (let [healthy-tm {:kind :temporal-memory
                      :activity {:burst-rate 0.1 :prediction-accuracy 0.9}
                      :live-cells 100 :used-cells 20 :unused-cells 80
                      :dead-cells 0
                      :connections {:basal {:segments {:synapse-cap-bounded? false}}}}
          unhealthy-tm (-> healthy-tm
                           (assoc :used-cells 95 :unused-cells 5)
                           (assoc-in [:activity :burst-rate] 0.9))
          sw {:schema-version 1 :kind :sweep
              :configs [{:size 1} {:size 2} {:size 4}]
              :seeds [1 2 3]
              :results
              (vec
               (for [[cfg tm v] [[{:size 1} healthy-tm 1.0]
                                 [{:size 2} unhealthy-tm 10.0]
                                 [{:size 4} healthy-tm 1.0]]
                     s [1 2 3]]
                 {:config cfg :seed s :metrics {:reward v}
                  :state-bytes 10 :elapsed-ms 1.0
                  :snapshot (:temporal-memory tm)
                  :snapshots {:temporal-memory tm}}))}
          sum (sweep/summarize-sweep
               sw {:primary-metric :reward :metrics [:reward]
                   :seed 7 :reps 50
                   :entry-healthy-fn
                   #(tel/healthy-snapshots? (:full-snapshots %))
                   }) ]
      (is (false? (get (:healthy sum) (pr-str (sorted-map :size 2)))))
      (is (true? (get (:healthy sum) (pr-str (sorted-map :size 1)))))
      (is (not-any? #(= 2 (get-in % [:config :size])) (:candidates sum)))))
