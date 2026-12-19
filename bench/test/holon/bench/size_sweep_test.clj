(ns holon.bench.size-sweep-test
  (:require [clojure.test :refer [deftest is]]
            [holon.bench.size-sweep :as ss]))

(deftest sequence-trial-reports-accuracy-and-telemetry
  (let [r (ss/sequence-trial {:columns 32 :cells-per-column 4} 1 :epochs 6)]
    (is (contains? (:metrics r) :accuracy))
    (is (<= 0.0 (:accuracy (:metrics r)) 1.0))
    (is (= :temporal-memory (get-in r [:snapshot :kind])))
    (is (pos? (:live-synapses (:metrics r))))
    (is (pos? (:state-bytes r))))
  (let [r1 (ss/sequence-trial {:columns 64 :cells-per-column 4} 2 :epochs 4)
        r2 (ss/sequence-trial {:columns 64 :cells-per-column 4} 2 :epochs 4)]
    (is (= (:metrics r1) (:metrics r2)) "seeded trial deterministic")))

(deftest association-trial-reports-pattern-separation-and-utilization
  (let [r (ss/association-trial {:columns 32} 1 :epochs 3 :patterns 4)]
    (is (<= 0 (long (:distinct-patterns (:metrics r))) 4))
    (is (>= (double (:pattern-entropy (:metrics r))) 0.0))
    (is (= :spatial-pooler (get-in r [:snapshot :kind])))))

(deftest entry-health-predicate-rejects-unhealthy-snapshots
  (let [healthy {:temporal-memory {:kind :temporal-memory
                                   :activity {:burst-rate 0.1 :prediction-accuracy 0.9}
                                   :live-cells 100 :used-cells 20 :unused-cells 80
                                   :dead-cells 0
                                   :connections {:basal {:segments {:synapse-cap-bounded? false}}}}}
        unhealthy (assoc-in healthy [:temporal-memory :activity :burst-rate] 0.9)]
    (is (true? (ss/entry-healthy? {:full-snapshots [healthy]})))
    (is (false? (ss/entry-healthy? {:full-snapshots [unhealthy]})))
    (is (false? (ss/entry-healthy? {:full-snapshots []})))))

(deftest sweep-summary-and-recommendation
  (let [configs [{:size 128 :columns 32 :cells-per-column 4}
                 {:size 256 :columns 64 :cells-per-column 4}]
        res (ss/run-sequence-sweep {:configs configs :seeds [1 2] :epochs 2})]
    (is (= :sequence-size-sweep (:kind res)))
    (is (= 4 (count (get-in res [:sweep :results]))))
    (is (= :sweep-summary (get-in res [:summary :kind])))
    (is (= :capacity-recommendation (get-in res [:recommendation :kind])))
    (is (contains? (:comparisons (:summary res))
                   (pr-str (sorted-map :cells-per-column 4 :columns 32 :size 128)))))
  (let [res (ss/run-association-sweep
             {:configs [{:size 32 :columns 32} {:size 64 :columns 64}]
              :seeds [1] :epochs 1 :patterns 4})]
    (is (= :association-size-sweep (:kind res)))
    (is (= 2 (count (get-in res [:sweep :results]))))))
