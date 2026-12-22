(ns holon.bench.episodic-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.bench.episodic :as bench]))

(deftest retrieval-and-regime-gates-pass
  (let [result (bench/run-all)
        checks (:checks result)]
    (doseq [gate [:return-after-500 :wing-disambiguation :regime-flip]]
      (is (true? (get checks gate)) (str gate)))
    (testing "bounded retrieval and stale-memory telemetry"
      (is (<= (get-in result [:return :scanned]) 256))
      (is (<= (get-in result [:corridors :loaded]) 32))
      (is (< (get-in result [:regime :stale-weight]) 0.02))
      (is (pos? (get-in result [:regime :epoch])))
      (is (number? (get-in result [:metrics :p99-ms]))))))

(deftest episodic-report-is-deterministic
  (let [a (bench/run-all)
        b (bench/run-all)
        stable #(-> % (dissoc :metrics) (update :return dissoc :p99-ms))]
    (is (= (stable a) (stable b)))))
