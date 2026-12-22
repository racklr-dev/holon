(ns holon.bench.cross-domain-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.bench.cross-domain :as bench]))

(deftest code-graph-and-market-adapters-pass
  (let [result (bench/run-all)]
    (doseq [gate [:code-dependency-geometry :market-regime-retrieval]]
      (is (true? (get-in result [:checks gate])) (str gate)))
    (testing "adapter inputs remain generic cells, events and outcomes"
      (is (every? integer? (get-in result [:code :cells])))
      (is (pos? (get-in result [:code :propagated-events])))
      (is (<= (get-in result [:code :scanned]) 256))
      (is (<= (get-in result [:market :scanned]) 256))
      (is (< (get-in result [:code :log-loss])
             (get-in result [:code :wrong-subsystem-log-loss])))
      (is (< (get-in result [:market :log-loss])
             (get-in result [:market :wrong-regime-log-loss]))))))

(deftest cross-domain-report-is-deterministic
  (is (= (bench/run-all) (bench/run-all))))
