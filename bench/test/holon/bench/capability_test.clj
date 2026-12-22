(ns holon.bench.capability-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.bench.capability :as bench]))

(deftest primitive-capability-ladder-passes
  (let [result (bench/run-all)
        checks (:checks result)]
    (doseq [gate [:sp-aliasing :action-calibration :delayed-preference
                  :beyond-horizon :expected-absence :beyond-capacity]]
      (is (true? (get checks gate)) (str gate)))
    (testing "mechanistic evidence is reported"
      (is (= 1 (get-in result [:aliasing :splits])))
      (is (< (get-in result [:calibration :learned-log-loss])
             (get-in result [:calibration :uniform-log-loss])))
      (is (= 12 (get-in result [:horizon :distance])))
      (is (pos? (get-in result [:absence :missing-penalty])))
      (is (= 20 (get-in result [:lifecycle :cycles]))))))

(deftest capability-report-is-deterministic
  (is (= (bench/run-all) (bench/run-all))))
