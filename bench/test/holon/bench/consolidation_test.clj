(ns holon.bench.consolidation-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.bench.consolidation :as bench]))

(deftest cold-start-consolidation-gates-pass
  (let [result (bench/run-all)
        checks (:checks result)]
    (is (= 20 (:seed-count result)))
    (is (= #{:full :wc-only :ungated :shuffled-replay}
           (set (keys (:arms result)))))
    (doseq [gate [:full-beats-wc-only :ungated-rejected :shuffled-rejected
                  :wing-b-retained :flip-recovery :bootstrap-intervals]]
      (is (true? (get checks gate)) (str gate)))
    (testing "metrics come from paired learned-model evaluations"
      (is (= 20 (count (get-in result [:samples :full]))))
      (is (every? #(<= 0.0 % 1.0)
                  (mapcat (fn [sample]
                            [(:trap-avoidance sample) (:tm-accuracy sample)
                             (:retention sample) (:recovery sample)])
                          (get-in result [:samples :full])))))))

(deftest consolidation-report-is-deterministic
  (is (= (bench/run-all) (bench/run-all))))
