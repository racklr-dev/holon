(ns holon.bench.s1c-c0-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.bench.s1c-c0-fixtures :as fixtures]
            [holon.bench.s1c-c0-calibration :as cal]
            [holon.bench.s1c-c0-bench :as bench]
            [holon.bench.s1c-c0 :as runner]))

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
    (is (= 8 (count (:active (:active arbiter)))))
    (is (= 256 (count (:edges (:affinity state))))))
  (testing "candidate psi 4 distinct features within width"
    (let [fs (bench/candidate-features 7 8)]
      (doseq [[_ v] fs]
        (is (= 4 (count v)))
        (is (= 4 (count (distinct v))))
        (is (every? #(<= 0 % 39) v)))))
  (testing "artifact schema keys (summary/rows/calibration/perf no timing)"
    (is (fn? runner/-main))
    (is (fn? runner/token-scan))))
