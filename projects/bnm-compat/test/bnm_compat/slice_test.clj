(ns bnm-compat.slice-test
  (:require [bnm-compat.compare :as cmp]
            [bnm-compat.slice :as slice]
            [bnm-compat.test-util :as tu]
            [bnm-scenario.interp :as interp]
            [bnm-scenario.slice :as gen]
            [bnm.store :as bstore]
            [clojure.test :refer [deftest is testing]]))

(deftest newsroom-like-slice-parity-and-metrics
  (let [scenario (gen/scenario)
        expected (tu/read-edn (tu/fixture "slice-parity.edn"))
        actual (interp/run scenario (bstore/memory-store))
        d (cmp/diff expected actual 1e-9)]
    (is (= "slice" (:scenario actual)))
    (is (= 17 (count (:steps actual))))
    (is (empty? d)
        (str "slice parity diffs: " (pr-str (vec (take 8 d)))))
    (is (< (cmp/max-number-diff expected actual) 1e-9))
    (testing "eight quarterly origin outlooks and closed-period records"
      (is (= 8 (count (filter #(= :outlook (:op %)) (:steps actual)))))
      (is (<= 6 (count (filter #(and (= :record (:op %)) (seq (:record %)))
                               (:steps actual)))))))
  (testing "metrics report is deterministic and matches the committed artifact"
    (let [r (slice/report)
          expected (tu/read-edn (tu/results "slice-report.edn"))
          d (cmp/diff expected r 1e-9)]
      (is (= 8 (:quarters r)))
      (is (= [218 219 220 221 222 223 224 225] (:periods r)))
      (is (empty? d) (str "slice report diffs: " (pr-str (vec (take 8 d)))))
      (is (= (slurp (tu/results "slice-report.txt"))
             (slice/format-report r)))
      (is (pos? (get-in r [:metrics :all :n])))
      (is (pos? (get-in r [:metrics :regime :n])))
      (is (pos? (get-in r [:metrics :quiet :n])))
      (is (= 0 (get-in r [:metrics :quiet :calibration :positives]))
          "quiet-week periods have no escalation positives")
      (is (pos? (get-in r [:metrics :regime :calibration :positives]))
          "regime-shift periods carry the escalation positives"))))
