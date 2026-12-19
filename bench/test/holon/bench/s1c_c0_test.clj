(ns holon.bench.s1c-c0-test
  (:require [clojure.test :refer [deftest is]]
            [holon.bench.s1c-c0-fixtures :as fixtures]
            [holon.bench.s1c-c0-calibration :as cal]
            [holon.bench.s1c-c0-bench :as bench]))

(deftest c0-bench-skeleton
  (is (fn? fixtures/col-window-boundary))
  (is (fn? cal/predicted-stream))
  (is (fn? bench/reference-fixture)))
