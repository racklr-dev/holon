(ns holon.region.calibration-test
  (:require [clojure.test :refer [deftest is]]
            [holon.region.calibration :as calibration]))

(deftest c0-skeleton
  (is (fn? calibration/ece10)))
