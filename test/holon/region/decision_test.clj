(ns holon.region.decision-test
  (:require [clojure.test :refer [deftest is]]
            [holon.region.decision :as decision]))

(deftest c0-skeleton
  (is (fn? decision/inert-advance)))
