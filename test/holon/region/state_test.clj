(ns holon.region.state-test
  (:require [clojure.test :refer [deftest is]]
            [holon.region.state :as state]))

(deftest c0-skeleton
  (is (fn? state/make-state)))
