(ns holon.region.lifecycle-test
  (:require [clojure.test :refer [deftest is]]
            [holon.region.lifecycle :as lifecycle]))

(deftest c0-skeleton
  (is (fn? lifecycle/placement-candidate)))
