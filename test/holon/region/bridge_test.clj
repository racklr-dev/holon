(ns holon.region.bridge-test
  (:require [clojure.test :refer [deftest is]]
            [holon.region.bridge :as bridge]))

(deftest c0-skeleton
  (is (fn? bridge/valid-signal?)))
