(ns holon.region.input-test
  (:require [clojure.test :refer [deftest is]]
            [holon.region.input :as input]))

(deftest c0-skeleton
  (is (fn? input/validate-event)))
