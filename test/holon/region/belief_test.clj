(ns holon.region.belief-test
  (:require [clojure.test :refer [deftest is]]
            [holon.region.belief :as belief]))

(deftest c0-skeleton
  (is (fn? belief/update-node)))
