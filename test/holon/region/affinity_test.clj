(ns holon.region.affinity-test
  (:require [clojure.test :refer [deftest is]]
            [holon.region.affinity :as affinity]))

(deftest c0-skeleton
  (is (fn? affinity/effective-a)))
