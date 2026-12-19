(ns holon.region.checkpoint-test
  (:require [clojure.test :refer [deftest is]]
            [holon.region.checkpoint :as checkpoint]))

(deftest c0-skeleton
  (is (fn? checkpoint/encode)))
