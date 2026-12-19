(ns holon.region.ids-test
  (:require [clojure.test :refer [deftest is]]
            [holon.region.ids :as ids]))

(deftest c0-skeleton
  (is (fn? ids/col-id)))
