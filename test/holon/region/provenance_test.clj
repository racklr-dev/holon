(ns holon.region.provenance-test
  (:require [clojure.test :refer [deftest is]]
            [holon.region.provenance :as provenance]))

(deftest c0-skeleton
  (is (fn? provenance/analyze-provenance)))
