(ns holon.region.cross-domain-test
  (:require [clojure.test :refer [deftest is]]
            [holon.bench.s1c-c0-fixtures :as fixtures]))

(deftest c0-skeleton
  (is (fn? fixtures/tokenized-adapter)))
