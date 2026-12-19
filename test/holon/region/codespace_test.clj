(ns holon.region.codespace-test
  (:require [clojure.test :refer [deftest is]]
            [holon.region.codespace :as codespace]))

(deftest c0-skeleton
  (is (fn? codespace/outcome-slot)))
