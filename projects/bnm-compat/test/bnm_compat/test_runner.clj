(ns bnm-compat.test-runner
  (:require [clojure.test :as t]
            [bnm-compat.adapter-test]
            [bnm-compat.parity-test]
            [bnm-compat.slice-test]
            [bnm-compat.snapshot-test]
            [bnm-compat.store-test]))

(def test-namespaces
  '[bnm-compat.adapter-test
    bnm-compat.parity-test
    bnm-compat.slice-test
    bnm-compat.snapshot-test
    bnm-compat.store-test])

(defn -main [& _]
  (let [{:keys [fail error]} (apply t/run-tests test-namespaces)]
    (System/exit (if (zero? (+ fail error)) 0 1))))
