(ns holon.test-runner
  (:require [clojure.test :as t]
            [holon.store-test]
            [holon.sqlite-test]
            [holon.sdr-test]
            [holon.spiking-test]
            [holon.columns.temporal-memory-test]
            [holon.sequence-bench-test]))

(def test-namespaces
  '[holon.store-test
    holon.sqlite-test
    holon.sdr-test
    holon.spiking-test
    holon.columns.temporal-memory-test
    holon.sequence-bench-test])

(defn -main [& _]
  (let [{:keys [fail error]} (apply t/run-tests test-namespaces)]
    (System/exit (if (zero? (+ fail error)) 0 1))))
