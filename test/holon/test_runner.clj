(ns holon.test-runner
  (:require [clojure.test :as t]
            [holon.store-test]
            [holon.sqlite-test]
            [holon.sdr-test]
            [holon.encoders-test]
            [holon.spiking-test]
            [holon.readout-test]
            [holon.columns.temporal-memory-test]
            [holon.columns.checkpoint-test]
            [holon.sequence-bench-test]
            [holon.memory.delta-test]
            [holon.experts.blend-test]
            [holon.lattice.ledger-test]
            [holon.lattice.model-test]))

(def test-namespaces
  '[holon.store-test
    holon.sqlite-test
    holon.sdr-test
    holon.encoders-test
    holon.spiking-test
    holon.readout-test
    holon.columns.temporal-memory-test
    holon.columns.checkpoint-test
    holon.sequence-bench-test
    holon.memory.delta-test
    holon.experts.blend-test
    holon.lattice.ledger-test
    holon.lattice.model-test])

(defn -main [& _]
  (let [{:keys [fail error]} (apply t/run-tests test-namespaces)]
    (System/exit (if (zero? (+ fail error)) 0 1))))
