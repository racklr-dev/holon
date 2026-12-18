(ns holon.test-runner
  (:require [clojure.test :as t]
            [holon.store-test]
            [holon.sqlite-test]
            [holon.sdr-test]
            [holon.encoders-test]
            [holon.spiking-test]
            [holon.readout-test]
            [holon.columns.temporal-memory-test]
            [holon.columns.connections-test]
            [holon.columns.checkpoint-test]
            [holon.columns.metrics-test]
            [holon.sequence-bench-test]
            [holon.memory.delta-test]
            [holon.memory.gla-test]
            [holon.experts.blend-test]
            [holon.model.hybrid-test]
            [holon.lattice.ledger-test]
            [holon.lattice.calibrate-test]
            [holon.lattice.eval-test]
            [holon.lattice.kernels-test]
            [holon.lattice.model-test]
            [holon.lattice.parallel-test]
            [holon.lattice.store-test]
            [holon.lattice.routing-test]
            [holon.scope.discover-test]
            [holon.scope.runtime-test]
            [holon.model.unified-test]
            [holon.controller-test]
            [holon.eval.suite-test]
            [holon.layout-test]
            [holon.agent.features-test]
            [holon.agent.value-test]
            [holon.agent.policy-test]
            [holon.agent.credit-test]
            [holon.agent.toys-test]
            [holon.agent.curves-test]
            [holon.agent.modulators-test]
            [holon.agent.goals-test]
            [holon.agent.preference-test]
            [holon.agent.attention-test]
            [holon.agent.loop-test]))

(def test-namespaces
  '[holon.store-test
    holon.sqlite-test
    holon.sdr-test
    holon.encoders-test
    holon.spiking-test
    holon.readout-test
    holon.columns.temporal-memory-test
    holon.columns.connections-test
    holon.columns.checkpoint-test
    holon.columns.metrics-test
    holon.sequence-bench-test
    holon.memory.delta-test
    holon.memory.gla-test
    holon.experts.blend-test
    holon.model.hybrid-test
    holon.lattice.ledger-test
    holon.lattice.calibrate-test
    holon.lattice.eval-test
    holon.lattice.kernels-test
    holon.lattice.model-test
    holon.lattice.parallel-test
    holon.lattice.store-test
    holon.lattice.routing-test
    holon.scope.discover-test
    holon.scope.runtime-test
    holon.model.unified-test
    holon.controller-test
    holon.eval.suite-test
    holon.layout-test
    holon.agent.features-test
    holon.agent.value-test
    holon.agent.policy-test
    holon.agent.credit-test
    holon.agent.toys-test
    holon.agent.curves-test
    holon.agent.modulators-test
    holon.agent.goals-test
    holon.agent.preference-test
    holon.agent.attention-test
    holon.agent.loop-test])

(defn -main [& _]
  (let [{:keys [fail error]} (apply t/run-tests test-namespaces)]
    (System/exit (if (zero? (+ fail error)) 0 1))))
