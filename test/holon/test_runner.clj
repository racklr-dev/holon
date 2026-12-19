(ns holon.test-runner
  (:require [clojure.test :as t]
            [holon.store-test]
            [holon.sqlite-test]
            [holon.sdr-test]
            [holon.encoders-test]
            [holon.spiking-test]
            [holon.rng-test]
            [holon.arrays-test]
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
            [holon.source-hygiene-test]
            [holon.agent.features-test]
            [holon.agent.value-test]
            [holon.agent.policy-test]
            [holon.agent.q-test]
            [holon.agent.arbiter-test]
            [holon.agent.credit-test]
            [holon.agent.toys-test]
            [holon.agent.curves-test]
            [holon.agent.modulators-test]
            [holon.agent.goals-test]
            [holon.agent.preference-test]
            [holon.agent.attention-test]
            [holon.agent.state-test]
            [holon.agent.robustness-test]
            [holon.agent.robustness-round2-test]
            [holon.agent.loop-test]
            [holon.spatial-test]
                        [holon.region.input-test]
            [holon.region.ids-test]
            [holon.region.state-test]
            [holon.region.affinity-test]
            [holon.region.lifecycle-test]
            [holon.region.codespace-test]
            [holon.region.provenance-test]
            [holon.region.calibration-test]
            [holon.region.belief-test]
            [holon.region.decision-test]
            [holon.region.bridge-test]
            [holon.region.checkpoint-test]
            [holon.region.cross-domain-test]
            [holon.spatial-online-test]
            [holon.replay-equivalence-test]
))

(def test-namespaces
  '[holon.store-test
    holon.sqlite-test
    holon.sdr-test
    holon.encoders-test
    holon.spiking-test
    holon.rng-test
    holon.arrays-test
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
    holon.source-hygiene-test
    holon.agent.features-test
    holon.agent.value-test
    holon.agent.policy-test
    holon.agent.q-test
    holon.agent.arbiter-test
    holon.agent.credit-test
    holon.agent.toys-test
    holon.agent.curves-test
    holon.agent.modulators-test
    holon.agent.goals-test
    holon.agent.preference-test
    holon.agent.attention-test
    holon.agent.state-test
    holon.agent.robustness-test
    holon.agent.robustness-round2-test
    holon.agent.loop-test
    holon.spatial-test
    holon.region.input-test
    holon.region.ids-test
    holon.region.state-test
    holon.region.affinity-test
    holon.region.lifecycle-test
    holon.region.codespace-test
    holon.region.provenance-test
    holon.region.calibration-test
    holon.region.belief-test
    holon.region.decision-test
    holon.region.bridge-test
    holon.region.checkpoint-test
    holon.region.cross-domain-test
    holon.spatial-online-test
    holon.replay-equivalence-test])

(def ^:private deferred-parked-timing-vars
  '[[holon.spatial-online-test latency-singleton-stream-and-linear-memory]])

(defn- defer-parked-timing!
  "CI-only: skip wall-clock timing assertions inside parked S1b-2 test files
  (user-deferred 3sh.27) until that branch lands. Local/default runs still
  execute them; parked files stay untouched."
  []
  (when (= "1" (System/getenv "HOLON_CI_DEFER_PARKED_TIMING"))
    (doseq [[ns-sym var-sym] deferred-parked-timing-vars]
      (println (str "CI deferred parked timing var (3sh.27/S1b-2): "
                    ns-sym "/" var-sym))
      (ns-unmap ns-sym var-sym))))

(defn -main [& _]
  (defer-parked-timing!)
  (let [{:keys [fail error]} (apply t/run-tests test-namespaces)]
    (System/exit (if (zero? (+ fail error)) 0 1))))
