# Third-party sources

Holon ports algorithms, data layouts and tests from existing projects. Their licenses cover the ported code and tests.

## htmresearch / NuPIC (Numenta, AGPL-3.0)

`src/holon/columns/temporal_memory.clj` and `src/holon/columns/connections.clj` port `htmresearch/algorithms/apical_tiebreak_temporal_memory.py` and the `SparseMatrixConnections` behaviour it relies on. `test/holon/columns/temporal_memory_test.clj` ports cases from `htmresearch/support/shared_tests/sequence_memory_test_base.py` and `apical_tiebreak_test_base.py`. `bench/src/holon/bench/sequences.clj` ports the high-order sequence generator from `htmresearch/projects/sequence_learning/sequence_simulations.py`, and `test/holon/sequence_bench_test.clj` follows the experiments in Cui, Ahmad and Hawkins (2016), *Neural Computation* 28(11):2474-2504.

## SpikingBrain-7B (BICLab)

`src/holon/spiking.clj` ports adaptive-threshold spiking from `hf_7B_model` and `W8ASpike/quant_linear.py:dynamic_spikes`, and binary, ternary and bitwise spike coding from `W8ASpike/Int2Spike/neuron.py`. `test/holon/spiking_test.clj` follows `Int2Spike/test.py`.


## Comportex (htm-community, AGPL-3.0)

`src/holon/columns/spatial_pooler.clj` ports the spatial pooler mechanics from `org.nfrac.comportex` (`topography.cljc`, `inhibition.cljc`, `homeostasis.cljc`, `synapses.cljc` proximal graph/segment alterations and the spatial-pooling pieces of `layer.cljc` and `layer/params.cljc`), adapted to Jolt primitive arrays over `holon.columns.connections` with native overlap and global top-k inhibition kernels. `test/holon/columns/spatial_pooler_test.clj` adapts the spatial-pooling acceptance checks from `test/org/nfrac/comportex/spatial_pooling_test.cljc` (deterministic input generator and no `clojure.spec`/`test.check` dependencies), plus determinism, checkpoint and helper tests. Provenance is also noted in the namespace docstring. The existing temporal-memory learning rule remains the htmresearch apical-tiebreak port, not comportex's older single-winner TM.

## bayesian-news-model (Apache-2.0)

Design provenance for the lattice, store and backtest pieces is the sibling checkout `bayesian-news-model` (Apache-2.0); paths and commands refer to it via `BNM_DIR` or a sibling checkout. `holon.lattice.model` adapts the dynamic-GLM node/online-EM design of `bnm.model` to arbitrary channels and scopes; `holon.store` follows the deterministic binary store layout of `bnm.store`; `holon.lattice.eval` follows the reference evaluation contract and scoring rows/benchmarks of `bnm.eval` (validated by the Stage 2 D3 parity run); `holon.lattice.track` and `holon.lattice.calibrate` mirror the corresponding `bnm.track` and `bnm.calibrate` state/calibration semantics. The `scripts/bnm-ab` harness runs bnm from its external checkout read-only; its adapter code targets bnm's APIs and does not vendor bnm source. Source docstrings in `src/` stay project-name-free per the layout rule; this section records the origins.

## MicroPsi2 (MIT)

`holon.agent.modulators` ports `DoernerianEmotionalModulators` and `gentle_sigmoid` from `joschabach/micropsi2` (`micropsi_core/nodenet/stepoperators.py`). `holon.agent.goals` implements homeostatic needs/urges/motives following Bach's published equations and the Keramati & Gutkin (2014, eLife, CC-BY) drive form, using `motivation_machine/model/needs.py` only as a semantics reference (no code ported).

## utilitai (MIT)

`holon.agent.curves` ports the scalar response curves (`linear`, `inverse-linear`, `quadratic`, `inverse-quadratic`, `logistic`, `exponential`, `smoothstep`, `is-gt-zero`, `is-le-zero`, `clamped`, `geometric-mean`) from `tingard/utilitai` `src/utilitai/curves.py`.

## godot-utility-ai (MIT)

`holon.agent.curves/keyframe` adapts the piecewise response-curve keyframe semantics from `Pennycook/godot-utility-ai` `addons/utility_ai/core/utility_ai_response_curve.gd` (MIT, Copyright (c) 2023 John Pennycook).

## pymdp (MIT)

`holon.agent.preference` ports the expected-utility formula (`calc_expected_utility`) and the mutual-information state information gain (`calc_states_info_gain` / `spm_MDP_G`) from `infer-actively/pymdp` `pymdp/legacy/control.py`.

## OpenCog attention / ECAN (AGPL-3.0 with linking exception)

`holon.agent.attention` adapts the economic attention network model (STI/LTI
currency, wages, rent collection, importance diffusion, Hebbian link
creation/updating, forgetting below the LTI floor, attentional focus and
goal bias) from `opencog/attention`: `WARentCollectionAgent.cc`,
`AFRentCollectionAgent.cc`, `WAImportanceDiffusionAgent.cc`,
`AFImportanceDiffusionAgent.cc`, `ImportanceDiffusionBase.cc`,
`RentCollectionBaseAgent.cc`, `HebbianCreationAgent.cc`,
`HebbianUpdatingAgent.cc`, `ForgettingAgent.cc`,
`attentionbank/bank/StochasticImportanceDiffusion.cc` and
`AttentionalFocusCB.cc`. It is a self-contained Clojure/Jolt implementation
of those equations, not a line-by-line C++ port.
