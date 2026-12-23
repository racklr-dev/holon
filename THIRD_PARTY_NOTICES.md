# Third-party sources

Holon ports algorithms, data layouts and tests from existing projects. Their licenses cover the ported code and tests.

## htmresearch / NuPIC (Numenta, AGPL-3.0)

- `src/holon/columns/temporal_memory.clj` and `src/holon/columns/connections.clj` port `htmresearch/algorithms/apical_tiebreak_temporal_memory.py` and the `SparseMatrixConnections` behaviour it relies on.
- Its two-part segments (context and action, each with its own threshold and sample) follow `htmresearch/algorithms/single_layer_location_memory.py`, and `test/holon/columns/two_part_segments_test.clj` ports `tests/algorithms/apical_dependent_temporal_memory/adtm_sequence_memory_test.py`.
- `test/holon/columns/temporal_memory_test.clj` ports cases from `htmresearch/support/shared_tests/sequence_memory_test_base.py` and `apical_tiebreak_test_base.py`.
- `bench/src/holon/bench/sequences.clj` ports the high-order sequence generator from `htmresearch/projects/sequence_learning/sequence_simulations.py`, and `test/holon/sequence_bench_test.clj` follows the experiments in Cui, Ahmad and Hawkins (2016), *Neural Computation* 28(11):2474-2504.
- `src/holon/columns/location_module.clj` ports `ThresholdedGaussian2DLocationModule` from `htmresearch/algorithms/location_modules.py`, with parameters from `htmresearch/frameworks/location/path_integration_union_narrowing.py`; `test/holon/columns/location_module_test.clj` ports the movement test from `tests/regions/location_region_test.py`.
- `src/holon/columns/displacement.clj` ports `bind` and `unbind` from `projects/relational_memory/relational_memory_experiment.py`.
- `src/holon/columns/column_pooler.clj` ports `ColumnPooler` from `htmresearch/algorithms/column_pooler.py`, and `test/holon/columns/column_pooler_test.clj` ports cases from its two test files in `tests/algorithms`.
- `src/holon/columns/location_column.clj` ports `PIUNCorticalColumn` from `htmresearch/frameworks/location/path_integration_union_narrowing.py`, and its test ports the experiment and the perfect observer from `projects/union_path_integration`.

## SpikingBrain-7B (BICLab)

`src/holon/spiking.clj` ports adaptive-threshold spiking from `hf_7B_model` and `W8ASpike/quant_linear.py:dynamic_spikes`, and binary, ternary and bitwise spike coding from `W8ASpike/Int2Spike/neuron.py`. `test/holon/spiking_test.clj` follows `Int2Spike/test.py`.


## Comportex (htm-community, AGPL-3.0)

`src/holon/columns/spatial_pooler.clj` ports the spatial pooler mechanics from `org.nfrac.comportex` (`topography.cljc`, `inhibition.cljc`, `homeostasis.cljc`, `synapses.cljc` proximal graph/segment alterations and the spatial-pooling pieces of `layer.cljc` and `layer/params.cljc`), adapted to Jolt primitive arrays over `holon.columns.connections` with native overlap and global top-k inhibition kernels. `test/holon/columns/spatial_pooler_test.clj` adapts the spatial-pooling acceptance checks from `test/org/nfrac/comportex/spatial_pooling_test.cljc` (deterministic input generator and no `clojure.spec`/`test.check` dependencies), plus determinism, checkpoint and helper tests. Provenance is also noted in the namespace docstring. The existing temporal-memory learning rule remains the htmresearch apical-tiebreak port, not comportex's older single-winner TM.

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

## ViZDoom (MIT)

`demos/doom/sidecar/doom_env.py` drives ViZDoom (Farama Foundation, MIT
license) as an external Python process; ViZDoom is installed from PyPI and is
not vendored or linked into Holon. The bundled ViZDoom scenario configs
(`basic`, `health_gathering`, `defend_the_center`) and the Doom engine data
ship under their own licenses.

## pySaliencyMap (MIT)

`demos/doom/src/doom/pixels.clj` implements a lightweight tile-scale
saliency front-end for the D4 pixel stage: center-surround intensity contrast,
motion and edge energy over a downsampled gray tile grid, followed by a
winner-take-all attended tile set. The pyramid/center-surround normalization
and attended-tile selection are adapted from the saliency design of
`akisatok/pySaliencyMap` (MIT); the tile implementation is written from
scratch for Jolt and is not a line-by-line port.

## jolt-metrics (EPL-2.0, dev/quality tool only)

The opt-in quality check (`jolt quality`, `jolt metrics-report`,
`jolt metrics-baseline`) uses
[`jlt-commons/jolt-metrics`](https://github.com/jlt-commons/jolt-metrics)
v0.9.0, sha `115a84112afa2ad55a24dce0708383856fbe1061`, under the Eclipse
Public License 2.0. It is not a runtime dependency of Holon and is not
loaded by the normal test suites; only `deps.edn`'s opt-in `:metrics` and
`:quality` aliases reference it.

## dodeca / A5 / DGGAL (Apache-2.0; BSD-3 authalic conversion)

`holon.spatial` uses `io.github.jlt-commons/dodeca` v0.1.4 (sha
`ef23763cd1f59437cbe26c2a628ebcba89842b14`) as the A5 dodecahedral discrete
global grid address space. dodeca is Copyright (c) A5 contributors, licensed
under the Apache License, Version 2.0, and ports A5
(https://github.com/felixpalmer/a5, commit
8af4c27e701efdf46abcb2f9c1595769f85ec637, Apache-2.0). Its authalic latitude
conversion (`dodeca.projections.authalic`) adapts `applyCoefficients` from
DGGAL (authalic.ec), Copyright (c) 2014-2025 Ecere Corporation, BSD 3-Clause
License. The full dodeca NOTICE and LICENSE are retained with the dependency;
this notice records attribution per the dodeca NOTICE.
