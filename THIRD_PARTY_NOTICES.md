# Third-party sources

Holon ports algorithms, data layouts and tests from existing projects. Their licenses cover the ported code and tests.

## htmresearch / NuPIC (Numenta, AGPL-3.0)

`src/holon/columns/temporal_memory.clj` and `src/holon/columns/connections.clj` port `htmresearch/algorithms/apical_tiebreak_temporal_memory.py` and the `SparseMatrixConnections` behaviour it relies on. `test/holon/columns/temporal_memory_test.clj` ports cases from `htmresearch/support/shared_tests/sequence_memory_test_base.py` and `apical_tiebreak_test_base.py`. `src/holon/bench/sequences.clj` ports the high-order sequence generator from `htmresearch/projects/sequence_learning/sequence_simulations.py`, and `test/holon/sequence_bench_test.clj` follows the experiments in Cui, Ahmad and Hawkins (2016), *Neural Computation* 28(11):2474-2504.

## SpikingBrain-7B (BICLab)

`src/holon/spiking.clj` ports adaptive-threshold spiking from `hf_7B_model` and `W8ASpike/quant_linear.py:dynamic_spikes`, and binary, ternary and bitwise spike coding from `W8ASpike/Int2Spike/neuron.py`. `test/holon/spiking_test.clj` follows `Int2Spike/test.py`.
