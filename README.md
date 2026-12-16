# Holon

A sparse predictive lattice of interacting models: an alternative to the monolithic Transformer LLM, in Jolt.

The design is in [docs/PROPOSAL.md](docs/PROPOSAL.md). This repository is being built in phases. Phase 0 (store, harness pieces) and the main body of Phase 1 (sparse sequence core, spiking coding, ported tests and benchmark tests) are in place.

Implementation notes:
- Connections are array-backed (segments/synapses in flat primitive arrays, linked per segment and with presynaptic posting lists); overlap computation and index scans are `jolt.native` regions, JIT-compiled in dev/test and C-compiled by `jolt build`.
- Temporal memory ports `ApicalTiebreakPairMemory` / `ApicalTiebreakSequenceMemory` plus `kill-cells!` fault injection.
- Benchmark tests port `sequence_simulations.py` high-order streams (online learning, rule-switch recovery) and branching sequences, with accuracy gates reflecting the stream's random-vector ceiling.
- Not ported yet: shared test cases B3/B4/B6/H1/H4/H5/H9/H10; online readout/decoder, scalar/date encoders, checkpointing a TM through `ModelStore`, lattice nodes. Next phases per the proposal.

## Status

- `holon.store` — `ModelStore` protocol, memory store, binary file store; `holon.store.sqlite` maps it onto SQLite (`model_parts`, `model_nodes`). Ported from `bayesian-news-model`'s `bnm.store`.
- `holon.rng`, `holon.sdr` — deterministic PRNG, SDR overlap/union/intersection/random codes.
- `holon.spiking` — adaptive-threshold spiking and binary/ternary/bitwise spike coding, ported from SpikingBrain's `W8ASpike` and `Int2Spike`.
- `holon.columns.temporal-memory` — apical-tiebreak temporal memory (pair and sequence modes) with fault tolerance (cell killing), ported from `htmresearch`'s `ApicalTiebreakTemporalMemory`.

## Run tests

```sh
jolt -M:test
# or
jolt test
```

## Sources and licenses

Algorithm ports carry their origins in namespace docstrings. `htmresearch` / NuPIC code is AGPL-3.0 (Numenta); `SpikingBrain` is its own license (see the upstream repositories); `bayesian-news-model` is the Jolt reference for the store and lattice patterns.
