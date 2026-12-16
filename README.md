# Holon

A sparse predictive lattice of interacting models: an alternative to the monolithic Transformer LLM, in Jolt.

The design is in [docs/PROPOSAL.md](docs/PROPOSAL.md). Implementation is moving through the phases; the test suite covers everything below.

## Layout

**Phase 0 — foundation**
- `holon.store` — `ModelStore` protocol, memory store, deterministic binary file store, packed little-endian double arrays (from `bayesian-news-model`'s `bnm.store`).
- `holon.store.sqlite` — live SQLite host (`model_parts`, `model_nodes`, WAL, one transaction per write; newsroom's world-model pattern).
- `holon.rng`, `holon.sdr` — SplitMix64 PRNG and sparse distributed representations.

**Phase 1 — sparse sequence core**
- `holon.encoders` — scalar encoder (sliding window of `w` contiguous bits) and date-time encoder (weekday block + time-of-day scalar + weekend flag).
- `holon.columns.temporal-memory`, `holon.columns.connections` — `ApicalTiebreakPairMemory` / `ApicalTiebreakSequenceMemory` ported from `htmresearch`, with cell-death fault injection. Connections are flat primitive arrays with presynaptic posting lists; overlap computation and index scans are `jolt.native` regions.
- `holon.columns.checkpoint` — save/restore a temporal memory through any `ModelStore` row, bit-exact continuation.
- `holon.readout` — online softmax classifier over sparse inputs (Cui, Ahmad & Hawkins 2016, eqs. 3.6–3.8), tested on next-symbol prediction from temporal-memory predictions.
- `holon.bench.sequences` — high-order noisy sequence stream from `sequence_simulations.py`.
- Tests: all shared `sequence_memory_test_base.py` cases (B1, B3–B9, B11, H1–H5, H9, H10), apical-tiebreak pair tests, and benchmark tests T1/T2 (online learning, rule-switch recovery, branching predictions, 60% cell-death drop and recovery; 40% death shows little effect as htmresearch reports).

**Phase 2 — spiking + compressed memory + blending (foundations)**
- `holon.spiking` — SpikingBrain adaptive-threshold spiking, binary/ternary/bidirectional-bitwise/two's-complement spike coding, and event-driven `spike-accumulate` matching dense linear layers exactly while skipping zero spikes.
- `holon.memory.delta` — gated delta-rule compressed associative memory (constant-size state, local test-time writes, decay/forgetting).
- `holon.experts.blend` — log-space evidence-weighted online pooling of expert distributions with discount and tempering (noise experts shrink to zero weight).

**Phase 3 — Bayesian lattice (foundations)**
- `holon.lattice.model` — lattice of interacting dynamic-GLM nodes (self, parent, neighbour sources; fast/slow histories; online EM with forgetting under Gamma priors; projection below criticality; Monte Carlo forecasts via `augur.math`). Adapted from `bnm.model` to arbitrary channels/scopes.
- `holon.lattice.ledger` — write-only forecast ledger with Brier/log-loss scoring and calibration bins.
- `holon.bench.hawkes` — synthetic coupled multi-channel Hawkes worlds.
- Tests: learns neighbour excitation and beats climatology (nested against a flat model), noise neighbour shrinks and does not help, parent context improves a child's forecasts, base-rate shifts are tracked, forecasts well-formed/deterministic, ledger scoring invariants.

Not yet implemented: compressed-memory gradient training / small LM runs, bottom-up child-composition blending in the lattice, TM-spiking hybrid wiring, online scope discovery. See the proposal for the full plan.

## Run tests

```sh
jolt -M:test
# or
jolt test
```

## Sources and licenses

Algorithm ports carry their origins in namespace docstrings; see `THIRD_PARTY_NOTICES.md`. `htmresearch` / NuPIC and `bayesian-news-model` are AGPL-3.0; `SpikingBrain` is its own upstream license.
