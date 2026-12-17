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

**Phase 2 — spiking + compressed memory + blending + hybrid slice**
- `holon.spiking` — SpikingBrain adaptive-threshold spiking, binary/ternary/bidirectional-bitwise/two's-complement spike coding, and event-driven `spike-accumulate` matching dense linear layers exactly while skipping zero spikes.
- `holon.memory.delta` — gated delta-rule compressed associative memory (constant-size state, local test-time writes, decay/forgetting).
- `holon.memory.gla` — tiny trainable Gated Linear Attention block with causal depthwise convolution (kernel 3), q/k/v/state-gate projections, gated matrix state, SiLU output gate and readout; hand-written forward/backward, Adam, finite-difference gradient check over every parameter, `next-probs`, and a spiking-coded readout path (`spiking-readout`) validated against dense logits.
- `holon.experts.blend` — log-space evidence-weighted online pooling of expert distributions with discount and tempering (noise experts shrink to zero weight).
- `holon.model.hybrid` — vertical slice wiring the temporal-memory+readout expert, the delta-memory expert and optionally a pretrained GLA expert through the blend pool; on context-dependent sequences the pool shifts weight to TM and the hybrid beats the delta expert alone. An optional `:controller` restricts the active expert set per token by pool weight/uncertainty/cost (test: budget 1 keeps only the best expert and matches its accuracy).
- `holon.bench.lm`, `holon.bench.baselines` — real-text byte LM runner and Jolt bigram baseline; `bench/baselines_torch.py` provides matched-parameter Transformer and Mamba-lite reference baselines (external oracle, not runtime). Multi-seed results in [docs/LM-RESULTS.md](docs/LM-RESULTS.md): at 2,000 steps on 200 KB slices GLA v2 (7.3k params, seeds 1-2 mean) reaches 3.252 bpb on TinyStories and 4.178 on enwik8, beating bigram and matched Transformer, while Mamba-lite leads at 3.073 / 4.070.

**Phase 3 — Bayesian lattice**
- `holon.lattice.model` — lattice of interacting dynamic-GLM nodes (self, parent, neighbour sources; fast/slow histories; online EM with forgetting under Gamma priors; bottom-up child composition with learned `kappa` and loss-weighted blending; emergent parent features; projection below criticality; Monte Carlo forecasts via `augur.math`). Adapted from `bnm.model` to arbitrary channels/scopes.
- `holon.lattice.ledger` — write-only forecast ledger with Brier/log-loss scoring and calibration bins.
- `holon.lattice.calibrate` — online logistic recalibration in log-odds space, tested on overconfident synthetic forecasts.
- `holon.columns.metrics` — TM burst rate / predicted-active fraction feeding a lattice node channel (tested end-to-end).
- `holon.scope.discover` — online two-level scope discovery over SDRs (fine/coarse clusterers, allocate-on-novelty, centroid smoothing) and `scope->structure` turning discovered scopes into a lattice structure (coarse parents with fine children).
- `holon.controller` — active-set routing by relevance/uncertainty/cost, uncertainty-scaled internal sweeps, and persistent-surprise growth policy with budget; drives hybrid expert selection and lattice active-node routing (`holon.lattice.routing`).
- `holon.eval.suite` — nested and placebo evaluation over the forecast ledger (candidate link vs same model without it vs same model with a shifted placebo input); selection passes only if the nested gain is positive and beats the placebo gain.
- `holon.bench.hawkes` — synthetic coupled multi-channel Hawkes worlds.
- Tests: learns neighbour excitation and beats climatology (nested against a flat model), noise neighbour shrinks and does not help, parent context improves a child's forecasts, base-rate shifts are tracked, bottom-up children learn kappa ~ 1 and blend into the parent, emergent features exist only at parents, forecasts well-formed/deterministic, ledger and calibrator invariants, scope hierarchy, controller routing/growth, nested/placebo pass and fail cases.

Not yet implemented: larger/single-full-sequence real-text runs beyond 200 KB slices and 7k-parameter models; closing the remaining Mamba-lite gap in GLA (selective input-dependent transitions and higher state rank at matched params); creating lattice nodes dynamically at runtime as new scopes are discovered; unified streaming loop tying token prediction, scope growth and active-set routing together at scale. See the proposal for the full plan.

## Run tests

```sh
jolt -M:test
# or
jolt test
```

Small real-text LM runs: `scripts/fetch-lm-data.sh`, then `jolt -A:test -m holon.bench.lm` (see `docs/LM-RESULTS.md` for the matched baseline commands via `uv run --with torch`).

## Sources and licenses

Algorithm ports carry their origins in namespace docstrings; see `THIRD_PARTY_NOTICES.md`. `htmresearch` / NuPIC and `bayesian-news-model` are AGPL-3.0; `SpikingBrain` is its own upstream license.
