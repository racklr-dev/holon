# Holon

Holon is a sparse predictive lattice of interacting models, written in Jolt. It is an attempt at an alternative to the monolithic Transformer LLM: many small models feed each other, and sparse local learning does most of the work inside them.

The design notes live in [docs/PROPOSAL.md](docs/PROPOSAL.md). The test suite covers everything listed below.

## What is in the repo

### Storage and basics

- `holon.store`: the `ModelStore` protocol, an in-memory store, a deterministic binary file store, and packed little-endian double arrays, following `bnm.store` from bayesian-news-model.
- `holon.store.sqlite`: a live SQLite host using `model_parts` and `model_nodes` with WAL and one transaction per write, following newsroom's world-model store.
- `holon.rng`, `holon.sdr`: SplitMix64 PRNG and sparse distributed representations.

### Sequence memory

- `holon.encoders`: scalar encoder (a sliding window of `w` contiguous bits) and date-time encoder (weekday block, time-of-day scalar, weekend flag).
- `holon.columns.spatial-pooler`: proximal feed-forward spatial pooler ported from comportex (topography, global/local k-WTA inhibition, overlapping boosting/duty-cycle homeostasis, proximal permanence learning, growth/punish options, checkpointing). Uses native posting-list overlap and global top-k inhibition kernels; optional `:spatial-pooler` wiring in hybrid/unified projects the base symbol SDR through the learned pooler while default random-SDR paths stay unchanged. One proximal segment per column, no distal learning, and inert `:learn-threshold`/`:perm-stable-inc` compatibility options are validated/documented; for hybrid wiring choose `:activation-level` so `column-count * activation-level` reaches the TM activation threshold (6), e.g. 64 columns at 0.2 or 128 at 0.1 (default 0.02 gives only ~3 active columns at 128). Tests cover the adapted comportex spatial-pooling acceptance suite, determinism, checkpoint save/load and malformed checkpoint validation, inert-option validation, end-to-end SP-wired hybrid sequence learning, and a 1000-column/635-bit bench (~1.3 ms/step here).
- `holon.columns.temporal-memory`, `holon.columns.connections`: `ApicalTiebreakPairMemory` and `ApicalTiebreakSequenceMemory` ported from htmresearch, with cell-death fault injection. Connections are flat primitive arrays with presynaptic posting lists; overlap computation and index scans run as `jolt.native` regions. The hybrid/unified leader can feed an apical context SDR from past tokens or previous scope state (`:apical-input-size`, `:apical-source`; default off) to break basal ambiguity; see [UNIFIED-RESULTS.md](docs/UNIFIED-RESULTS.md).
- `holon.columns.checkpoint`: save and restore a temporal memory through a `ModelStore` row, continuing bit-exact.
- `holon.readout`: online softmax classifier over sparse inputs (Cui, Ahmad and Hawkins 2016, eqs. 3.6-3.8). Tested on next-symbol prediction from temporal-memory predictions.
- `holon.bench.sequences`: the high-order noisy sequence stream from `sequence_simulations.py`.

The temporal-memory tests port every shared case from `sequence_memory_test_base.py` (B1, B3-B9, B11, H1-H5, H9, H10), the apical-tiebreak pair tests, and benchmark tests for online learning, rule-switch recovery, branching predictions, and cell-death drop and recovery. The 40% cell-death test uses a narrow-margin configuration (30 synapses against threshold 25), so it asserts a sharp drop in next-step prediction hits followed by recovery as the remaining cells relearn; the benchmark-stream test checks a 60% drop and recovery. With the benchmark parameters (sample 40, threshold 15) the 60% kill still leaves a hit fraction around 0.74, so tolerance depends on redundancy margin rather than being a fixed property of the port. Max-synapses-per-segment, zero-permanence synapse destruction and slot reuse, tie-breaking, and kill-cells replacement are covered directly.

### Compressed memory and experts

- `holon.spiking`: SpikingBrain adaptive-threshold spiking, binary/ternary/bidirectional-bitwise/two's-complement spike coding, and event-driven `spike-accumulate` that matches dense linear layers while skipping zero spikes.
- `holon.memory.delta`: gated delta-rule compressed associative memory with constant-size state, local test-time writes, and decay.
- `holon.memory.gla`: a tiny trainable Gated Linear Attention block with causal depthwise convolution (kernel 3), q/k/v/state-gate projections, gated matrix state, selective decay per key and value dimension, SiLU output gate, output RMSNorm and readout. Forward, backward and AdamW (decoupled weight decay on weight matrices only) are hand-written; gradients are checked against finite differences for every parameter. It also has `next-probs`, `score-stream` for whole-passage scoring without chunk resets, and a spiking-coded readout path (`spiking-readout`) checked against dense logits.
- `holon.experts.blend`: evidence-weighted online pooling of expert distributions in log space, with discount and tempering. Noise experts shrink to zero weight.
- `holon.model.hybrid`: the vertical slice. It wires the temporal-memory plus readout expert, the delta-memory expert, and optionally a pretrained GLA expert through the blend pool. On context-dependent sequences the pool shifts weight to temporal memory and the hybrid beats the delta expert alone. An optional `:controller` restricts the active expert set per token by pool weight, uncertainty and cost; with budget 1 it keeps only the best expert and matches its accuracy. Pool options `:pool-temper`/`:pool-discount` and optional TM apical context (`:apical-input-size`/`:apical-source`) are threaded through `hybrid-opts` and inherited by unified; defaults keep the previous behavior.

### Lattice and evaluation

- `holon.lattice.model`: a lattice of interacting dynamic-GLM nodes with self, parent and neighbour sources, fast and slow histories, online EM with forgetting under Gamma priors (default prior shares follow `bnm.model`: `:mu 0.8`, `:self-same 0.6`, `:parent-same 0.05`, `:neighbor-same 0.03` with matching cross shares, `:prior-weight 0.5`; with an L1 source-sparsity penalty, `:alpha-l1` default 1.0, so uninformative candidates shrink toward zero; it also shrinks weak/moderate true links, so lower it when graph magnitudes matter more), bottom-up child composition with a learned `kappa` and loss-weighted blending (sparse mode updates active/observed nodes plus descendants with zero observations for absent children, matching dense child sums and `predict-rates`), emergent parent features, projection below criticality, Monte Carlo forecasts through `augur.math` (one-step default unchanged; `:horizon > 1` simulates propagated histories, bottom-up blends, dispersion/fractional draws, optional `:shock`/`:level-noise`, returning period-total summaries, `:samples?` totals and `:paths?` per-bin paths) with outcome-driven online calibration (per-node/channel quasi-Poisson dispersion, fractional-observation zero-inflated Gamma exceedance calibration, and 10/90 log-residual quantile coverage bounds targeting nominal 80%; integer channels draw negative binomial/dispersion-scaled Poisson, `:coverage? true` and `:calib? true` defaults, calibration reads outcomes and the projected pre-update issued point rate only, never forecast samples), and per-node/channel dispersion-standardized residual CUSUM change detection with a timestamped regime flag and temporarily faster baseline level adaptation (defaults `:level-discount 0.96`, `:cusum-enabled true`, `:cusum-k 0.5`, `:cusum-h 4.5`, `:cusum-disp-power 1.0`, `:cusum-forget 0.98` so excitation learning is untouched, `:cusum-level-discount 0.3`; adaptive strength decays back to zero; disable with `:cusum-enabled false`; see [docs/UNIFIED-RESULTS.md](docs/UNIFIED-RESULTS.md)). It adapts `bnm.model` to arbitrary channels and scopes.
- `holon.lattice.ledger`: write-only forecast ledger with Brier and log-loss scoring and calibration bins.
- `holon.lattice.calibrate`: online logistic recalibration in log-odds space, tested on overconfident synthetic forecasts.
- `holon.lattice.routing`: controller-driven active-node selection for lattice models.
- `holon.columns.metrics`: temporal-memory burst rate and predicted-active fraction, tested as a channel feeding a lattice node.
- `holon.scope.discover`: online two-level scope discovery over SDRs with allocate-on-novelty and centroid smoothing. `scope->structure` turns discovered scopes into a lattice structure with coarse parents and fine children.
- `holon.scope.runtime`: streaming glue that creates lattice nodes as scopes are discovered. Coarse nodes are parents of fine nodes and both see the event's channel vector.
- `holon.model.unified`: one token stream tying token prediction, scope discovery and lattice nodes together. Each token runs the hybrid predictor (with optional controller active-set), creates any new scope nodes, and feeds the token's surprise to its scope node and coarse parent. Mixture temperature for the next token comes from emergent disagreement, the current token's normalized outcome surprise and growth; forecast values are not read back as state, though resolving a pending forecast against its later outcome can produce a coverage/miss score that feeds controller growth (see [docs/UNIFIED-RESULTS.md](docs/UNIFIED-RESULTS.md) for the D1 ablation). Smoke runs are in [docs/UNIFIED-RESULTS.md](docs/UNIFIED-RESULTS.md).
- `holon.controller`: active-set routing by relevance, uncertainty and cost, plus uncertainty-scaled internal sweeps and a persistent-surprise growth policy with a budget. It drives hybrid expert selection and lattice active-node routing.
- `holon.eval.suite`: nested and placebo evaluation over the forecast ledger. A candidate link is compared with the same model without it and with the same model using a time-shifted placebo input. The link passes only if its nested gain exceeds `1e-4` Brier and beats the placebo gain by more than `1e-4`.
- `holon.bench.hawkes` and `holon.bench.baselines`: synthetic coupled multi-channel Hawkes worlds and an online bigram baseline.

The spatial-pooler tests adapt comportex's distributed-activation, duty-cycle/boost, connected-synapse, inhibition-cap and LSH similarity checks, plus topography/inhibition/homeostasis helpers, determinism, checkpoint round-trip and the throughput bench. The lattice tests cover planted neighbour-weight recovery, non-causal shifted copies getting much less weight, noise-neighbour cost, parent context improving a child's forecasts, base-rate shifts, residual CUSUM shift detection and faster recovery over fixed forgetting, stationary non-regression and alarm decay, bottom-up children learning `kappa` from observed child sums, emergent features existing only at parents, forecast determinism and validation, multi-channel and three-scale models, code/unit ordering independent of `:level`, dynamic parent-child linking, sparse active-node updates, ledger and calibrator invariants, scope caps, controller routing and growth, and nested/placebo pass cases across 12 seeds plus a swapped-link failure case. `holon.model.unified` wires controller growth, active-node routing, Monte Carlo lattice forecasts, emergent features, forecast-ledger scoring, online calibration, TM burst-rate channels and sparse lattice updates into the streaming loop; calibration, emergent disagreement and outcome-surprise temperature feedback change the issued token distribution; forecast values are not read back as state, only coverage/miss resolution scores can feed growth.

## Real-text LM runs

`holon.bench.lm` is the byte-level LM runner and `holon.bench.baselines` is the Jolt bigram baseline. Hybrid/unified pool options `:pool-temper` (default 1.0) and `:pool-discount` (default 0.995) are threaded into `blend/make-pool`; the temper sweep in [UNIFIED-RESULTS.md](docs/UNIFIED-RESULTS.md) kept 1.0 because lower temper raised mixture excess loss/Brier and only damped a transient lucky-streak noise peak. `bench/baselines_torch.py` has matched-parameter Transformer and Mamba-lite baselines; it runs under PyTorch via `uv` as an external reference oracle and is not part of the Jolt runtime.

`scripts/bnm-ab/` holds the reproducible `bnm.model` A/B harness (Stage 0 contract sanity, 12-world Stage 1a planted hierarchical results with CRPS, and Stage 1b bounded GDELT early subset one-step comparison); tables, gaps and the go/no-go recommendation are in [BNM-AB-RESULTS.md](docs/BNM-AB-RESULTS.md). The bnm checkout is read-only for the harness and untouched.

[LM-RESULTS.md](docs/LM-RESULTS.md) has the numbers. At 2,000 steps on 200 KB slices, GLA (7,360 params, mean of seeds 1-3) reaches 3.064 bpb on TinyStories, about level with Mamba-lite at 3.074, and 4.228 on enwik8 against Mamba-lite's 4.050. Both beat the bigram and matched Transformer. On 1 MB slices with about 13k parameters (seed 1 only), GLA reaches 2.646 and 3.466 bpb; Mamba-lite is at 2.560 and 3.404 and the Transformer at 3.366 and 3.854. Whole 1,024-token passages score 2.628 and 3.469 bpb on 16,384 validation bytes (same-passage run); see [LM-RESULTS.md](docs/LM-RESULTS.md) for the validation-set caveat and the scripted reruns. The optional SwiGLU FFN (`:d-ff`) and causal sliding-window attention (`:swa-window`) branches were ablated in the same document with matched-parameter controls and both 32- and 256-chunk validation: FFN was roughly neutral, and most SWA/combined differences tracked the extra parameters and stayed within the noisy small-sample range, so no resolved gain is claimed. The native GLA kernels are checked against a pure-Jolt reference path (`holon.memory.gla.pure`) and run 5.8x/6.4x faster on the combined train step at the small/large shapes.

## Tests

```sh
jolt -M:test
# or
jolt test
```

For small real-text runs, fetch the slices with `scripts/fetch-lm-data.sh`, then run `jolt -A:test -m holon.bench.lm`, or `scripts/run-lm-bench.sh small|large|long` for the scripted comparisons including the torch baselines via `uv run --with torch`. `jolt -A:test scripts/gla-ablation.clj` runs the FFN/SWA ablation and matched-parameter controls, `jolt -A:test scripts/gla-mutants.clj` runs the finite-difference mutation probe for the FFN/SWA kernels, and `jolt -A:test scripts/pool-temper-sweep.clj` reproduces the pool temper sweep. `docs/LM-RESULTS.md` describes the splits and validation-set caveats.

## Still to do

- Run more seeds and longer budgets at the 1 MB / 12k-parameter setting, then full-corpus training instead of slices.
- Close the remaining Mamba-lite gap on enwik8, which is about 0.06 bpb at the larger setting and 0.18 bpb at the smaller one.
- Evaluate the unified loop at realistic scale against the capability tests; the current runs are synthetic smoke tests.

## Sources and licenses

The ports keep their origins in namespace docstrings; see `THIRD_PARTY_NOTICES.md`. htmresearch/NuPIC is AGPL-3.0; SpikingBrain uses its own upstream license.
