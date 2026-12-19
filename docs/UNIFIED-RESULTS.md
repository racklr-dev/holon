# Unified loop smoke runs

`holon.model.unified` runs token prediction, controller active-set routing, scope discovery and runtime lattice nodes in one stream. These two synthetic runs check that it holds together past the unit tests. Both use a pretrained GLA expert alongside the temporal-memory and delta experts, a controller budget of two active experts per token, and the runtime lattice observing each token's surprise.

| Run | Tokens | Vocab | Fine scopes | Coarse scopes | Lattice nodes | Accuracy | Mean active experts | Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 4 sequences x 16 x 20 epochs | 12 | 12 | 7 | 19 | 0.937 | 2.0 | 0.93 s |
| B | 5 sequences x 20 x 30 epochs | 20 | 20 | 12 | 32 | 0.757 | 2.0 | 2.48 s |

Run A used 300 GLA pretraining epochs; run B used 600. In both, the lattice node count equals the discovered fine and coarse scopes, every token ran exactly two experts, and the scopes were created during the stream rather than predeclared. Run B has lower accuracy because the vocabulary and sequence set are harder for the tiny GLA model; it is a smoke test of the loop, not a quality result.

The unified loop has since been extended to route active lattice nodes through the controller (top-1 by default even with a larger expert budget), issue Monte Carlo lattice forecasts and check interval coverage only when the same scope is revisited, compute emergent parent features and feed their disagreement into the sweep budget, grow fresh scopes on persistent or same-scope forecast-missed surprise, calibrate top-1 hybrid confidence so calibration changes the issued mixture, feed emergent disagreement, normalized outcome surprise and growth into the next token's mixture temperature (forecast values are not read back as state; only coverage/miss resolution scores can influence growth and its temperature bonus), score the hybrid top-1 forecast in the ledger, and feed TM burst rate as lattice channel 1 when two or more channels are configured. The two rows above are the earlier smoke runs of the token-prediction and scope-creation path; rerun with `holon.bench.unified/run-bench` (see `bench/src/holon/bench/unified.clj`) and expect the extra growth/forecast fields in the returned stats. With `:spatial-pooler` enabled, scope discovery now consumes the spatial pooler's active column SDR rather than the raw symbol SDR; with the pooler disabled the raw-SDR path is unchanged. Lattice forecasts now default to 64 Monte Carlo draws per controller sweep (`:forecast-sims-per-sweep`, positive integer) instead of 8, so 10/90 sample quantiles are interior order statistics rather than the sample min/max; the `:forecast-sims` count is reported in step info.


## Pool temper sweep (U6)

`hybrid/make-hybrid` and `unified/make-unified` now accept `:pool-temper` (default 1.0)
and `:pool-discount` (default 0.995) and pass them to `blend/make-pool`. The sweep
below covers `temper` {1.0, 0.5, 0.25} with a smooth oracle signal expert and a uniform
noise expert, 400 steps, paired seeds (`jolt -A:bench bench/scripts/pool-temper-sweep.clj`). `excess` is mean mixture log loss minus the signal expert's
log loss; `brier-excess` is the same difference for Brier score; `peak` is the largest
noise expert weight after an update; `final-noise` is its weight at the end. The
"lucky start" row gives the noise expert two confident correct predictions before it
becomes uniform, to test transient swings.

| Pool temper | Regime | Excess log loss | Brier excess | Peak noise weight | Final noise weight |
|---:|---|---:|---:|---:|---:|
| 1.00 | uniform noise | 0.0017 | 0.00088 | 0.227 | 0.0000 |
| 0.50 | uniform noise | 0.0028 | 0.00139 | 0.352 | 0.0000 |
| 0.25 | uniform noise | 0.0051 | 0.00246 | 0.424 | 0.0000 |
| 1.00 | 2-step lucky start | 0.0017 | 0.00101 | 0.575 | 0.0000 |
| 0.50 | 2-step lucky start | 0.0028 | 0.00147 | 0.538 | 0.0000 |
| 0.25 | 2-step lucky start | 0.0050 | 0.00252 | 0.519 | 0.0000 |

Signal weight is >0.999 in every row after the stream. Lower temper only dampens the
peak weight during the two-step lucky streak (0.575 -> 0.519) and raises mean excess
loss; in the steady signal+noise case it also raises the peak. The quick hybrid check
on the three synthetic sequences (3 seeds, 25 epochs) and on 600 train / 200 validation
TinyStories bytes (3 seeds) gave identical loss, accuracy and expert weights for all
three temper values (TM weight 1.0 on the sequence task; delta weight 1.0 on the byte
snippet). There is no paired-seed evidence for a temper below 1.0 here, so the default
stays 1.0; `:pool-temper` and `:pool-discount` are exposed for experiments and the
write-up records the transient peak tradeoff rather than claiming a gain.


## Apical context in the TM expert (U1)

`hybrid/make-hybrid` accepts `:apical-input-size` (default 0, off) and
`:apical-source` (default `:prev-symbol`; also `:prev-prev-symbol` and
`:prev-context`, the union of the last two context symbols). With size 0 the
hybrid passes `nil` apical input to `tm/compute` exactly as before and is
bit-identical. With size > 0 the hybrid TM uses `:min-threshold` 4,
`:reduced-basal-threshold` 4 and `:activation-threshold` 6 so partial basal
segments can be learned and rescued by active apical context; apical SDRs are
folded mod the configured size when the apical space is smaller than the
symbol universe. The apical cue is computed strictly from state before the
current token (`prev`/`ctx`; empty for the first token) and passed as both the
apical input and apical growth input for learning and inference. Changing the
current token never changes the cue used at that step.

In `unified/make-unified`, `:apical-input-size` can be passed directly or via
`:hybrid-opts`. When enabled, the loop carries `:apical-sdr`: a compact SDR
built after the previous step from the previous token symbol and the previous
scope path (coarse/fine scope ids), then passed before processing the current
token. `reset-sequence` clears it, so the first token after a reset uses an
empty cue. It never reads the current token, current lattice update, or future
state.

Synthetic ambiguous-basal task: vocabulary 8, `sym-width 5`, 1 cell per
column, 128 columns, sequences `[0 1 2 3]` and `[4 5 2 6]` sharing token 2
followed by different next symbols with an earlier two-token context cue
(`:prev-context`, `apical-input-size 128`), 25 training epochs. Predicted
next-symbol columns after token 2 match the actual next symbol on seeds 1-5
with apical on (1.0 every seed) and never with apical off (0.0 every seed).
`test/holon/model/hybrid_test.clj` and `unified_test.clj` cover the task,
default-off identity, first-token empty cue, option validation, unified reset
and no-current-token leakage.


## Residual CUSUM regime flags and adaptive forgetting (U5)

`holon.lattice.model` gains an optional per-node, per-channel change detector;
it is off by default (`:cusum-enabled false`) and leaves predictions and
learning bit-identical until an alarm fires. The detector is a two-sided
CUSUM on Anscombe residuals `2*(sqrt(y+3/8) - sqrt(pred+3/8))` of the
pre-update prediction. Configuration defaults:

| key | default | role |
| --- | --- | --- |
| `:cusum-enabled` | `false` | enable detection and adaptive forgetting |
| `:cusum-warmup` | `10` | prior observations per channel before monitoring |
| `:cusum-k` | `0.5` | CUSUM slack (standardized residual units) |
| `:cusum-h` | `8.0` | alarm threshold |
| `:cusum-forget` | `0.85` | `:forget` target while adapting |
| `:cusum-level-discount` | `0.3` | `:level-discount` target while adapting |
| `:cusum-decay` | `0.85` | per-active-bin decay of adaptation strength |

An alarm writes the bin to that channel's `regime-flag` and sets its
`regime-strength` to 1; the alarmed channel then uses a fast forgetting rate
and steep local-level discount, interpolated by strength, and both decay back
by `:cusum-decay` until strength drops below `1e-3` to zero. `regime-flag`,
`regime-strength` and `regime-active?` expose the signal. The timestamped flag
stays on the last alarm bin; strength is what decays. In sparse mode, bins a
node skips while inactive decay its strength lazily by the bin gap.

Synthetic Poisson sweep (`bench/scripts/lattice-regime-sweep.clj`, 15 seeds,
base `:forget 0.98`/`:level-discount 0.95`, one node): with a rate shift
1 -> 5 at bin 500 (300 post-shift bins), fixed forgetting recovers to within
25% of the new rate in 22.0 bins on average and has post-shift squared error
1686.6; CUSUM alarms once on every seed, recovers in 10.13 bins and has
squared error 1633.7, faster and lower on all 15 seeds (42 active adaptation
bins per seed on average before decaying to zero). On stationary Poisson
streams of 2000 bins per seed: rates 1, 5 and 10 raise zero alarms and match
fixed squared error exactly; rate 2 raises 1 alarm in 30,000 bins with squared
error 4109.2 vs 4108.7 (a 0.01% difference) and strength decays to zero within
42 bins. Stationary false alarms are transient; no alarm persists.

`test/holon/lattice/model_test.clj` covers the shift recovery comparison, the
off path's identity and determinism, stationary non-regression and decay,
multi-channel isolation (only the shifted channel alarms), lazy sparse decay
and config validation. The threshold is deliberately conservative and assumes
roughly unit-variance residuals; a small low-rate shift (for example 0.2 -> 1)
stays below the alarm threshold while fixed forgetting is still adapting.


## Forecast-width to temperature feedback ablation (D1)

The unified loop previously set the next token's `:mix-temperature` from
`1 + 0.25*min(1, emergent-disagreement) + 0.25*min(1, forecast-relative-width) + (grow? 0.2)`,
where `forecast-relative-width` was `(hi-lo)/(2*mean)` of the just-issued
Monte Carlo lattice forecast. That read a forecast back as state, against the
write-only forecast rule. We ablated the width term against dropping it
(emergent + growth only), a fixed `1.0`, and an outcome-driven term
`0.25*min(1, normalized-surprise)` from the current token's hybrid loss before
the next token.

Probe18 loop (6000 random bytes, seed 7):

| Temperature source | Loss | Accuracy | Ledger Brier | Mean sweeps | Nodes |
|---|---:|---:|---:|---:|---:|
| forecast width (old) | 5.546489 | 0.00383 | 0.003921 | 2.122 | 340 |
| outcome surprise | 5.546143 | 0.00383 | 0.003883 | 2.126 | 340 |
| no width (emergent + growth) | 5.547165 | 0.00383 | 0.004087 | 2.275 | 340 |
| fixed 1.0 | 5.548575 | 0.00383 | 0.004454 | 2.287 | 340 |

The same ordering held on probe18-style runs with seeds 11, 13 and 17 (6000
bytes each): mean loss 5.5466 width, 5.5462 outcome, 5.5473 no-width, 5.5484
fixed; mean Brier 0.00421 width, 0.00409 outcome, 0.00434 no-width, 0.00456
fixed. Outcome surprise beat forecast width on loss and Brier on all four
seeds. On the structured sequence benchmark (vocab 6, GLA pretrained 300
epochs, 3 sequences, 20 epochs, seeds 61-65; accuracy was 0.94306 in every
row), the width term was the worst of the four:

| Temperature source | Mean loss | Mean ledger Brier |
|---|---:|---:|
| forecast width (old) | 0.174746 | 0.046296 |
| outcome surprise | 0.172573 | 0.045825 |
| no width (emergent + growth) | 0.171796 | 0.045637 |
| fixed 1.0 | 0.170740 | 0.045424 |

The width term gave no clear benefit: its random-byte loss came with lower
sweeps but was beaten by outcome surprise, and it was worse than every
alternative on structured sequences. Fixed 1.0 was marginally best on the
structured task but degraded random-byte calibration. We therefore removed
the forecast-width coupling. The next temperature is now
`clamp(1 + 0.25*min(1, emergent-disagreement) + 0.25*min(1, normalized-surprise) + (grow? 0.2), 0.75, 2.0)`:
emergent disagreement and growth come from model state and policy, normalized
surprise is the current token's outcome. Forecast values are never read back
as state; resolving a pending Monte Carlo forecast against the later outcome
yields only a coverage/miss score, which can feed controller growth (and its
small temperature bonus). `forecast-relative-width` is gone;
`test/holon/model/unified_test.clj` checks that width is positive on issued
forecasts and does not enter the next temperature.
