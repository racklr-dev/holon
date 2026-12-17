# Unified loop smoke runs

`holon.model.unified` runs token prediction, controller active-set routing, scope discovery and runtime lattice nodes in one stream. These two synthetic runs check that it holds together past the unit tests. Both use a pretrained GLA expert alongside the temporal-memory and delta experts, a controller budget of two active experts per token, and the runtime lattice observing each token's surprise.

| Run | Tokens | Vocab | Fine scopes | Coarse scopes | Lattice nodes | Accuracy | Mean active experts | Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 4 sequences x 16 x 20 epochs | 12 | 12 | 7 | 19 | 0.937 | 2.0 | 0.93 s |
| B | 5 sequences x 20 x 30 epochs | 20 | 20 | 12 | 32 | 0.757 | 2.0 | 2.48 s |

Run A used 300 GLA pretraining epochs; run B used 600. In both, the lattice node count equals the discovered fine and coarse scopes, every token ran exactly two experts, and the scopes were created during the stream rather than predeclared. Run B has lower accuracy because the vocabulary and sequence set are harder for the tiny GLA model; it is a smoke test of the loop, not a quality result.

The unified loop has since been extended to route active lattice nodes through the controller (top-1 by default even with a larger expert budget), issue Monte Carlo lattice forecasts and check interval coverage only when the same scope is revisited, compute emergent parent features and feed their disagreement into the sweep budget, grow fresh scopes on persistent or same-scope forecast-missed surprise, calibrate top-1 hybrid confidence so calibration changes the issued mixture, feed the lattice forecast/emergent/growth feedback into the next token's mixture temperature, score the hybrid top-1 forecast in the ledger, and feed TM burst rate as lattice channel 1 when two or more channels are configured. The two rows above are the earlier smoke runs of the token-prediction and scope-creation path; rerun with `holon.bench.unified/run-bench` (see `src/holon/bench/unified.clj`) and expect the extra growth/forecast fields in the returned stats.


## Pool temper sweep (U6)

`hybrid/make-hybrid` and `unified/make-unified` now accept `:pool-temper` (default 1.0)
and `:pool-discount` (default 0.995) and pass them to `blend/make-pool`. The sweep
below covers `temper` {1.0, 0.5, 0.25} with a smooth oracle signal expert and a uniform
noise expert, 400 steps, paired seeds (`jolt -A:test scripts/pool-temper-sweep.clj`). `excess` is mean mixture log loss minus the signal expert's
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
