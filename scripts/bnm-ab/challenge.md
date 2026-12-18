# Phase 7 post-parity challenge and hybrid forecasting plan

Status: pre-registration design ready; no Stage 3 challenge runs or B1/B2 runs
have started yet. Stage 3 runs wait for Phase 6 Doom remediation verification
and use explicit worker counts when run in parallel.

## 1. Stage 3 bounded challenge round

### Slice and protocol (fixed)

- Data: GDELT weekly bins 2765..2969 extracted verbatim from
  `/Users/yogthos/src/bayesian-news-model/data/bins/gdelt.tsv` with
  `awk -F'\t' '$1>=2765 && $1<=2969'`; slice sha256
  `26093e77b65f7ae0e187db5d0d2da469650ca4729bbfd0f9c9a195eddc6e6499`.
- Same 11 scored periods as Stage 3 parity: dev `20240125 20240425 20240725
  20241024` (4), confirm `20250123 20250424 20250724 20251023 20260122
  20260423 20260723` (7); partial final period not scored.
- 100 simulation draws, seed = period quotient, paired period bootstrap
  1000 reps seed 20261217, `stage3-real` driver with fixed structure,
  normalized observations, `unit = scale / sum(exposure)`, and the same
  reference v4-q config as Stage 3 parity:
  `decays [0.6 0.97]`, `forget 0.99`, `level-discount 0.95`,
  `prior-weight 8.0`, bnm share map, `scale-split [0.4 0.6]`,
  `blend-forget 0.95`, `disp-rate 0.02`, `max-growth 20`,
  `max-branching 0.95`, `param-uncertainty true`, `pooling true`,
  `level-noise 0.0`, `bottom-up #{:country}`, `scale 1000.0`.
- Baseline (`baseline`): Stage 3 parity holon-config over v4-q:
  `alpha-l1 0.0`, `prior-normalize :total`, `disp-update :constant-rate`
  (`disp-rate 0.02`), `cusum-enabled false`, `forecast-mode :posterior-nb`,
  `param-uncertainty true`, `shock {:sd 0.4 :volume 20.0}`,
  `bottom-up #{:country}`.

### Arms (8 config-only overrides on the baseline; no tuning)

| Arm | `:holon-extra` override |
|---|---|
| `baseline` | `{}` (parity rerun to keep matched per-period scored rows) |
| `cusum-on` | `{:cusum-enabled true}` (defaults k .5, h 4.5, forget .98, level-discount .3, disp-power 1.0, decay .85, warmup 10) |
| `disp-adaptive` | `{:disp-update :adaptive-rate :disp-rate 0.2}` (default min .05, max 100, rate-min .005) |
| `alpha-l1-0.1` | `{:alpha-l1 0.1}` |
| `alpha-l1-1.0` | `{:alpha-l1 1.0}` |
| `prior-kind` | `{:prior-normalize :kind}` |
| `per-channel-cal` | `{:forecast-mode :per-channel :calib? true :coverage? true}` |
| `per-channel-raw` | `{:forecast-mode :per-channel :calib? false :coverage? false}` |

Run each arm with `BNM_AB_STAGE3_HOLON_EXTRA=<override>`,
`BNM_AB_STAGE3_FROM=2023 BNM_AB_STAGE3_EVAL_FROM=2024
BNM_AB_STAGE3_EVAL_TO=2026 BNM_AB_STAGE3_SIMS=100
BNM_AB_STAGE3_HOLD_SCORED=0`, a distinct `BNM_AB_STAGE3_TAG`, and
`BNM_AB_STAGE3_OUT`; keep the per-arm scored dev/confirm EDN files in the
workspace for paired comparison and B1. If two arms run in parallel, pass
explicit workers (e.g. 4 each, not core-count defaults); sequential is fine
under host load. Expected runtime: ~14 min per arm, ~1.5-2 h sequential for 8
arms, or ~1 h for two workers if memory/load allows.

### Metrics, constraints and adoption rule

Primary metric: pooled escalation Brier skill against climatology (`BSS raw`,
higher is better). Secondary: calibrated BSS, Brier raw/cal/hist, AUC/AP,
P@10/R@10, CRPS, err-model, 80% coverage, and PIT-based ECE. `PIT-ECE` is
defined on the row-pooled 10-bin PIT proportions `p_i` as
`(1/10) * sum_i |p_i - 0.1|` (0 for a uniform PIT). Paired per-period
deltas use the existing Stage 3 period-bootstrap (1000 reps, seed 20261217);
positive skill/negative error means arm better.

Adopt an arm only if **all** hold:

1. Primary metric mean improves over `baseline` on both dev and confirm;
2. Paired period-bootstrap support on the pooled all-period primary delta:
   95% CI excludes 0 in the improving direction (and report win fraction);
3. Pooled all-period coverage80 within [0.77, 0.83];
4. Pooled all-period PIT-ECE <= baseline PIT-ECE + 0.005;
5. No CRPS or err-model degradation: pooled all-period point delta <= 0 and
   confirm-split delta <= 0 vs baseline.

Report every arm regardless; no arm enters Holon defaults without explicit
reviewer sign-off.

## 2. Hybrid forecasting B1/B2

### B1: blend a sequence expert with lattice escalation probability

- Sequence expert: deterministic online sequence predictor over quantized
  per-node/channel count streams. Counts are quantized into fixed buckets
  (bucket edges fixed per series from burn-in history, recorded in B1
  output); a `holon.columns.temporal-memory` sequence memory + readout
  issues a next-symbol distribution online before the outcome. The symbol
  distribution is mapped to `p-escalate` by summing probability mass over
  symbol bins whose representative value crosses the escalation bar
  `1.5 * last + 0.04 * horizon`; all probabilities are issued before the
  outcome.
- Pooling: lattice `p-escalate` and sequence-expert `p-escalate` are two
  categorical experts (2 classes) pooled with `holon.experts.blend` using a
  pre-registered fixed discount/temper (default 1.0/1.0 unless an identity
  test requires explicit initial weights). Identity no-op tests come first:
  1-expert pool equals lattice p bit-for-bit; equal expert probabilities
  give the same mixture; explicit zero-weight initial pool reproduces the
  lattice-only forecast.
- Evaluation: Stage 1a 12 worlds, Stage 1b early GDELT raw+normalized slice,
  Stage 3 baseline arm's escalation rows, and the synthetic newsroom-like
  slice below. Report paired BSS raw/cal, Brier, AUC/AP/P@10/R@10, CRPS and
  coverage vs lattice-only (and bnm where available); adoption only if
  improvement is consistent across dev/confirm and slices with no
  distributional regression; nothing enters defaults.

### B2: unified loop over quantized event streams

- Tokenize quantized event streams with the same fixed bucket scheme (one
  stream per node/channel or documented joint token scheme) and run
  `holon.model.unified` (TM + delta; GLA optional/default per its contract)
  online. Measure next-token log loss/accuracy, top-1 calibration/ECE,
  lattice forecast coverage, scope/node growth, and runtime; compare against
  the same hybrid experts without unified scope/lattice and against
  lattice-only where applicable. Evaluate on Stage 1a worlds, the GDELT
  early slice, Stage 3 bounded slice (bounded pre-registered token subset if
  full stream is too slow), and the newsroom-like slice. Feasibility arm:
  report all metrics and failure cases; no defaults change.

### Newsroom-like slice (synthetic, committed generator)

A deterministic seeded two-source (GDELT/ICEWS-style weekly record schema)
synthetic event stream with drift and scheduled escalation windows will be
generated by a committed generator under `scripts/bnm-ab/` with fixed seed,
structure and parameters pre-registered here before any B1/B2 run; it will
not edit the `newsroom` or `bayesian-news-model` repositories. Exact
generator parameter block, fixed structure and output hash will be appended
to this file before the B1/B2 runs start. Expected B1 runtime ~15-30 min,
B2 ~20-40 min on bounded token subsets.
