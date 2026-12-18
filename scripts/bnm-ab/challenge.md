# Phase 7 post-parity challenge and hybrid forecasting plan

Status: Stage 3 challenge runs use the pinned protocol below with explicit
worker counts when run in parallel (slice sha256 verified before each arm and
recorded in every arm's meta, run log and summary). B1/B2 pre-run parameter
pins, the committed newsroom-like generator parameters and its output hash are
recorded in section 3 before any B1/B2 run.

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
  per-node/channel count streams. Counts are quantized into 5 buckets (0..4)
  with four bucket edges fixed per series from burn-in/pre-eval history only
  (nearest-rank p50/p75/p90/p97: sorted index `floor(p*(n-1))` over complete
  pre-eval period totals, non-negative, recorded in B1 output). The sequence
  expert is `holon.model.hybrid/make-hybrid` with
  `{:vocab 5 :column-count 64 :sym-width 8 :cells-per-column 4 :seed 61
  :temp 4.0 :readout-lr 0.15 :delta-beta 0.8}` (TM + delta experts), fresh
  per series and updated online; its issued next-symbol mixture is used
  before the outcome. Bucket representatives are
  `[e0/2, (e0+e1)/2, (e1+e2)/2, (e2+e3)/2, e3+max(1, 0.5*|e3-e2|)]`.
  Mapping uses the exact `holon.lattice.eval/escalated?` predicate with the
  bnm adapter eval-options (`a >= 1.5*b` AND `(a-b) >= 0.04*horizon`, horizon
  13), never a summed threshold: `p-escalate = sum of next-symbol
  probabilities over buckets whose representative value satisfies
  `escalated?(rep, last-total, horizon, adapter-options)`. All probabilities
  are issued before the outcome.
- Pooling: lattice `p-escalate` and sequence-expert `p-escalate` are two
  categorical experts (2 classes, expert order `[lattice sequence]`) pooled
  with `holon.experts.blend` using fixed pre-registered parameters
  `:discount 0.99`, `:temper 1.0`, `:initial-log-weights [0.0 0.0]`. One
  pool is maintained per slice; rows are processed in ascending
  `[period, world, level, id, channel]` order and each row issues the
  pre-update mixture then observes the binary outcome. Identity no-op tests
  come first: 1-expert pool equals lattice p bit-for-bit; equal expert
  probabilities give the same mixture; explicit zero-weight initial pool
  reproduces the lattice-only forecast.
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

## 3. Pre-run parameter pins (committed before B1/B2 runs)

### 3.1 B1/B2 shared conventions

- Period length is 13 bins for every B1/B2 slice. Bucket edges and symbols
  follow the B1 rule in section 2 (nearest-rank p50/p75/p90/p97 of complete
  pre-eval period totals, 5 buckets 0..4); no future outcome enters an edge.
  Edges are recorded in every B1 slice output and B2 slice output.
- Scored escalation channels are the adapter's 4 channels `:violence`,
  `:protest`, `:coercion`, `:verbal-conflict`; horizon is 13. Rows/series
  use the adapter `:scored-kinds #{:actor :province :country :subregion}`
  except the Stage 1a synthetic world, whose 14 nodes are all `:region`
  under bnm geo and are all evaluated (pinned exemption, recorded in output).
- Lattice-only B1 forecasts for Stage 1a, Stage 1b and newsroom-like slices
  use `bnm-ab.lattice-adapter/create-holon` with the adapter default-config,
  `:sims 64`, `:horizon 13`, `:seed = period-index + 1`, issued at the start
  of each eval period before observing that period's bins; escalations are
  scored with `holon.lattice.eval/escalation-p` using the exact
  `holon.lattice.eval/escalated?` predicate/adapter options. Stage 3 B1 uses
  the baseline arm's archived `scored-dev.edn` / `scored-confirm.edn` rows.
- B1 climate baseline for custom slices: per-channel Laplace-smoothed
  escalation transition rate over scored series and pre-eval transitions
  `(pos+1)/(n+2)`; Stage 3 uses each scored row's `:p-clim`.
- B1 secondary calibrated BSS: prequential `augur.calibrate/learn` keyed
  `[channel stratum]` with `holon.lattice.calibrate/probability` options,
  updated after each period group across the slice, applied separately to
  raw lattice p and raw blended p. Paired deltas (blend - lattice) use a
  paired period-cluster bootstrap (clusters are `[world period]` for Stage
  1a, period otherwise; 1000 reps, seed 20261217) on Brier and BSS raw.
  Distribution CRPS/coverage80 are reported from the same lattice forecast
  samples for custom slices and from baseline summary `:all` for Stage 3.

### 3.2 B1 slices (pinned)

- Stage 1a: 12 worlds (seeds 1..12), 700 bins, 53 complete periods; eval
  periods 39..52, edge history periods 0..38 (complete pre-eval periods);
  all 14 nodes x 4 escalation channels = 9,408 rows.
- Stage 1b early GDELT raw + normalized: structure and observation tensors
  from `stage1b-filter`/`stage1b-prep` (hash-checked `gdelt-469-768.tsv`
  sha256 `186bf4ee3253e7a346a114b1db5667f9229e7977a4ebd8a94d77933a1927c17b`);
  period k = 13 bins starting at absolute bin `469+13k`, 23 complete periods
  (last bin 768 partial ignored); eval periods 16..22 (absolute bins
  677..767), edge history periods 0..15 (absolute bins 469..676); scored
  kinds x 4 channels; raw and normalized are separate slices.
- Stage 3 baseline arm rows: 11 scored periods, 4 channels, scored kinds;
  edges pooled per channel from series' pre-eval `:last` at the first scored
  period (20240125); sequence primed on that `:last` symbol then issues one
  prediction before each scored actual; label mismatches against the exact
  predicate are counted and reported (must be 0).
- Newsroom-like: 28 complete periods (364 bins); eval periods 13..27, edge
  history periods 0..12 (169 bins); scored kinds countries+actors (10 nodes)
  x 4 escalation channels = 600 rows.

### 3.3 B2 token scheme and bounded subset (pinned)

- Token stream: one symbol stream per node x escalation channel; each token
  is the 5-bucket quantized period total (13 bins) using the same pre-eval
  edges as B1. Eval tokens are next-token predictions issued before the
  period's symbol is observed.
- Slice token counts:
  - Stage 1a: 12 worlds x 14 nodes x 4 channels = 672 streams x 53 tokens =
    35,616 tokens (eval indices 39..52, 9,408 eval tokens); edges periods
    0..38.
  - Stage 1b raw and Stage 1b normalized (separate slices): scored-kind nodes
    x 4 channels x 23 tokens; eval indices 16..22 (7 eval tokens/stream);
    edges periods 0..15.
  - Newsroom-like: 10 scored-kind nodes x 4 channels = 40 streams x 28
    tokens = 1,120 tokens (eval indices 13..27, 600 eval tokens); edges
    periods 0..12.
  - Stage 3 bounded subset: from the baseline arm's archived dev+confirm
    scored escalation rows, restrict to complete series present in all 11
    scored periods (12,496 of 13,564 series qualify), sort those series
    ascending by `(str level "/" id "/" channel)`, and take the first 256.
    Each stream tokens = `[pre-eval :last at first scored period]` followed
    by its 11 scored period actuals (12 tokens); eval indices 1..11 (11 eval
    tokens per stream); 256 x 12 = 3,072 tokens, 2,816 eval tokens. Edges
    are the per-channel pre-eval `:last` edges pinned in 3.2. The selected
    256 series are recorded in the B2 output.
- Unified loop: `holon.model.unified/make-unified` with
  `:hybrid-opts {:vocab 5 :column-count 64 :sym-width 8
  :cells-per-column 4 :seed 61 :temp 4.0 :readout-lr 0.15 :delta-beta 0.8}`,
  `:scope-opts {:n 64 :fine-threshold 0.7 :coarse-threshold 0.25 :alpha 0.1
  :max-fine 2048 :max-coarse 256}`, `:lattice-cfg {:channels 1
  :decays [0.5 0.93] :forget 0.995 :level-discount 0.95 :prior-weight 6.0
  :share {:mu 0.8 :self-same 0.6 :self-cross 0.01 :parent-same 0.05
  :parent-cross 0.002 :neighbor-same 0.08 :neighbor-cross 0.001}
  :scale-split [0.6 0.4] :max-branching 0.95 :cusum-enabled false}`,
  `:lattice-max-active 1`, default fresh controller
  (`holon.controller/make-controller {}`: max-experts 4, max-sweeps 3,
  sweep-threshold 0.35, surprise-threshold 0.75, growth-streak 3,
  growth-budget 1) and default fresh calibrator. TM resets per stream;
  delta memory, pool, scope clusters, lattice nodes and calibrator persist
  across streams. Note the unified container enables burst temperature and
  the online calibrator by construction.
- Hybrid-only comparison: fresh `holon.model.hybrid/make-hybrid` with the
  same `:hybrid-opts`; TM resets per stream, delta memory and pool persist
  across streams, online updates on the same tokens, no controller,
  calibrator, scope or lattice.
- Metrics: next-token log loss, top-1 accuracy, top-1 10-bin ECE
  (confidence bin `floor(10*max-prob)`, clamped 0..9), total/eval token
  counts, runtime ms for each loop, unified growth counts
  (`:growth?` events and controller growths), final fine/coarse scope counts,
  lattice nodes, lattice forecast coverage (covered/total) and ledger fields.
  Report all slices and failure cases; no engine defaults change.

### 3.4 Newsroom-like generator parameters and output hash (committed)

Committed generator: `scripts/bnm-ab/src/bnm_ab/newsroom_stream.clj`.
Fixed parameters: `seed 20261218`; 364 weekly bins; 13-bin periods (28
complete periods); burn-in/eval split period 13 (169 bins); 6 channels
`[:verbal-coop :material-coop :verbal-conflict :protest :coercion :violence]`;
two sources `["gdelt" "icews"]`; 13 nodes in fixed order:
`world` (:world level 5), `r/0`, `r/1` (:region level 4), `c/0`..`c/3`
(:country level 2), `a/0`..`a/5` (:actor level 1), with parent/neighbor/child
links exactly as in the `structure` map in the generator.
Per-kind channel base rates: world `[20.0 10.0 15.0 8.0 5.0 10.0]`, region
`[10.0 5.0 8.0 4.0 2.5 5.0]`, country `[5.0 2.5 4.0 2.0 1.2 2.5]`, actor
`[2.0 1.0 1.5 0.8 0.5 1.0]`. Node phase map: world 0, r/0 1, r/1 2, c/0 3,
c/1 4, c/2 5, c/3 6, a/0 0, a/1 1, a/2 2, a/3 3, a/4 4, a/5 5; drift factor
`1 + 0.15 * sin(2*pi*t/90 + 0.7*phase)`. Scheduled multiplicative rate
escalations on `[from,to)`: c/1 channel 5 bins 195..246 factor 3.0; a/2
channel 3 bins 247..298 factor 3.2; c/2 channel 1 bins 260..311 factor 2.5;
a/4 channel 2 bins 299..337 factor 2.4. Rates floored at 0.001. Observations
are integer Poisson draws from `augur.math/poisson!`: gdelt bins use RNG
seed `seed+101` (drawn bin 0..363, structure node order, channels 0..5);
icews bins independently use RNG seed `seed+202` in the same order; the
combined observation is their sum. No dependency on other repositories.
Output hash: sha256 of the canonical TSV digest (columns
`bin source node channel count`, header 2 lines, rows ordered bins 0..363,
sources gdelt then icews, nodes in structure order, channels 0..5) is
`581d48540f47cb985d8c61c3048fc7001a3b2a96b049b097d212e0a8ff874880`
(1,017,739 bytes; 56,786 lines).
