# Doom model-size sweep pre-registration (model-size-sweep)

Registered before the controlled screening run on 2026-12-20. This protocol
is separate from the official v5 preregistration, accepted
v5/v5-post-remediation/tuning-r1 artifacts, the rfn protocol/results, the
opt-in hierarchy protocol/results and the learning-r2 protocol/results. It
evaluates bounded domain-agnostic model-size variants of the post-review-6
unified runtime in Doom; it does not change engine or Doom defaults, does not
modify accepted artifacts and does not adopt a variant or arm automatically.
Wiring smokes, if any, are excluded from scored artifacts.

## Scope, arms and budget

- Scenarios: committed `basic`, `health_gathering`, `defend_the_center`
  with their existing content hashes, frame-skip, max-steps and thresholds.
- Arms per variant: `flat` (hierarchy stage off, no goal blocks, apical width
  0) and `hierarchy` (the fixed pre-registered hierarchy config from
  `HIERARCHY-PREREGISTRATION.md` with `:min-basin-size 1`, apical width 16),
  both persistent per scenario/seed across all episodes with terminal soft
  reset and sidecar reset on the next fresh frame, exactly as in learning-r2.
- Variants change only bounded model-size knobs; hierarchy config, EFE
  defaults, habitual defaults, reward/scenario and all other runtime settings
  stay fixed at the learning-r2 defaults:
  - `small`: `{:grid [1 1] :buckets 4 :active-bits 2 :columns 16
    :cells-per-column 1 :sp-activation-level 0.25}`
  - `medium`: baseline defaults (empty model overrides; identical to
    learning-r2 `sensorimotor-flat`/`sensorimotor-hierarchy` configuration)
  - `large`: `{:grid [4 4] :buckets 4 :active-bits 2 :columns 32
    :cells-per-column 1 :sp-activation-level 0.25}`
  - `xlarge`: `{:grid [4 4] :buckets 8 :active-bits 2 :columns 64
    :cells-per-column 2 :sp-activation-level 0.1875}`
  Here `:columns` sets both SP and TM column count; `:cells-per-column` sets
  TM cells/column and descriptor HTM width (`columns * cells`); `:grid`,
  `:buckets`, `:active-bits` configure the generic tiled visual adapter on
  the fixed 4x4 Doom frame; `:sp-activation-level` keeps the active-column
  target compatible with the TM threshold. All mapping/config/diagnostics
  live under `demos/doom`; engine code remains domain-generic.
- Screening: paired seeds `1,2,3`; `24` episodes/seed; block size `12`;
  4 variants x 2 arms x 3 scenarios x 3 seeds x 24 episodes = **1,728**
  episodes total. Seeds `4,5` are held out from screening.
- Frozen reference: committed `results/effectiveness-v5/summary.edn`
  controls read-only; raw simulator reward per episode is logged and used for
  thresholds/comparisons while internal learning reward keeps scenario
  shaping/drive reduction separately.
- No scenario, seed or episode is dropped; all four variants are reported
  honestly regardless of outcome.

## Metrics and diagnostics

- Pooled per-variant/arm/scenario mean reward, SD, mean steps, reached count,
  per-seed means, 12-episode block means.
- Paired bootstrap comparisons (10,000 resamples seed 20261217): every
  non-medium variant vs `medium` of the same arm kind on paired screening
  seeds; hierarchy vs flat within each variant; frozen v5 control comparisons
  per variant/arm. Deltas are variant - `medium` / hierarchy - flat / arm -
  frozen.
- Learning diagnostics via `holon.telemetry/learning-diagnostics` per
  variant/arm/scenario with the pre-registered learning-r2 opts
  (`:block-size 12 :window 24 :min-episodes 12 :patience 1 :capacity-window
  12 :min-capacity-observations 2`): progress/capacity status, recommendation,
  series and block means.
- Runtime aggregates (normalized agenda/planning/joint/group fractions,
  drive/curiosity/credit/fallback/skill rates, capacity flags), per-step TM
  prediction-accuracy/burst/used-fraction summaries, hierarchy structure/
  spawn/interrupt/relabel/precision/confidence/habitual diagnostics and
  goal-block final/peak/step summaries (per-step tracking amendment from
  learning-r2 applies).
- Latency probes (informational, load-sensitive): all 8 variant/arm combos
  on `defend_the_center` seed 1, 200 runtime steps excluding fresh-episode
  boundary steps, written to `results/model-size-sweep/latency.edn`.
- Shards contain no timing fields and aggregate output is intended to
  reproduce byte-identically from committed shards.

## Pre-registered selection and held-out validation

- Screening ranking score per non-medium variant: average over the 3
  scenarios and both arms of `(variant - medium paired-seed mean reward
  difference) / (pooled screening episode reward SD of the medium arm for
  that scenario/arm)`; rank descending, ties by pre-registered variant order
  (`small`, `large`, `xlarge`).
- Always validate the `medium` reference and the top-ranked non-medium
  variant on held-out seeds `4,5` (not used in screening), `60` episodes/seed,
  all scenarios and both arms (1,440 episodes if two variants), using the same
  metrics/diagnostics under `results/model-size-sweep/validation/`. Report
  held-out variant - medium paired evidence alongside screening trends and
  state honestly if no variant learns, if differences are noise, or if no
  sweet spot exists.
- Adoption is explicitly out of scope (`:adopted? false`); any tuning,
  amendment or adoption requires a separate reviewed protocol. Artifacts under
  the new directories `results/model-size-sweep/` and
  `results/model-size-sweep/validation/` include `summary.edn`,
  `diagnostics.edn`, `protocol.edn`, `provenance.edn`, `episodes.jsonl`,
  `report.md`, `latency.edn` and per-shard files.
