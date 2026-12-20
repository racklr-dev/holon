# Post-review-6 Doom learning evaluation (learning-r2) pre-registration

Registered before the controlled learning-r2 runs on 2026-12-20. This
protocol is separate from the official v5 preregistration, accepted
v5/v5-post-remediation/tuning-r1 artifacts, the rfn protocol/results and the
opt-in hierarchy protocol/results. It evaluates the post-review-6 engine
runtime in Doom with two matched persistent-runtime arms so that learning
progress and the hierarchy contribution can be compared directly; it does not
change engine or Doom defaults, does not modify any accepted artifact, and
does not adopt an arm automatically. Wiring smokes, if any, are excluded from
scored artifacts.

## Scope and frozen reference

- Scenarios: committed `basic`, `health_gathering`, `defend_the_center`
  files with their existing content hashes, frame-skip, max-steps and
  episode thresholds from `PREREGISTRATION.md`.
- Seeds: paired `1,2,3,4,5`; episodes per seed: **60**; block size: **12**.
- Frozen reference: committed `results/effectiveness-v5/summary.edn`
  controls (`:controls :default` for `agent`, `linear-q`, `scripted`,
  `random`) on the same scenarios/seeds/episodes, read-only.
- Raw simulator reward per episode is logged and used for thresholds and
  comparisons; the runtime's internal learning reward keeps the scenario
  `doom.env/reward-for` shaping and homeostatic drive reduction separately.
- No seed, scenario or episode is dropped. Results are reported honestly
  against the strongest frozen baseline per scenario regardless of outcome.

## Evaluated arms

Both arms share the same Doom mapping/config/observation/action/needs setup as
the hierarchy protocol, the same seed and scenario, and one persistent runtime
per scenario/seed across all 60 episodes (`:episode-reset? true`; terminal
frames use the engine soft reset preserving learned models/grounding and the
adapter resets the sidecar on the next episode's fresh frame). They differ
only in whether the opt-in hierarchy stage is enabled:

1. `sensorimotor-flat`: hierarchy stage off (`:hierarchy` absent), TM apical
   input width 0, descriptor/feature space without goal blocks. All other
   runtime layers, config values and scenario settings are identical to the
   hierarchy arm's non-hierarchy settings and to
   `doom.sensorimotor/runtime-config`.
2. `sensorimotor-hierarchy`: exact fixed pre-registered hierarchy config from
   `HIERARCHY-PREREGISTRATION.md`: `{:enabled? true :min-basin-size 1}`
   merged over engine hierarchy defaults (max-levels 4, max-degree 8,
   max-basins 8, min-clusters 2, max-clusters 8, min-timescale-separation
   1.5, min-dwell-ratio 0.75, max-boundary-flux 0.25, min-edge-count 1, prior
   1.0, forget 0.99, duration prior 1/1, duration-discount-mode expected,
   duration-cost-mode mean, consolidation-interval 64,
   min-evidence-observations 20, partition hysteresis 2 cadences/0.5 overlap,
   spawn-min-evidence 20, spawn-max-levels 4, interrupt-quantile 2.0,
   hindsight-weight 1.0, top-down defaults, level-horizon 2, level-gamma
   0.95, level-beam-width 4, option-exploration-weight 1.0,
   failure/damage risk weights 1.0, goal-block-width 64, goal-active-bits 4),
   and TM apical width 16 for the engine's `:goal/level-*` blocks. No engine
   default or Doom default changes.

Both arms use the shared 4x4 classified salience/needs frame through the
generic tiled visual adapter (`grid [2 2]`, `buckets 4`, `active-bits 2`, 48
visual feature bits), scenario multi-group action space (12 bits/action),
SP 16 columns, action-conditioned TM 16x1, scope/lattice/regions/grounding,
EFE horizon 2/gamma 0.9/beam 4, habitual Q(lambda) with alpha 0.2/eta 0.2/
gamma 0.9/lambda 0.9/epsilon 0.05, arbiter, skill width 16/event mode/horizon
1/epsilon 0, needs/curiosity/agenda/credit exactly from
`doom.sensorimotor/runtime-config`.

## Metrics and diagnostics

- Pooled per-scenario per-arm mean reward, SD, mean steps, threshold reached
  count, per-seed means, 12-episode block means and per-block summary
  (episode count, mean reward, reached count, mean steps, mean TM prediction
  accuracy, mean total drive/curiosity/credit where available).
- Paired comparison against each frozen v5 control/baseline using per-seed
  mean differences and the shared 10,000-resample paired bootstrap seed
  20261217 (95% percentile interval); delta is new minus frozen.
- Direct matched comparison `sensorimotor-hierarchy - sensorimotor-flat` per
  scenario using per-seed mean differences and the same paired bootstrap.
- Learning diagnostics via `holon.telemetry/learning-diagnostics` on the
  pooled episode rows per arm/scenario with pre-registered opts
  `{:block-size 12 :window 24 :min-episodes 12 :patience 1
  :capacity-window 12 :min-capacity-observations 2}`: progress status
  (`:improving`/`:plateaued`/`:peaked-declining`/`:insufficient-data`),
  capacity status (`:headroom`/`:pressure`/`:saturated`/`:insufficient-data`),
  recommendation, reasons, rolling/block reward series, TM prediction
  accuracy/burst, used fraction and related learning series.
- Runtime aggregates per arm/scenario: mean drive, curiosity bonus, composed
  credit reward, credit channels, agenda/planning-mode fractions, EFE
  fallback rate, skill-proposal rate, joint/group action fractions, capacity
  flags from SP/TM indicators.
- Hierarchy diagnostics for the hierarchy arm (same pooling as the hierarchy
  protocol): emergent basins/levels/options/structure, spawn criteria statuses
  and rejection reasons, interrupts/relabels/terminations/failures/damage,
  sojourn/duration/precision/confidence, habitual confidence/selectivity/
  agreement, and goal-block summary (registry width/active-bits/next-slot,
  active/archived goal IDs, active goal levels and SDR bits by level from
  per-episode final hierarchy state). Flat-arm rows omit hierarchy
  diagnostics.
- Latency probes (informational, load-sensitive): both arms on
  `defend_the_center` seed 1, 200 runtime steps excluding fresh-episode
  boundary steps, with runtime init and episode-boundary step stats written to
  `latency.edn`.

## Reporting, artifacts and reproducibility

Artifacts under the new separate directory `results/learning-r2/`:
`protocol.edn`, `provenance.edn`, `episodes.jsonl` (all per-episode rows for
both arms), `summary.edn`, `diagnostics.edn`, `latency.edn`, `report.md` and
per-shard files under `results/learning-r2/shards/` (one shard per
arm/scenario/seed). The report compares honestly against frozen v5 baselines
and between arms, reports zero/partial hierarchy emergence or weak learning if
that is what occurs, and notes limitations. Shards contain no timing fields
and aggregate output is intended to reproduce byte-identically from committed
shards. Adoption is explicitly out of scope (`:adopted? false`); any tuning,
amendment or adoption requires a separate reviewed protocol.


## Amendment (2026-12-20): telemetry collection bugfix before publishing artifacts

After an internal first full 30-shard run (never committed or published),
a telemetry audit found two collection bugs that made pre-registered
diagnostics misleading:

1. Per-episode TM prediction-accuracy/burst metrics were snapshotted from the
   runtime state after the engine's terminal soft reset, which clears TM
   activity and therefore reported 0.0 for every episode. Episode rows now
   accumulate `holon.telemetry/temporal-activity` over non-terminal steps and
   report the per-episode mean plus step count (`tm-activity`), while final
   connection/used-cell snapshots remain unchanged.
2. Hierarchy goal-block SDRs are transiently cleared by the terminal episode
   reset, so the pre-registered final-state goal-block summary reported only
   registry counts and zero goal levels/SDR bits. Episode rows retain the
   final registry counts and now also record per-episode per-step peak/mean
   goal levels and goal-block SDR bits plus goal-level step fraction.
   The hierarchy goal-block diagnostics in the report use both final and
   peak/step summaries.
3. The shared runtime aggregate divided agenda/planning/action counts by a
   missing `:steps` diagnostic (producing raw counts rather than fractions);
   it now normalizes by the episode rows' `:steps` sum.

These are telemetry/diagnostic fixes only: arms, runtime configuration,
scenarios/hashes, seeds, episode/block counts and thresholds are unchanged.
All 30 scored shards and the aggregate/latency artifacts were regenerated
from the amended code commit after discarding the internal run; no scored
artifact from the first run is retained. The provenance records the amended
code commit as both source and shard commit.
