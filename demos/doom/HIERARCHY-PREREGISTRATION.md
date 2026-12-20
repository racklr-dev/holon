# Opt-in hierarchy Doom evaluation (hier) pre-registration

Registered before the controlled hierarchy run on 2026-12-20. This protocol
is separate from the official v5 preregistration, accepted v5/tuning-r1
artifacts and the earlier rfn protocol/results. It evaluates the opt-in
hierarchy sensorimotor arm in Doom; it does not change engine or Doom
defaults, does not modify accepted artifacts, and does not adopt an arm
automatically. Small wiring smokes, if any, are not scored and are excluded
from the artifacts.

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

## Evaluated arm: `sensorimotor-hierarchy`

Implemented by `doom.hierarchy` over `holon.sensorimotor.runtime` with all
Doom mapping/config/diagnostics under `demos/doom`; engine code remains
domain-generic.

- Same Doom map and shared runtime configuration as rfn: classified
  observation -> 4x4 frame through the generic tiled visual adapter
  (`grid [2 2]`, `buckets 4`, `active-bits 2`, 48 feature bits); scenario
  multi-group action space (12 bits/action); SP 16 columns; action-conditioned
  TM 16x1; scope/lattice/regions/grounding; EFE horizon 2/gamma 0.9/beam 4 +
  habitual Q(lambda) + arbiter + skill; needs/curiosity/agenda/credit/skill
  blocks unchanged from `doom.sensorimotor/runtime-config`.
- Opt-in hierarchy stage enabled through `:hierarchy` with the fixed config
  `{:enabled? true :min-basin-size 1}` merged over engine hierarchy defaults
  (max-levels 4, max-degree 8, max-basins 8, min-clusters 2, max-clusters 8,
  min-timescale-separation 1.5, min-dwell-ratio 0.75, max-boundary-flux 0.25,
  min-edge-count 1, prior 1.0, forget 0.99, duration prior 1/1,
  duration-discount-mode expected, duration-cost-mode mean,
  consolidation-interval 64, min-evidence-observations 20, partition
  hysteresis 2 cadences/0.5 overlap, spawn-min-evidence 20, spawn-max-levels
  4, interrupt-quantile 2.0, hindsight-weight 1.0, top-down defaults,
  level-horizon 2, level-gamma 0.95, level-beam-width 4,
  option-exploration-weight 1.0, failure/damage risk weights 1.0,
  goal-block-width 64, goal-active-bits 4). `:min-basin-size 1` is the only
  override because Doom's adapter-grounded state map has at most three phase
  states (`:explore`, `:combat`, `:retreat`); no value was selected from
  observed episode outcomes.
- TM apical width is initialized to 16 (goal block active bits 4 x
  max-levels 4) so active goal/option SDR bits enter TM apical context through
  the engine's existing efference-copy wiring; the shared descriptor gains
  the engine's `:goal/level-*` blocks and habitual/arbiter joint SDRs are
  widened by the engine. No engine default or Doom default changes.
- Persistent runtime per shard: one runtime is constructed per scenario/seed
  and run through all 60 episodes (`:episode-reset? true`). Terminal frames
  use the engine's episode soft reset (preserving learned hierarchy/sparse
  models, TM/habitual/grounding learning and stable IDs) and the adapter
  resets the sidecar on the first step of the next episode. This differs from
  rfn (fresh runtime each episode); the frozen comparison is against v5
  controls, which also learn across episodes within a seed.
- Determinism/EDN safety are inherited from the engine; no Doom tuning,
  defaults, adoption or parked S1b-2 changes.

## Metrics and diagnostics

- Pooled per-scenario mean reward, SD, mean steps, threshold reached count,
  per-seed means, 12-episode block means.
- Paired comparison against each frozen v5 control/baseline using per-seed
  mean differences and the shared 10,000-resample paired bootstrap seed
  20261217 (95% percentile interval); delta is new minus frozen.
- Learning diagnostics via `holon.telemetry/learning-diagnostics` (progress,
  capacity from SP/TM indicators, recommendation) and runtime aggregates:
  mean drive, curiosity bonus, composed credit reward, credit channels,
  agenda/planning-mode fractions, EFE fallback rate, skill-proposal rate,
  joint/group action fractions, capacity flags.
- Hierarchy diagnostics (per scenario, pooled over episodes; plus per-episode
  row diagnostics and final per-seed state):
  - emergent basins/levels/options: max and mean level count, final level
    counts/basins/options/transition rows per level, relational/level-2+ step
    fractions, active level and active option-kind (stay/reach/none)
    fractions, selected option-kind counts, spawns/splits/merges/
    consolidations/boundary-crossings/top-down-applied counters;
  - spawn criteria: consolidation evaluations, spawn result status counts
    (spawned/rejected/pending), rejection reason counts (`:flat`,
    `:low-dwell`, `:high-boundary-flux`, `:diameter-within-horizon`,
    `:low-timescale-separation`, `:insufficient-evidence`,
    `:no-sustained-residual`, capacity reasons, etc.), and mean candidate
    basins/diameter/transitions;
  - interrupts and hindsight relabels: interrupt count, causes
    (`:shock`/`:timeout`), mean interrupt elapsed, relabel counts/events,
    termination counts/durations, failure-count and damage-total deltas;
  - sojourn/duration/precision: active relational sojourn mean/max, observed
    termination and interrupt durations, final Gamma-Poisson duration
    posterior node count/mean/max/upper bound, top-down precision raw/
    effective/gate means, fraction of positive effective precision and
    mean attenuation components, relational-level EFE margin/confidence/
    planning-uncertainty means;
  - habitual confidence/selectivity: mean habitual selection weight
    (confidence), mean habitual proposal top-probability (selectivity) and
    top-two gap, greedy-vs-chosen agreement rate, plus planning-mode
    fractions; EFE terms/risk remain in engine telemetry.
- Latency probe: hierarchy arm on `defend_the_center` seed 1 with persistent
  runtime and episode reset, 200 steps: runtime step (excluding fresh-episode
  boundary steps) and fresh-episode boundary step wall-clock mean/median/p99
  plus runtime initialization, informational and load-sensitive.

## Reporting and adoption

Artifacts under `results/hierarchy/`: `protocol.edn`, `provenance.edn`,
`episodes.jsonl`, `summary.edn`, `diagnostics.edn`, `latency.edn`,
`report.md` and per-shard files under `results/hierarchy/shards/`.
Adoption is explicitly out of scope (`:adopted? false`); the report compares
honestly against frozen v5 baselines, reports zero/partial emergence if that
is what occurs, and notes limitations. Any tuning/adoption or interpretation
claim requires a separate reviewed protocol/amendment.
