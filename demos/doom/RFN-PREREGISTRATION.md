# Unified sensorimotor Doom evaluation (rfn) pre-registration

Registered before the controlled rfn run on 2026-12-19. This protocol is
separate from the official v5 preregistration and accepted v5/tuning-r1
artifacts. It evaluates the new unified sensorimotor runtime arm in Doom; it
does not change engine or Doom defaults, and it does not adopt an arm
automatically.

## Scope and frozen reference

- Scenarios: committed `basic`, `health_gathering`, `defend_the_center`
  files with their existing content hashes, frame-skip, max-steps and
  episode thresholds from `PREREGISTRATION.md`.
- Seeds: paired `1,2,3,4,5`; episodes per seed: **60**; block size: **12**.
- Frozen reference: committed `results/effectiveness-v5/summary.edn`
  controls (`:controls :default` for `agent`, `linear-q`, `scripted`,
  `random`) on the same scenarios/seeds/episodes. The new arm is run on the
  same scenario configs; existing v5 and tuning artifacts are read-only.
- Raw simulator reward per episode is logged and used for thresholds and
  comparisons; the runtime's internal learning reward uses the scenario
  `doom.env/reward-for` shaping and homeostatic drive reduction separately.
- No seed, scenario or episode is dropped. Results are reported honestly
  against the strongest frozen baseline per scenario regardless of outcome.

## Evaluated arm: `sensorimotor-runtime`

Implemented by `doom.sensorimotor` on `holon.sensorimotor.runtime`; all Doom
mapping lives in `demos/doom` and engine code remains domain-free.

- Observation: Doom structured classified observation -> 4x4 numeric frame
  (3 columns of entity salience by sector x 3 rows of distance; fourth
  column normalized health, ammo fraction, threat, aim alignment) through
  the generic tiled visual adapter (`grid [2 2]`, `buckets 4`,
  `active-bits 2`, change/contrast/mean blocks -> 48 feature bits).
- Action space: scenario action groups (`turn` x `fire`, `turn` x `move`)
  as one shared multi-group action space with 12 bits/action.
- Core loop: SP (16 columns, activation 0.25) -> action-conditioned TM
  (16 columns x 1 cell) with efference copy -> scope/lattice with non-negative
  reward observation -> regions/codespace/action model -> decision.
- Decision: recursive EFE (horizon 2, gamma 0.9, beam width 4) over grounded
  drive preferences + habitual sparse Q(lambda) proposal + Bayesian arbiter
  + short-term skill proposal combined with temperature softmax at planning
  uncertainty threshold 0.35.
- Integration blocks (all default-off outside this arm): needs from the
  scenario drive `goals/drive-features` observation/descriptor lanes; ranked
  priority agenda (`max-entries 16`, floor 0.01, ttl 500, hysteresis 0.1);
  curiosity (`beta 0.5`, max bonus 1.0, critical-drive gate 0.75);
  grounding with 4 active states, need-bin + event outcome schema
  (threshold 0.05) and beta 1.0 preferences; skill tables width 16, actions
  = joint action count, event horizon 1, epsilon 0; credit weights drive/env/
  feedback 1.0 and curiosity 0.25; environments reset the sidecar through
  the runtime env observe callback. No learning rates/weights were selected
  by looking at rfn outcomes.

## Metrics and diagnostics

- Pooled per-scenario mean reward, SD, mean steps, threshold reached count,
  per-seed means, 12-episode block means.
- Paired comparison against each frozen v5 control/baseline using per-seed
  mean differences and the shared 10,000-resample paired bootstrap seed
  20261217 (95% percentile interval); delta is new minus frozen.
- Learning diagnostics via `holon.telemetry/learning-diagnostics` (progress
  status, capacity status from SP/TM indicators, recommendation) over all
  60 episodes per scenario, plus runtime aggregates: mean total drive,
  curiosity bonus, composed credit reward, separate credit channels,
  agenda-active fractions, planning-mode/EFE fallback rates, skill-proposal
  rate, joint/group action fractions, and capacity flags.
- Latency probe: `defend_the_center` seed 1, 200 non-reset runtime decisions,
  reporting runtime step and episode reset wall-clock mean/median/p99
  (informational; load-sensitive).

## Reporting and adoption

Artifacts under `results/rfn/`: `protocol.edn`, `provenance.edn`,
`episodes.jsonl`, `summary.edn`, `diagnostics.edn`, `latency.edn`,
`report.md` and per-shard files under `results/rfn/shards/`. Adoption is
explicitly out of scope for this first controlled run (`:adopted? false`);
the report must compare honestly against frozen v5 defaults and state
limitations. Any suggested follow-up tuning or adoption requires a separate
reviewed protocol/amendment.
