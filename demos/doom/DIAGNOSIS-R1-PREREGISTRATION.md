# Doom diagnosis round 1 (diagnosis-r1) pre-registration

> Post-cutover note: the pre-registered linear proposal-weight variants below
> describe the historical protocol and frozen `results/diagnosis-r1/`
> artifacts. After the Stage 5b single-path cutover the `model_sweep_common`
> diagnosis configs were migrated to the unified log-linear `:log-*` options
> (`:log-skill-weight`, `:log-habitual-weight`, `:log-efe-precision`,
> `:log-arbiter-precision`); see `docs/CUTOVER-CLEANUP-MAP.md`.

Registered before the controlled diagnosis-r1 screening run on 2026-12-20.
Separate from official v5, tuning-r1, rfn, hierarchy, learning-r2 and
model-size-sweep protocols/artifacts. It evaluates diagnosis-driven,
adapter-level proposal-weight fixes for the short-term skill dominance
identified in `docs/DOOM-LEARNING-DIAGNOSIS.md`; it does not change engine or
Doom defaults, does not modify accepted artifacts and does not adopt an arm
automatically. Wiring probes/smokes are excluded from scored artifacts.

## Hypothesis and variants

The learning-r2 diagnostics and an excluded decision probe found that the
short-term skill proposal becomes one-hot on a single action after a few
steps and, at its combined weight (~0.20), locks the Doom action policy onto
non-firing actions (defend fire-on <1%, zero kills). The fix tested here is
adapter config only (all under `demos/doom`, no engine layout/default
changes): adjust the pre-registered `:combine` proposal weights through the
existing Doom model-profile plumbing.

- Scenarios: committed `basic`, `health_gathering`, `defend_the_center` with
  existing config hashes/frame-skip/max-steps/thresholds.
- Arm: `flat` (`sensorimotor-flat` configuration: no hierarchy stage, no goal
  blocks, apical width 0, persistent per scenario/seed across episodes with
  terminal soft reset and sidecar reset on next fresh frame), same runtime
  mapping/config as learning-r2 `sensorimotor-flat` except the proposal
  weights below.
- Variants:
  - `medium`: baseline Doom defaults (no `:combine` override; EFE 0.7 /
    habitual 0.2 / arbiter 0.1 + default skill weight, learning-r2 flat).
  - `noskill`: combine weights `:weights-high {:efe 0.7 :habitual 0.2
    :arbiter 0.1 :skill 0.0}` and `:weights-low {:efe 0.2 :habitual 0.5
    :arbiter 0.3 :skill 0.0}` (same speed-mixture weights as baseline except
    skill weight is zero; planning uncertainty threshold unchanged 0.35).
  - `habit-major`: both `:weights-high` and `:weights-low` use the fast
    mixture `{:efe 0.2 :habitual 0.5 :arbiter 0.3 :skill 0.0}` (remove skill
    dominance and let the reward-learned habitual/arbiter proposals outweigh
    deliberative EFE during all phases).
- Screening: paired seeds `1,2,3`; `24` episodes/seed; block size `12`;
  3 variants x 3 scenarios x 3 seeds x 24 episodes = **648** episodes total
  (flat arm). Seeds `4,5` are held out. Frozen reference read-only.
- Selection: rank non-medium variants by the mean over scenarios of
  `(variant - medium paired-seed mean reward difference) / (pooled
  screening episode reward SD of medium for that scenario)`; ties by
  variant order (`noskill`, `habit-major`). Always validate `medium` and the
  top-ranked candidate on held-out seeds `4,5`, `60` episodes/seed, all
  scenarios (flat arm; 720 episodes if two variants) under
  `results/diagnosis-r1/validation/`.
- Metrics/diagnostics: pooled mean reward/SD/steps/reached, per-seed means,
  12-episode block means, paired bootstrap (10,000 resamples seed 20261217)
  variant - medium and frozen v5 comparisons, learning diagnostics
  (`:block-size 12 :window 24 :min-episodes 12 :patience 1
  :capacity-window 12 :min-capacity-observations 2`), runtime aggregates
  (normalized proposal/planning/group fractions, fallback/skill rates,
  drive/curiosity/credit), per-step TM activity, and informational latency
  probes for the validated variants on defend seed 1 (200 steps).
- Artifacts under new `results/diagnosis-r1/` and
  `results/diagnosis-r1/validation/`: `summary.edn`, `diagnostics.edn`,
  `protocol.edn`, `provenance.edn`, `episodes.jsonl`, `report.md`, `latency.edn`
  and per-shard files under `shards/`; shards/aggregate must reproduce
  byte-identically. Adoption is explicitly out of scope (`:adopted? false`);
  all variants are reported and any larger adoption/tuning decision remains
  for joint review.

## Amendment (before held-out validation): validate both non-medium candidates

The pre-registered standardized ranking score selected `habit-major` as the
top non-medium variant (21.03 vs `noskill` 19.56) because defend's small
episode SD makes its standardized delta dominate the average. Screening
showed `noskill` was positive on all three scenarios (basic +200.58,
defend +6.78, health +24.00 vs `medium`), while `habit-major` was positive
on basic/defend but negative on health (-39.17). Before observing or
retaining any held-out validation output (an initial validation launch was
stopped before any shard completed), this amendment pre-registers validation
of `medium`, `noskill` and `habit-major` on held-out seeds 4-5 x60 episodes
for all three scenarios (flat arm; 1,080 episodes), reporting all paired
deltas vs `medium` and screening consistency without cherry-picking.
