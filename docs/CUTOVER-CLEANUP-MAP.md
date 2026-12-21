# Post-cutover cleanup map (`holon-qdz.11`)

Audit date: 2026-12-21, after the Stage 5b single-path promotion
(`holon-qdz.7`) and before the final Stage 6 provenance pass. Scope: `src/`,
`demos/`, `bench/src`, tests and docs. The goal is one canonical implementation
per active mechanism, no stale mode switches or dead runtime options, and no
new quality/duplicate/lint deltas.

## Removed legacy seams and dead code

| Area | Removed / migrated | Replacement or rationale |
|---|---|---|
| Runtime mode | `:inference-mode` (`:legacy`/`:hierarchical`), `hierarchical-inference-config/modes`, `inference-mode`, legacy runtime branch, mode validation | Every runtime builds the `:inference` state and runs the unified hierarchical engine before decisions. |
| State belief | Runtime scope-soft centroid helpers (`scope-candidates`, `top-k-similarities`, `scope-soft-belief`, `decision-state-belief`) and `:state-belief-mode` | Exact tree-BP `q_0` belief is the only state-belief path; perception benchmark's `:scope-soft` centroid baseline is an external benchmark comparator, not a runtime seam. |
| Precision attention | `src/holon/sensorimotor/precision_attention.clj`, runtime `:precision-gain?` resolution/gating path and scalar precision-attention helpers | Inference control `Pi_ctrl`/novelty mass generate attention maps through the retained `attention/precision-salience-map` API; optional learning-rate modulation uses `:inference-gain?` and `hierarchical-inference-control/gain-factor`. |
| Top-down runtime seam | `hierarchy-runtime/decision-opts`, `merge-decision-opts`, `attention-salience`, `hierarchy/top-down-efe-opts` and the old `decision-efe-opts` grounding argument | Runtime EFE consumes the control channel's `:state-prior`/`:state-prior-precision`; `goals/attenuate-top-down-precision` remains the canonical safety gate inside `inference-control/control-precision`. The hierarchy planner's persisted top-down potential/refresh remains internal hierarchy-stage option planning. |
| Decision combination | `combine-linear`, linear weight/conversion helpers, `:weights-high`, `:weights-low`, `:planning-uncertainty-threshold`, `:combination-mode :linear` | Unified log-linear `decision/combine-proposals` is the only path; `:log-*` options, selection-mode sampling and `:policy-complexity` remain. |
| Benchmarks | Legacy benchmark arms, legacy scenario configuration branches, Stage 5a `bench/src/holon/bench/inference_promotion.clj` runner and its live-run test | `holon.bench.hierarchical-inference` runs the single-path ablation matrix with all Stage 5a `:ablate` arms (`:fixed-G`, `:fixed-Pi`, `:top-down-only`, `:no-emission`, `:no-habit-prior`, `:no-F-growth`, `:shuffled-coupling`, `:zero-Pi`, `:no-coupling`, `:shuffled-goal`) plus frozen/random controls. Pre-cutover Stage 4/5a artifacts remain frozen and are guarded by artifact-roundtrip tests. |
| Doom config | `:combine {:planning-uncertainty-threshold 0.35}` in `doom.sensorimotor`; `:weights-high`/`:weights-low` model-sweep diagnosis variants | Migrated to empty/default log-linear combine and `:log-*` keys; `DOOM` unit tests and historical protocol notes updated. |
| Dead inference config | Hierarchical-inference `:max-states` and `:max-basins` (validated but never read) | Removed from defaults and validation; state/basin bounds remain owned by grounding/hierarchy config. |
| Dead helpers | `emission/validate-option`, `arbiter/forget-dt`/`forget-var`, `grounding/valid-modality-weight?`/`merge-region-maps`, `hierarchy-sync/invalid!`, `agenda/top-concern`, `semimarkov/shock-discount-portal`, `preference/drive->log-preference` | Removed after static cleanup and test verification; no callers or documented API remained. |

## Preserved intentional mechanisms

- `goals/attenuate-top-down-precision`: canonical drive/floor/urgency/surprise/
  escape safety gate used by `inference-control/control-precision`.
- Bellman-max diffusion (`holon.agent.graph/diffuse-potential`) for portal and
  control-channel subgoal potentials.
- Anti-dwell/settle and sojourn/escape shaping (`holon.agent.efe-extensions`,
  `grounding/outcome-utilities`, `hierarchy-planner`).
- Hierarchy failure/damage risk penalties (`hierarchy-risk`), deterministic
  greedy/min-continuation EFE and option search, CUSUM `g_safe` shock/damage
  attenuation, exact conjugate region filters, Gamma-Poisson semi-Markov
  timing, sparse emission/coupling caps and EDN purity.
- `hand`/`arbiter`/`skill`/`curiosity`/`agenda`/TM/region channels: still
  active in the single runtime path; retiring competing objective streams is
  the separate empirical post-cutover task `holon-qdz.10`, not a dead-code
  deletion.
- Pure/native parity kernels (policy, lattice, spatial, GLA, columns) and
  benchmark/perception baseline helpers are intentional dual implementations
  documented in `docs/DUPLICATION-NOTES.md`; the only remaining `unused-public`
  cleanup entries are the slot-indexed policy pure twins kept for parity.
- Frozen accepted artifacts and pre-cutover protocol docs: `bench/results/`,
  `demos/doom/results/`, `demos/doom/fixtures/`, parked `spatial-s1b2` files,
  Stage 4/5a summaries and their historical gate/preregistration docs remain
  unchanged.

## Quality before/after (clean static profile, jolt-metrics v0.9.0)

Before (reviewed baseline from clean archive `2733f46`):

- files=407, functions=7117, loc=135092, queue=926 (331 critical / 595
  warning), lints=91, duplicate families=128, duplicate-top-level-defs=0.

After `holon-qdz.11` cleanup (verified from clean archive `1e2d5cf`; engine
1029 tests / 206,285 assertions, bench 55 / 3,702, Doom unit 109 / 3,971
(sidecar skipped, not claimed), C0 PASS 20/20 with summary/rows/calibration
hashes unchanged and quality selftest 15 / 76):

- files=407, functions=7108, loc=135005, queue=925 (331 critical / 594
  warning), lints=91, duplicate families=128, duplicate-top-level-defs=0.
- Queue delta vs baseline: fixed=1, improved=0, worse=0, new=0. Lint delta:
  new-or-worse warning/error=0, new-info=0. Duplicate-family delta: new=0,
  fixed=0, unchanged=128.
- The quality gate passes with zero new/worse entries; the baseline refresh
  for the final Stage 6 commit and clean-archive verification are recorded in
  `docs/QUALITY-BASELINE-REVIEW.md`.
