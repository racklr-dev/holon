# Phase 8 results: Doom pixel conv front-end A/B

Status: pre-registered (skeleton committed before tests, encoders and runs).
Pre-registration: `demos/doom/PREREGISTRATION.md` "Phase 8 pixel encoder A/B".

## Setup

- Engine `src/holon` untouched; adapter/demo changes only.
- Arms: E1 control tiles (`basic_pixels`), E2 conv front-end
  (`basic_pixels_conv`), E3 random-projection control
  (`basic_pixels_randproj`), E4 no-pooling ablation (`basic_pixels_nopool`,
  conditional on E2 passing all gates).
- Seeds 1-5 x 12 episodes, max-steps 75, frame-skip 4; policies agent and
  linear-q (random encoder-independent baseline).
- Scenario hashes and frozen kernel/encoder values: see pre-registration.

## Tests first

(to be filled after implementation and green gates)

## Arm results

(to be filled: per-arm/policy pooled raw mean, sd, reached, steps, action
distribution, per-seed means, for E1/E2/E3 and E4 if run)

## Paired-seed bootstrap

(to be filled: every contrast with mean difference, 95% CI, per-seed diffs)

## Gates

(to be filled: gate 1-5 pass/fail arithmetic; adoption decision; E4
conditional decision)

## Latency

(to be filled: E2 full-width 40x30 grid end-to-end median/p99 and breakdown
including sidecar JSON+decode separately; E1/E3 context)

## Reproducibility and structured bit-identity

(to be filled: rerun row equality; structured config hashes and golden
observations/features comparison)

## Fixtures and artifacts

(to be filled: `demos/doom/fixtures/pixels_grid_states.jsonl`, results dir
`demos/doom/results/phase8-pixel-encoder/` trials JSONLs, `summary.edn`,
`latency.txt`, fixtures)
