# Phase 8 results: Doom pixel conv front-end A/B

Status: **negative result; E2 conv front-end NOT adopted**. D4 stays on the
E1 8x6 tile-saliency encoder. Engine `src/holon` untouched; adapter/demo
changes only; no tuning. Pre-registration committed before tests/code/runs:
`demos/doom/PREREGISTRATION.md` "Phase 8 pixel encoder A/B" (5662115) plus
reporting-only amendment 89bdf3b; failing tests committed at 1ac0d76 before
implementation. E4 no-pooling ablation was skipped by the pre-registered
condition because E2 failed gates 1 and 3. No D4 adoption amendment or
official D4 rerun.

## Setup

- Arms: E1 control tiles (`basic_pixels`, hash `fnv1a32-f5a3d495`), E2 conv
  (`basic_pixels_conv`, `fnv1a32-84417dce`), E3 random projection
  (`basic_pixels_randproj`, `fnv1a32-9f8b9132`), E4 no-pooling conditional
  (`basic_pixels_nopool`, `fnv1a32-a1f87448`; scenario file committed, not
  run). Structured hashes unchanged (`basic` 5b25066f, `health_gathering`
  e3db6126, `defend_the_center` 42f1f773).
- Seeds 1-5 x 12 episodes, max-steps 75, frame-skip 4, policies agent,
  linear-q (random encoder-independent baseline); 627-bit feature width
  unchanged; same agent hyperparameters and raw episode reward threshold
  (raw >= 0.0).
- Sidecar adds 40x30 mean-pooled gray grid (1200 ints, `pixels_grid [40 30]`,
  payload `grid`; tiles retained). Fixed hand-designed 8 kernels (including
  pre-registered 8th `:dog-large`), 5x5 valid stride-2 18x13 maps, per-map max
  normalization, 3-sector x 4-band max pooling (bottom-up band b with
  far(3)/mid/mid/near(0)), top-2 bucket items/value >= 0.25, 12-bit
  class/sector/band code; E3 8 seeded Gaussian kernels (seed 20261218) same
  layout; exact definitions in pre-registration.

## Tests first

Added `doom/conv_test.clj` (synthetic blob position/sector/band and bearing
sign, moving blob motion kernel, uniform frame no items/threat 0/prox 0,
threshold/top-2 rule, weight sharing translation, determinism, E3/E2
sparsity/active-bit matching, pixel-code/E4 code layouts, fixture shape,
feature width 627, scenario hashes, structured golden observations/features),
`fixtures/structured_observe_golden.edn` captured from pre-Phase-8 code,
fixture `fixtures/pixels_grid_states.jsonl` (4 frames, 40x30 grid + 48 tiles
recorded from sidecar), integration grid payload test and full-width latency
test. Tests were observed failing before implementation (missing `doom.conv`
and scenarios) and committed at 1ac0d76.

Final demo unit suite: **44 tests / 387 assertions green**. Demo + sidecar
suite: **53 tests / 425 assertions green** on a quiet host (an earlier run
under host load showed the known structured `defend_the_center` p99
quiet-host caveat at 5.652 ms; rerun green). All Phase 8 tests pass,
including `phase8-conv-latency-budget-at-full-width`, which documents the
gate-3 failure rather than hiding it. Engine `src/holon` has no diff.

## Arm results (seeds 1-5 x 12 episodes; raw simulator reward)

| Arm | Policy | pooled mean | sd | reached | mean steps | fire-on |
|---|---|---:|---:|---:|---:|---:|
| E1 tiles control | agent | -127.550 | 211.91 | 28/60 | 37.0 | 0.6152 |
| E1 tiles control | linear-q | -173.733 | 180.76 | 18/60 | 49.8 | 0.2069 |
| E1 tiles control | random | -143.800 | 181.22 | 17/60 | 42.5 | (encoder-independent) |
| E2 conv | agent | -145.000 | 220.98 | 29/60 | 39.2 | 0.6560 |
| E2 conv | linear-q | -229.217 | 159.68 | 12/60 | 59.1 | 0.2202 |
| E2 conv | random | -143.800 | 181.22 | 17/60 | 42.5 | (encoder-independent) |
| E3 randproj | agent | -234.067 | 196.70 | 15/60 | 54.3 | 0.5683 |
| E3 randproj | linear-q | -211.950 | 168.77 | 15/60 | 56.4 | 0.2104 |
| E3 randproj | random | -143.800 | 181.22 | 17/60 | 42.5 | (encoder-independent) |

E1 reproduces committed D4 exactly (agent -127.55/28, linear-q -173.73/18,
random -143.80/17). Per-seed mean raw rewards (seeds 1..5):

| Arm / policy | seed 1 | seed 2 | seed 3 | seed 4 | seed 5 |
|---|---:|---:|---:|---:|---:|
| E1 agent | -28.75 | -77.92 | -107.92 | -245.67 | -177.50 |
| E1 linear-q | -312.08 | -58.00 | -211.08 | -186.67 | -100.83 |
| E1 random | -123.67 | -88.75 | -71.50 | -224.42 | -210.67 |
| E2 agent | -53.00 | -146.67 | -131.83 | -257.17 | -136.33 |
| E2 linear-q | -312.08 | -215.92 | -235.83 | -188.00 | -194.25 |
| E3 agent | -170.83 | -208.67 | -292.58 | -257.33 | -240.92 |
| E3 linear-q | -312.08 | -188.58 | -215.50 | -190.17 | -153.42 |

Random is encoder-independent and verified identical across E1/E2/E3 episode
rows.

## Reporting amendment stats (per decision; before attention focus)

| Arm / policy | threat rate | bearing non-nil | |bearing| mean / med / p10 / p90 / min / max | items mean / min / max | code bits mean / min / max |
|---|---:|---:|---|---|---|
| E1 agent | 1.000 | 0.000 | 0 / 0 / 0 / 0 / 0 / 0 | 6.00 / 6 / 6 | 48.00 / 48 / 48 |
| E1 linear-q | 0.999 | 0.000 | 0 / 0 / 0 / 0 / 0 / 0 | 6.00 / 6 / 6 | 48.00 / 48 / 48 |
| E2 agent | 0.000 | 0.000 | 0 / 0 / 0 / 0 / 0 / 0 | 15.78 / 14 / 16 | 189.36 / 168 / 192 |
| E2 linear-q | 0.000 | 0.000 | 0 / 0 / 0 / 0 / 0 / 0 | 15.69 / 14 / 16 | 188.28 / 168 / 192 |
| E3 agent | 1.000 | 1.000 | 0.0170 / 0.0174 / 0.0059 / 0.0273 / 0.0000 / 0.0356 | 16.00 / 16 / 16 | 192.00 / 192 / 192 |
| E3 linear-q | 0.999 | 0.999 | 0.0182 / 0.0193 / 0.0055 / 0.0270 / 0.0000 / 0.0538 | 16.00 / 16 / 16 | 192.00 / 192 / 192 |

Risk notes from the pre-registered reporting amendment are borne out: with
per-map max normalization every nonzero map yields ~16 items (E2 15.78 mean,
E3 16.00), the frozen raw 0.30 DoG-medium threat threshold never fires on E2
frames (threat rate 0, bearing nil; E2 has no pixel-derived threat/bearing
signal), while E3 random kernels saturate threat=1 on ~100% of decisions with
motion-slot bearing centroid near zero (|bearing| mean ~0.017). E1 is also
degenerate: tiles saturate threat=1 on 99.9% of decisions and report no
pixel-derived bearing (bearing non-nil 0.000). These frozen choices were not
tuned.

**Interpretation:** the negative result has two identified causes that are
harness/design, not evidence about conv features per se — (1) the frozen
target rule made the pixel-derived scalars degenerate (E2 threat rate 0.000
and no bearings because the DoG-medium response on normalized intensities
never reaches 0.30; E3 threat always 1 with |bearing| ~0.017; E1 also
degenerate: threat always 1, no bearing), so no encoder arm ever received a
usable aim/threat signal; (2) the interpreted conv classify (~2.04 ms) plus
the 40x30 grid JSON (~0.7 ms) breaks the realtime budget. Gate 2 (E2 beats E3
by +89.07 [+41.93,+132.42]) does show that locality/weight sharing yields
better features than width-matched random projections. D4 stays on tiles and
E4 was skipped by rule. A follow-up Phase 8b (pre-registered data-calibrated
target rule using fixed quantiles of the response distribution on recorded
frames, plus a native conv kernel for the budget) is NOT started and NOT
approved.

## Paired-seed bootstrap (10,000 resamples seed 20261217, percentile 95% CI)

Per-seed diffs are seeds 1..5.

| Contrast | mean | 95% CI | per-seed diffs |
|---|---:|---:|---|
| E2 - E1 (agent) | -17.450 | [-48.333, +17.550] | -24.25, -68.75, -23.92, -11.50, +41.17 |
| E3 - E1 (agent) | -106.517 | [-156.850, -48.100] | -142.08, -130.75, -184.67, -11.67, -63.42 |
| E2 - E3 (agent) | +89.067 | [+41.933, +132.417] | +117.83, +62.00, +160.75, +0.17, +104.58 |
| E1 - random (agent) | +16.250 | [-20.900, +59.333] | +94.92, +10.83, -36.42, -21.25, +33.17 |
| E2 - random (agent) | -1.200 | [-53.850, +51.450] | +70.67, -57.92, -60.33, -32.75, +74.33 |
| E3 - random (agent) | -90.267 | [-163.217, -34.700] | -47.17, -119.92, -221.08, -32.92, -30.25 |
| E2 - E1 (linear-q) | -55.483 | [-113.700, -5.483] | +0.00, -157.92, -24.75, -1.33, -93.42 |
| E3 - E1 (linear-q) | -38.217 | [-88.867, -2.283] | +0.00, -130.58, -4.42, -3.50, -52.58 |
| E2 - E3 (linear-q) | -17.267 | [-32.233, -3.200] | +0.00, -27.33, -20.33, +2.17, -40.83 |
| E1 - random (linear-q) | -29.933 | [-133.417, +65.183] | -188.42, +30.75, -139.58, +37.75, +109.83 |
| E2 - random (linear-q) | -85.417 | [-166.533, -4.300] | -188.42, -127.17, -164.33, +36.42, +16.42 |
| E3 - random (linear-q) | -68.150 | [-152.933, +16.633] | -188.42, -99.83, -144.00, +34.25, +57.25 |

## Gates and decision

| Gate | Requirement | Result | Status |
|---|---|---|---|
| 1 | E2 agent mean >= -100.0; reached >= 27/60; E2-E1 CI lower > 0; E2-random CI lower > 0 | mean -145.000 FAIL; reached 29/60 PASS; E2-E1 -17.450 [-48.333,+17.550] FAIL; E2-random -1.200 [-53.850,+51.450] FAIL | FAIL |
| 2 | E2 agent beats E3 agent, CI lower > 0 | E2-E3 +89.067 [+41.933,+132.417], lower > 0 | PASS |
| 3 | E2 full-width latency median <= 2.0 ms, p99 <= 5.0 ms | median 4.685 ms, p99 10.996 ms | FAIL |
| 4 | reruns reproduce rows exactly | E1/E2/E3 all policies exact; external run1 vs run2 JSONL SHA-256 identical | PASS |
| 5 | structured scenarios bit-identical | golden observations/features + structured hashes pass; no code path change when `:pixels-only` false | PASS |

Gate 2 is a real pass (E2 structure beats E3 random projection strongly, not
"width not structure": locality/weight sharing yields better features than
width-matched random projections), but gates 1 and 3 fail, so **E2 is not
adopted**; D4 stays on E1 tiles. The failures are harness/design causes
(degenerate frozen target rule across all encoders; interpreted conv +
40x30 grid JSON realtime overrun), not evidence against conv features per
se. E4 was skipped by rule (`E2 did not pass all gates`). Optional Phase 8b
is not started and not approved.

## Latency (basic_pixels family agent, frame-skip 4, seed 1, 1200 steps)

| Arm | decisions / resets | e2e median | p95 | p99 | mean | max | sidecar JSON+decode med / p99 | classify med / p99 | agent compute med / p99 | reset med / p99 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 tiles | 1172 / 28 | 2.447 ms | 4.112 | 7.272 | 2.711 | 26.309 | 0.248 / 1.008 ms | 0.474 / 0.614 ms | 1.492 / 2.315 ms | 3.950 / 6.217 ms |
| E2 conv | 1175 / 25 | **4.685 ms** | 6.685 | **10.996** | 5.028 | 19.455 | 0.715 / 2.096 ms | **2.038 / 2.382 ms** | 1.654 / 2.862 ms | 7.886 / 9.560 ms |
| E3 randproj | 1178 / 22 | 4.533 ms | 6.610 | 10.197 | 4.881 | 18.681 | 0.654 / 5.753 ms | 2.068 / 2.389 ms | 1.468 / 2.785 ms | 8.078 / 12.671 ms |

Gate 3 fails: E2 median 4.685 ms > 2.0 ms and p99 10.996 ms > 5.0 ms; the
conv classify stage alone is ~2.04 ms median (sidecar JSON+decode 0.715 ms
median reported separately; agent compute 1.654 ms median). E1 tiles under
the same `basic_pixels` run also exceeds the 2 ms median (2.447 ms), so the
pixel scenario baseline overhead contributes; no tuning was done.

## Reproducibility, structured bit-identity and artifacts

- Rerun gate: all E1/E2/E3 agent/linear-q/random episode rows reproduced
  exactly on the in-run second pass; two full external runs produced
  SHA-256-identical JSONL trial files.
- Structured bit-identity: `fixtures/structured_observe_golden.edn` matches
  current `classify/observe` plus `agent/feature-vector` on all committed
  structured fixture states; structured config hashes unchanged
  (`basic` fnv1a32-5b25066f, `health_gathering` fnv1a32-e3db6126,
  `defend_the_center` fnv1a32-42f1f773); no code path change when
  `:pixels-only` is false.
- New scenario hashes: `basic_pixels_conv` `fnv1a32-84417dce`,
  `basic_pixels_randproj` `fnv1a32-9f8b9132`, `basic_pixels_nopool`
  `fnv1a32-a1f87448`; `basic_pixels` unchanged `fnv1a32-f5a3d495`.
- Fixture: `demos/doom/fixtures/pixels_grid_states.jsonl` (4 frames; grid
  1200 ints, tiles 48 ints; copy under results fixtures). Structured golden
  fixture also copied under results fixtures.
- Artifacts under `demos/doom/results/phase8-pixel-encoder/`:
  `e1-tiles-{agent,linear-q,random}.jsonl`,
  `e2-conv-{agent,linear-q,random}.jsonl`,
  `e3-randproj-{agent,linear-q,random}.jsonl`, `summary.edn`, `latency.txt`,
  `latency.edn`, `report.txt`, `fixtures/`. E4 has no run artifacts
  (skipped); its scenario file remains for a future pre-registered run.
- Runner: `doom.phase8` (`all` and `latency` modes). No engine `src/holon`
  changes; no tuning; D4 stays on tiles and official D4 artifacts are
  unchanged.
