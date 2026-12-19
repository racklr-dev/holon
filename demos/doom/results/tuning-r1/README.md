# Doom tuning round 1: diagnostics-guided TM sizing sweep

## Protocol (fixed before running the sweep)

- **Code baseline:** accepted remediation/diagnostics HEAD `3812bdc` plus
  `41ac1f4` (config-list CLI option only; no agent/default changes).
- **Scope:** default Doom agent path on `basic` and `defend_the_center`
  (scenario config hashes `fnv1a32-5b25066f` and `fnv1a32-42f1f773`), paired
  seeds `1,2,3,4,5`, **40 episodes per seed/config/scenario** (200 episodes
  per config/scenario; 3200 episodes total across 8 configs x 2 scenarios).
  Attention, policy/critic/credit/needs, scenario config, sidecar, and all
  non-TM feature blocks are unchanged; only the TM context block size
  (`:tm-size`) varies.
- **Budget rationale:** the earlier 3-seed x 12-episode sweep (432 episodes)
  was a quick smoke screen; 40 episodes gives ~13 reward blocks and a 10-episode
  capacity window per seed/config, with 5 paired seeds, while still running in
  a few minutes (two scenario processes in parallel).
- **Configs (columns x cells/column = TM cells; feature width = 371 + cells):**
  baseline `64x4` (256 cells, width 627), `64x8` (512, 883), `64x16` (1024,
  1395), `64x32` (2048, 2419), `128x4` (512, 883), `128x8` (1024, 1395),
  `256x4` (1024, 1395), `256x8` (2048, 2419). This spans baseline through
  wider cells-per-column and more columns.
- **Outcomes (all reported, no cherry-picking):**
  - Raw episode reward mean/sd, reached count / 200 (episode threshold:
    `basic` reward >= 0.0; `defend_the_center` reward >= 2.0), mean steps and
    per-seed means.
  - Paired-seed comparisons against baseline `64x4` using the generic
    `holon.sweep` paired bootstrap (10,000 resamples, seed `20261217`,
    non-inferiority margin 0): diff and 95% CI per config/scenario, with
    `:non-inferior?` / `:superior?` flags. No adoption gate or default change
    is inferred from this sweep.
  - State memory bytes (TM arrays + agent arrays, total), per-trial elapsed
    latency ms (whole 40-episode config/seed trial; p50/p99/mean across 5
    seeds), and per-episode telemetry: TM used/unused/dead cells, prediction
    accuracy, burst rate, live synapses, action entropy, trace occupancy/norm.
  - Learning-health diagnostics via `holon.telemetry/learning-diagnostics`:
    per-config diagnostics pool the 5 seeds' 40 episode rows by episode index
    (40 aligned episodes; numeric average, boolean OR for nested snapshots),
    reporting progress status (`:improving`/`:plateaued`/`:peaked-declining`),
    capacity status (`:headroom`/`:pressure`/`:saturated`), reasons,
    informational recommendation and trend series/charts; per-trial records
    retain per-seed diagnostics. Look for paired reward gain, plateau with
    headroom (representation/learning-param bottleneck), or pressure/saturation
    (sizing signal), and compare against the existing 3x12 sweep.
- **Limits up front:** only the default agent and two scenarios; only one
  sizing family (TM columns/cells); no tuning of learning rates, policy/value
  capacity, features, rewards, or episode budget; stochastic Doom spawns with
  paired seeds; diagnostics are informational and never auto-adjust defaults.
  A clear sizing signal would motivate a next controlled step (e.g., targeted
  capacity vs learning-parameter comparison), not adoption.

## Commands (from `demos/doom`)

```sh
DOOM_PYTHON=<doom-venv>/bin/python jolt -M:doom -m doom.size-sweep \
  --scenario basic --seeds 1,2,3,4,5 --episodes 40 \
  --configs 64x4,64x8,64x16,64x32,128x4,128x8,256x4,256x8 \
  --out-dir results/tuning-r1
DOOM_PYTHON=<doom-venv>/bin/python jolt -M:doom -m doom.size-sweep \
  --scenario defend_the_center --seeds 1,2,3,4,5 --episodes 40 \
  --configs 64x4,64x8,64x16,64x32,128x4,128x8,256x4,256x8 \
  --out-dir results/tuning-r1
```

Artifacts per scenario: `summary.edn`, `sweep.edn`, `runs.edn`,
`telemetry.edn`, `telemetry.jsonl`, `report.html`; `provenance.edn` at the
tuning round root records protocol/config/command metadata.

## Status: pre-fix baseline

**This round is a pre-fix baseline.** It was run at code `41ac1f4` (parent
accepted diagnostics HEAD `3812bdc`) *before* the upcoming agent/HTM
correctness waves (`holon-k1z`, `holon-yw9`, `holon-bwo`, `holon-d50`,
`holon-hmf`, `holon-tu2`, `holon-rfn`). Keep these artifacts as the
pre-fix reference; do not adopt configs or change defaults from it. Wave 1
and later fixes intentionally change default behavior, so a new tuning round
in a new directory is needed after those fixes.

## Results (5 seeds x 40 episodes = 200 episodes/config/scenario; 3200 total)

Run elapsed wall time: 212s (two scenario processes in parallel). The sweep
completed with all 8 configs healthy in both scenarios.

### basic (`fnv1a32-5b25066f`)

| Config (cols x cells = total) | Mean reward (sd) | Reached /200 | Paired diff vs 64x4 [95% CI] | NI / SUP | State bytes | Trial ms p50/p99/mean | TM used/unused | Pred acc / burst | Diag progress / capacity / action |
|---|---:|---:|---|---|---:|---|---:|---|---|
| 64x4 = 256 (baseline) | 20.82 (14.64) | 158 | 0 [0,0] | yes / no | 125,184 | 913 / 1157 / 941 | 35.4 / 220.6 | 0.414 / 0.356 | plateaued / headroom / change-representation-or-learning-params |
| 64x8 = 512 | 12.07 (22.66) | 154 | -8.75 [-32.57, 12.15] | no / no | 146,116 | 1144 / 1321 / 1136 | 41.4 / 470.6 | 0.256 / 0.418 | plateaued / headroom / change-representation-or-learning-params |
| 64x16 = 1024 | 5.11 (28.53) | 146 | -15.71 [-40.44, 3.46] | no / no | 187,715 | 1551 / 2051 / 1637 | 47.6 / 976.4 | 0.186 / 0.413 | plateaued / headroom / change-representation-or-learning-params |
| 64x32 = 2048 | 2.15 (13.51) | 150 | -18.67 [-33.16, -3.53] | no / no | 270,571 | 2819 / 3087 / 2781 | 48.1 / 1999.9 | 0.117 / 0.422 | plateaued / headroom / change-representation-or-learning-params |
| 128x4 = 512 | 17.68 (18.95) | 154 | -3.14 [-11.91, 5.62] | no / no | 145,449 | 963 / 1128 / 974 | 38.5 / 473.5 | 0.355 / 0.424 | plateaued / headroom / change-representation-or-learning-params |
| 128x8 = 1024 | 17.59 (13.02) | 153 | -3.24 [-16.69, 11.39] | no / no | 187,072 | 1121 / 1360 / 1164 | 43.7 / 980.3 | 0.243 / 0.432 | plateaued / headroom / change-representation-or-learning-params |
| 256x4 = 1024 | -6.83 (51.87) | 152 | -27.65 [-64.52, 8.17] | no / no | 186,755 | 1097 / 1530 / 1153 | 45.1 / 978.9 | 0.380 / 0.435 | plateaued / headroom / change-representation-or-learning-params |
| 256x8 = 2048 | 17.23 (18.27) | 149 | -3.59 [-8.09, 1.06] | no / no | 269,894 | 1390 / 1575 / 1389 | 51.0 / 1997.0 | 0.247 / 0.444 | plateaued / headroom / change-representation-or-learning-params |

Per-seed means (seeds 1-5): 64x4 `[-2.97, 27.98, 23.25, 14.75, 41.10]`;
64x8 `[24.03, 4.40, -24.27, 11.80, 44.40]`; 64x16
`[4.55, 6.55, 28.23, -47.17, 33.38]`; 64x32
`[2.90, 24.45, -11.80, -11.85, 7.05]`; 128x4
`[-18.55, 18.00, 32.53, 23.75, 32.68]`; 128x8
`[17.60, 8.50, 34.53, -1.30, 28.60]`; 256x4
`[-86.27, -48.80, 32.75, 18.85, 49.33]`; 256x8
`[-7.07, 27.88, 18.00, 2.68, 44.65]`.

### defend_the_center (`fnv1a32-42f1f773`)

| Config (cols x cells = total) | Mean reward (sd) | Reached /200 | Paired diff vs 64x4 [95% CI] | NI / SUP | State bytes | Trial ms p50/p99/mean | TM used/unused | Pred acc / burst | Diag progress / capacity / action |
|---|---:|---:|---|---|---:|---|---:|---|---|
| 64x4 = 256 (baseline) | 3.31 (0.83) | 162 | 0 [0,0] | yes / no | 137,836 | 5399 / 5544 / 5218 | 54.6 / 201.4 | 0.911 / 0.029 | peaked-declining / headroom / reduce-or-regularize |
| 64x8 = 512 | 3.07 (0.93) | 161 | -0.24 [-1.47, 0.89] | no / no | 147,187 | 5407 / 5802 / 5289 | 57.0 / 455.0 | 0.843 / 0.029 | plateaued / headroom / change-representation-or-learning-params |
| 64x16 = 1024 | 3.57 (0.50) | 176 | +0.25 [-0.60, 1.26] | no / no | 206,740 | 5616 / 6104 / 5766 | 56.7 / 967.3 | 0.786 / 0.027 | plateaued / headroom / change-representation-or-learning-params |
| 64x32 = 2048 | 2.87 (1.21) | 130 | -0.44 [-2.20, 0.84] | no / no | 277,774 | 6964 / 7449 / 6536 | 60.2 / 1987.8 | 0.579 / 0.050 | plateaued / headroom / change-representation-or-learning-params |
| 128x4 = 512 | 3.32 (0.46) | 153 | 0.00 [-0.80, 0.80] | no / no | 146,395 | 4401 / 4640 / 4411 | 55.3 / 456.8 | 0.844 / 0.054 | plateaued / headroom / change-representation-or-learning-params |
| 128x8 = 1024 | 3.18 (0.51) | 160 | -0.14 [-0.91, 0.81] | no / no | 199,265 | 4882 / 5102 / 4787 | 56.2 / 967.8 | 0.772 / 0.045 | plateaued / headroom / change-representation-or-learning-params |
| 256x4 = 1024 | 2.92 (0.35) | 155 | -0.40 [-1.20, 0.53] | no / no | 197,668 | 4551 / 4836 / 4614 | 71.4 / 952.6 | 0.785 / 0.074 | plateaued / headroom / change-representation-or-learning-params |
| 256x8 = 2048 | 4.17 (0.65) | 182 | +0.85 [0.00, 1.68] | yes / no | 271,521 | 5442 / 5753 / 5486 | 78.5 / 1969.5 | 0.723 / 0.057 | peaked-declining / headroom / reduce-or-regularize |

Per-seed means (seeds 1-5): 64x4 `[3.95, 3.45, 3.33, 1.75, 4.08]`;
64x8 `[1.53, 4.45, 3.00, 3.13, 3.25]`; 64x16
`[3.00, 2.98, 4.20, 3.73, 3.93]`; 64x32
`[4.28, 3.05, 3.00, 3.40, 0.63]`; 128x4
`[3.80, 3.90, 3.10, 3.10, 2.68]`; 128x8
`[2.75, 3.38, 2.45, 3.43, 3.88]`; 256x4
`[3.20, 3.25, 2.60, 3.13, 2.40]`; 256x8
`[4.83, 3.08, 4.83, 4.00, 4.10]`.

### Diagnostics and honest interpretation

- **Does larger TM improve Doom learning?** No reliable sizing signal.
  Basic: no larger config beats the 64x4 baseline; 64x32 is significantly
  worse (CI `[-33.16, -3.53]`), and all other CIs include zero/negative.
  Defend: 256x8 has a higher point mean (`4.17` vs `3.31`, reached `182` vs
  `162`/200) and is non-inferior (`CI [0.00, 1.68]`) but **not significantly
  superior** (CI lower bound touches 0, not > 0), and its own diagnostics
  flag a recent `:peaked-declining` reward trend; 64x16 is also numerically
  higher (`3.57`, 176/200) with CI `[-0.60, 1.26]`. The sweep recommendation
  therefore stays on the smallest tied baseline 64x4 for both scenarios;
  no config is superior, no adoption is proposed.
- **Capacity/headroom:** every config in both scenarios reports capacity
  `:headroom` with pressure-rate 0.0, saturation-rate 0.0, headroom-rate 1.0.
  Unused TM cells are 86% at 64x4 basic and 79% at 64x4 defend, rising to
  96-98% for 1024-2048-cell configs; TM used cells only grow 35->51 (basic)
  and 55->79 (defend) across an 8x cell increase. TM prediction accuracy
  actually falls as the context block grows (basic 0.414 baseline -> 0.117 at
  64x32; defend 0.911 -> 0.579 at 64x32), while burst stays similar. This
  points to representation/learning-parameter/algorithm limits, not TM cell
  capacity pressure.
- **Progress:** basic is `:plateaued` for all configs. Defend is
  `:plateaued` for 64x8, 64x16, 64x32, 128x4, 128x8, 256x4; baseline 64x4 and
  256x8 are `:peaked-declining` on recent pooled blocks (noisy dips rather
  than sustained decline; baseline's pooled block means rise overall from
  ~2.2-2.9 to ~3-4.4 before the last dip). No config reports `:improving`.
  Informational recommendations are `:change-representation-or-learning-params`
  for plateaued/headroom configs and `:reduce-or-regularize` for the two
  peaked-declining flags; neither adjusts defaults.
- **Memory/latency cost:** total state bytes roughly double from 64x4
  (125-138 KB) to 256x8 (270-272 KB); per-40-episode-trial elapsed latency is
  ~0.9-1.4 s basic and ~4.4-7.0 s defend (sidecar included; per-seed trials),
  with larger configs paying more for no reward gain. (Latency is whole-trial
  elapsed, not per-decision; see `telemetry.edn` per-trial values and
  `summary.edn` `:latency-ms` stats.)
- **Comparison to 3x12 size-sweep:** the earlier 3-seed x 12-episode sweep
  had basic baseline `-23.58` vs `-13.19` at 256x8 and defend baseline `3.03`
  vs `2.81` at 256x8; neither was a significant win and all configs were
  plateaued/headroom. The 5x40 sweep reproduces the no-significant-gain
  conclusion with more stable blocks: basic baseline `20.82` vs 256x8
  `17.23`, defend baseline `3.31` vs 256x8 `4.17` (CI touches 0, not
  superior). The horizon shift changes absolute reward scale (more training
  episodes before measurement), so compare within each sweep; the qualitative
  result is consistent.
- **Limits:** default agent only; two scenarios; one TM sizing family
  (columns x cells/column, 256-2048 cells); 5 paired seeds x 40 episodes;
  stochastic Doom spawns; diagnostics are informational; no learning-rate,
  policy/value, feature, reward, attention, ARBITER, or architecture changes.
  This run predates the Wave 1+ agent/HTM fixes. If a sizing question is
  revisited after those fixes, use a fresh pre-registered protocol/results
  dir (for example replicate the borderline defend 256x8 point estimate and
  compare against learning-parameter/representation changes rather than
  adopting size); do not change defaults from this pre-fix baseline.
- **Determinism check:** rerunning basic seed 1 64x4 40 episodes a second
  time reproduced metrics, episode rows and learning diagnostics exactly
  (timing fields excluded). Full artifacts are deterministic aside from
  timing fields; `provenance.edn` records commands/configs/artifacts.
