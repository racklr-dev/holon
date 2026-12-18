# Doom demo results (Phase 6, post-audit rerun)

Adapter and experiment code live in `demos/doom/`; the engine under
`src/holon` stays generic. Generic engine changes behind this demo are the
`holon.agent.loop/step!` `:env-info`/`:probs` pass-through, env `:feedback`
consumption in the same transition, and episode-boundary eligibility-trace
clearing (`holon.agent.policy/clear-traces`), all covered by engine
`loop_test`. Pre-registration and the dated post-hoc bug-fix amendment are in
`demos/doom/PREREGISTRATION.md`. Official logs are under
`demos/doom/results/` with these scenario config hashes:

- `basic`: `fnv1a32-527f6b86` (pre-audit `fnv1a32-5b25066f`, superseded)
- `health_gathering`: `fnv1a32-e3db6126`
- `defend_the_center`: `fnv1a32-42f1f773`
- `basic_pixels` (D4): `fnv1a32-a6d061c0` (pre-audit `fnv1a32-f5a3d495`, superseded)

Setup: ViZDoom 1.3.3 (Python 3.11), 160x120 GRAY8 headless rendering, paired
seeds 1-5, 12 training episodes per seed, frame-skip 4. Reported rewards are
always the raw simulator episode reward, including for the agent.

## Post-audit remediation (2026-12-18)

A Phase 6 audit found seven correctness issues. Each was fixed with
regression tests first; no hyperparameter tuning was done, and seeds,
episodes, thresholds, needs, event-shaping weights and learning rates are
unchanged (amendment in `PREREGISTRATION.md`). All official artifacts below
were regenerated:

1. Eligibility traces are cleared at episode boundaries:
   `holon.agent.policy/clear-traces` is applied on `done?` in
   `holon.agent.loop/step!` and on the adapter's step-cap reset
   (`doom.run/reset-agent-episode`). Tests cover engine traces/weights across
   a terminal episode boundary and the adapter manual reset.
2. Teacher feedback is carried on the env step result as `:feedback` and
   consumed in the same transition's credit composition (summed with any
   pending `loop/reinforce!` valence, then cleared). The adapter returns kill
   feedback from `step-env` when `:teacher?` is set; the old post-step
   `reinforce!` in the runner was removed. `reinforce!` next-step injection
   still works and is tested.
3. Nearest health/ammo is sorted by distance bucket then absolute bearing
   using the shared ordering helper (previously label order; enemy ordering
   also used the wrong sign for bearing tie-breaks).
4. `doom.baselines/linear-q-update` now performs the full Q(lambda) update:
   decay all traces, add current features on the chosen action, then apply
   `eta * delta` to every nonzero trace entry across all actions/features.
   Tests cover delayed features, multi-action traces, terminal no-bootstrap
   and trace reset.
5. `basic` and `basic_pixels` no longer set `:reward-mode :shaped-only`; the
   agent's internal env reward is raw simulator reward + event shaping (same
   channel as health/defend). `doom.env/reward-for` is tested on wandering
   and kill steps.
6. `doom.attention-eval` reports selection-diff coverage over **all** trace
   rows separately from positive-drive applicable rows. A synthetic
   7-item zero-drive row test verifies it appears in selection-diff stats and
   not only in applicable stats.
7. TM context SDR now includes quantized target bearing buckets for enemy,
   health and ammo targets: legacy bits fold to columns 0-44; enemy bearing
   uses 45-49, health 50-54, ammo 55-59 (bucket 0 = missing/nil, 1..4 = equal
   bins over [-1,1]); constants are 60-63. Feature width remains 627 and TM
   cells 256. Tests verify each bearing changes context SDR and TM context
   features, and the per-tic TM cache still passes.

### Before vs after audit fixes (sample SD, n=60 episodes/policy)

| Scenario | Policy | Pre-fix mean | Pre-fix reached | Post-fix mean | Post-fix reached |
|---|---|---:|---:|---:|---:|
| basic | random | -143.80 | 17/60 | -143.80 | 17/60 |
| basic | scripted | 57.95 | 59/60 | 57.95 | 59/60 |
| basic | linear-Q | -201.60 | 13/60 | -108.57 | 27/60 |
| basic | agent | -58.75 | 33/60 | -234.38 | 13/60 |
| health_gathering | random | 370.67 | 7/60 | 370.67 | 7/60 |
| health_gathering | scripted | 453.20 | 19/60 | 453.20 | 19/60 |
| health_gathering | linear-Q | 551.87 | 44/60 | 523.80 | 39/60 |
| health_gathering | agent | 451.80 | 26/60 | 484.73 | 32/60 |
| defend_the_center | random | 0.78 | 13/60 | 0.78 | 13/60 |
| defend_the_center | scripted | 1.00 | 19/60 | 1.03 | 19/60 |
| defend_the_center | linear-Q | 3.50 | 46/60 | 3.00 | 40/60 |
| defend_the_center | agent | 2.33 | 43/60 | 2.22 | 40/60 |
| basic_pixels | random | -143.80 | 17/60 | -143.80 | 17/60 |
| basic_pixels | linear-Q | -206.33 | 16/60 | -163.95 | 19/60 |
| basic_pixels | agent | -203.08 | 19/60 | -226.77 | 14/60 |

The pre-fix numbers are from commit `24d7988` (accepted before the audit) and
are **superseded** by the post-fix rerun. Main changes: basic agent becomes
worse once raw living cost is part of its reward and trace/teacher/TM fixes
are in (`-58.75 -> -234.38`; reached `33 -> 13`), while linear-Q improves
from the full-trace fix (`-201.60 -> -108.57`; reached `13 -> 27`); health
agent improves (`451.80 -> 484.73`; reached `26 -> 32`) with the TM bearing
context fix, linear-Q shifts slightly down (`551.87 -> 523.80`); defend is
nearly unchanged (`2.33 -> 2.22`; linear-Q `3.50 -> 3.00`); D4 agent drops
(`-203.08 -> -226.77`) and D4 linear-Q improves (`-206.33 -> -163.95`).

## Stages and harness

- **D0 harness**: `demos/doom/sidecar/doom_env.py` line-delimited JSON
  sidecar; sync PLAYER training, ASYNC_PLAYER realtime smoke; seeded episode
  starts use `seed + 1000003 * episode_index` so spawns vary within a run and
  are paired across policies. Observation protocol: labels/objects/game
  variables/optional 8x6 tile grid. Action groups: turn, move, fire, strafe,
  use mapped to ViZDoom buttons. Terminal steps carry the last seen
  labels/objects/tiles so termination is not misread as an empty room.
  Sidecar shutdown sends `close` and handles SIGTERM/SIGINT so no orphan
  `vizdoom` child remains.
- **D1 in-Jolt toys**: engine agent toy suite T1-T8 green (`docs/AGENT-RESULTS.md`;
  T8 TM context cue separation accuracy 1.0). Doom adapter tests add a
  mid-episode checkpoint round-trip on the toy env, reward sign checks on
  recorded states, and the full-width decision latency budget.
- **D2 basic** structured observations: items from labels/objects, scalar
  channels, events, needs (threat + aim) and event shaping; agent turn-and-shoot
  result after the audit remediation is unstable and below baseline (see
  below).
- **D3 health_gathering / defend_the_center**: survival/pickup and
  survival/ammo/aim goals over longer horizons.
- **D4 basic_pixels**: labels and objects off; 160x120 GRAY8 frame
  downsampled to 8x6 tiles, center-surround/motion/edge saliency with
  goal-weighted top-6 attended tiles encoded as item SDRs.

## Features and classification

Feature space width is 627 bits: item SDR block 256 (class x sector x
distance, 12-bit overlapping codes; pixel mode uses 8-bit tile-class x
position codes), scalar blocks (health 12, ammo 10, threat 8, enemy
proximity 7, enemy bearing 22, health bearing 12, ammo bearing 12), event
and phase bits 32, temporal-memory context 256. The context SDR column map is
documented in fix 7 above. The Doom entity table is data-driven (demon/enemy
types with danger weights, medikits/health bonuses, armor, ammo, weapons,
projectiles, effects, self) with pattern fallbacks.

Classification is checked offline on recorded sidecar states in
`demos/doom/fixtures/` (basic 6, defend 8, health 5, pixel 4):

- entity categories, sector from relative bearing (threshold 0.15), distance
  buckets (15/8 at 160x120), overlap of item SDR codes;
- scalar channels (health, ammo fraction, threat count, enemy proximity,
  aim error) and needs;
- events from deltas: hit/kill/damage dealt, damage taken, health/ammo
  pickup, shot, enemy sighted/lost, episode start, death;
- recorded basic reset -> kill sequence (kill event, threat 1 -> 0, no false
  sighting on the carried terminal frame); recorded defend kill with both
  kill delta and label disappearance (no double subtraction); pixel tiles on
  recorded frames;
- nearest health/ammo and enemy ordering by distance bucket then absolute
  bearing (regression tests for far/near health and ammo candidates and
  bearing tie-breaks).

All 23 recorded-state expectations pass with 0 mismatches; earlier
classification bugs (sidecar seed consumed by `init`, terminal carried-state
false enemy-lost, label-order nearest-health, absolute-bearing sign) have
regression assertions.

Limitations: multiple entities of the same class/sector/distance collapse to
one item id (multiplicity lost); labels are screen-space bboxes, not 3D
positions; occlusion/depth are not modelled; aim/supply drives are adapter
heuristics over classified geometry.

## Official results after audit fixes (raw episode reward, 5 paired seeds x 12 episodes)

Pre-registered per-episode thresholds: basic >= 0.0, health_gathering >=
450.0, defend_the_center >= 2.0. `reached` counts episodes meeting the
threshold. `mean` is pooled over 60 episodes; `sd` is per-episode sample SD
(n-1). `doom.run/summarize-episodes` emits population SD (n), slightly
smaller (e.g. basic agent 170.84 vs 172.28 here; D4 agent 179.59 vs 181.11).

| Scenario | Policy | Mean reward | SD | Mean steps | Reached |
|---|---|---:|---:|---:|---:|
| basic | random | -143.80 | 182.75 | 42.5 | 17/60 |
| basic | scripted | 57.95 | 44.17 | 8.6 | 59/60 |
| basic | linear-Q | -108.57 | 186.35 | 38.1 | 27/60 |
| basic | agent | -234.38 | 172.28 | 59.1 | 13/60 |
| health_gathering | random | 370.67 | 95.82 | 116.0 | 7/60 |
| health_gathering | scripted | 453.20 | 95.56 | 134.1 | 19/60 |
| health_gathering | linear-Q | 523.80 | 154.08 | 140.5 | 39/60 |
| health_gathering | agent | 484.73 | 153.90 | 134.9 | 32/60 |
| defend_the_center | random | 0.78 | 1.06 | 90.7 | 13/60 |
| defend_the_center | scripted | 1.03 | 1.31 | 80.5 | 19/60 |
| defend_the_center | linear-Q | 3.00 | 2.37 | 110.8 | 40/60 |
| defend_the_center | agent | 2.22 | 1.51 | 108.1 | 40/60 |

Per-seed means (seeds 1-5):

| Scenario | Policy | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 |
|---|---|---:|---:|---:|---:|---:|
| basic | random | -123.7 | -88.8 | -71.5 | -224.4 | -210.7 |
| basic | scripted | 60.2 | 61.8 | 47.5 | 57.0 | 63.3 |
| basic | linear-Q | -22.8 | -110.8 | -152.8 | -159.7 | -96.9 |
| basic | agent | -307.5 | -305.8 | -65.3 | -190.9 | -302.3 |
| health_gathering | random | 353.3 | 380.3 | 364.0 | 361.7 | 394.0 |
| health_gathering | scripted | 425.7 | 463.7 | 474.3 | 479.7 | 422.7 |
| health_gathering | linear-Q | 580.7 | 591.3 | 523.7 | 504.7 | 418.7 |
| health_gathering | agent | 318.7 | 480.3 | 501.7 | 602.0 | 521.0 |
| defend_the_center | random | 0.7 | 1.2 | 0.5 | 0.6 | 0.9 |
| defend_the_center | scripted | 1.8 | 0.9 | 0.4 | 1.0 | 1.0 |
| defend_the_center | linear-Q | 3.9 | 2.3 | 4.5 | 3.2 | 1.1 |
| defend_the_center | agent | 3.0 | 1.6 | 1.0 | 3.0 | 2.5 |

Episode learning curves (mean raw reward across 5 seeds, episodes 0-11):

- basic agent: `[-262, -200, -257, -165, -164, -187, -153, -344, -247, -343, -244, -247]`
  (unstable/worse after raw cost entered the learning reward); scripted
  `[65, 57, 61, 65, 57, 11, 65, 68, 57, 61, 72, 57]`; linear-Q
  `[-212, -152, -111, -202, -67, -147, 51, -106, -193, -111, -90, 37]`.
- health_gathering agent: `[433, 536, 400, 426, 446, 503, 523, 562, 522, 490, 458, 517]`
  (mostly 430-560; linear-Q `[523, 426, 536, 536, 517, 465, 569, 588, 588, 569, 498, 471]`).
- defend_the_center agent: `[1, 2, 3, 2, 2, 2, 2, 3, 2, 2, 3, 2]`
  (steady ~2 kills/episode; linear-Q `[4, 2, 2, 3, 4, 2, 1, 4, 2, 5, 2, 4]`).

Frames-to-threshold per seed (cumulative frames `steps * 4` through the end
of the first episode meeting the threshold; `never` if none):

| Scenario | Policy | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 |
|---|---|---:|---:|---:|---:|---:|
| basic | random | 328 | 12 | 492 | 2092 | 1276 |
| basic | scripted | 20 | 48 | 20 | 36 | 20 |
| basic | linear-Q | 332 | 12 | 1564 | 520 | 900 |
| basic | agent | never | never | 72 | 336 | never |
| health_gathering | random | 3456 | 3232 | 4160 | 1024 | 1024 |
| health_gathering | scripted | 1056 | 2112 | 1600 | 1088 | 1600 |
| health_gathering | linear-Q | 1408 | 1536 | 640 | 640 | 640 |
| health_gathering | agent | never | 2304 | 640 | 640 | 1024 |
| defend_the_center | random | 896 | 1568 | 1468 | 724 | 712 |
| defend_the_center | scripted | 480 | 408 | 672 | 608 | 332 |
| defend_the_center | linear-Q | 640 | 488 | 488 | 428 | 440 |
| defend_the_center | agent | 456 | 1112 | 768 | 888 | 292 |

Action distributions (fraction per group action; basic/defend group 0 =
turn {left,still,right}, group 1 = fire {off,on}; health group 1 = move
{still,forward}):

| Scenario | Policy | turn L/S/R | fire off/on or move still/fwd |
|---|---|---|---|
| basic | random | 34.4 / 32.8 / 32.8% | 48.4 / 51.6% |
| basic | scripted | 25.8 / 58.3 / 15.9% | 0.0 / 100.0% |
| basic | linear-Q | 36.4 / 37.3 / 26.3% | 64.9 / 35.1% |
| basic | agent | 37.5 / 32.7 / 29.8% | 79.6 / 20.4% |
| health_gathering | random | 33.3 / 33.5 / 33.1% | 48.8 / 51.2% |
| health_gathering | scripted | 8.4 / 85.8 / 5.8% | 73.6 / 26.4% |
| health_gathering | linear-Q | 35.1 / 29.0 / 35.8% | 42.9 / 57.1% |
| health_gathering | agent | 50.6 / 27.1 / 22.3% | 18.9 / 81.1% |
| defend_the_center | random | 34.0 / 33.9 / 32.1% | 48.5 / 51.5% |
| defend_the_center | scripted | 2.8 / 95.7 / 1.5% | 84.4 / 15.6% |
| defend_the_center | linear-Q | 39.1 / 39.1 / 21.8% | 46.0 / 54.0% |
| defend_the_center | agent | 56.4 / 16.4 / 27.2% | 19.7 / 80.3% |

### Reading the results after the audit fixes

- **basic**: the agent is now clearly negative and unstable: mean -234.38,
  reached 13/60 vs random 17/60, linear-Q 27/60, scripted 59/60; only seeds
  3 and 4 reach the threshold (72/336 frames), seeds 1,2,5 never do, and the
  curve is negative throughout. This is the honest effect of fixing the
  reward channel (raw living cost + shaping) plus trace/teacher/TM fixes
  without retuning; the agent is below random on this run. The full-trace
  linear-Q fix moves linear-Q from -201.60/13 to -108.57/27 (best learner
  mean, still far below scripted).
- **health_gathering**: the agent (484.73, 32/60 reached) now beats scripted
  (453.20, 19/60) and random (370.67, 7/60), while linear-Q remains higher
  (523.80, 39/60). The TM bearing-context fix corresponds to a substantial
  TM ablation drop (tm-off -47.53 mean; default better on seeds 1,2,5 and
  worse on 3,4), and health seeds are mostly 480-602 except seed 1 (318.7).
- **defend_the_center**: the agent (2.22, 40/60) beats random (0.78, 13/60)
  and scripted (1.03, 19/60); linear-Q (3.00, 40/60) is higher on mean. The
  curve stays around 2 kills/episode. Default vs env-only (2.55, 41/60) is
  close; needs-only (0.67) and teacher-only (1.07) are much weaker.
- The generic needs/event-shaping/credit pipeline works in health and
  defend; basic remains sensitive to delayed kill credit and the corrected
  reward channel, and the sparse online learner does not solve it reliably.

### Reward decomposition and traces

`demos/doom/results/traces.jsonl` contains 1,744 agent trace rows (every 10
decisions, all scenarios/seeds, with config hash, action probabilities,
drives, phase, present items, item saliences, engine focus, adapter selected
items and raw/env/shaped/composed rewards). After fix 5 the internal env
reward for basic/basic_pixels is raw + event shaping (e.g. recorded kill:
raw 97 + shaping hit1+kill5 = 103; wandering raw -4 + 0 = -4), plus drive
reduction in the composed reward; trace `:reward` remains raw simulator
reward and `:shaped-reward` is the internal env channel. Recorded basic
kill-step decomposition: threat drive drop +4.0, event shaping +6.0; turning
away raises aim drive (negative goal-reward); killing drops threat to 0.
Sample trace rows:

- basic seed 1 episode 0 decision 10: drives `{:threat 4.0, :aim 18.25}`,
  item/selected `enemy-right-near`, actions `[right, fire-off]`, raw reward
  -4.0, shaped/env reward -4.0, composed -1.632, probs `[0.402,0.157,0.442]`
  / `[0.919,0.081]`.
- health_gathering seed 1 episode 4 decision 30: `{:health 0.512}`, items
  `[health-left-far, health-right-far]` selected both, actions
  `[still, forward]`, raw/shaped/env reward +4.0, composed 0.805.
- defend_the_center seed 1 episode 0 decision 20: `{:health 0.0, :ammo 0.0,
  :aim 3.5}`, item/selected `enemy-right-mid`, actions `[right, fire-on]`,
  raw/shaped 0.0, composed 1.25.

Attention relevance evaluated from the new traces
(`demos/doom/results/attention.txt`, budget 6):
basic/defend/health applicable positive-drive rows are 324/322/367, with
focus-hit 1.000 equal to top-K saliency-only and exact random-subset chance
on those rows. Selection-diff over **all** trace rows (fix 6) is the
important coverage check: basic has 324 rows with 0 diffs (max present 1),
defend 622 rows with 0 diffs (max present 3), health has 798 rows with 7
diffs (0.9%; all 7 have 7 present items and select 6; max present 7,
max missing 1; 5 are positive-drive applicable rows, including 5 selective
`n > budget` rows with focus-hit 1.000, and 2 have zero health drive and are
visible only in selection-diff). The health 7-item rows mean attention focus
can drop one present item; the ablation (below) shows this changes health
results on seeds 4 and 5 only (default - off seed-mean differences +68.33
and -8.00; pooled default - off +12.07, or attention-off - default -12.07)
and is identical to attention-off on basic and defend.

## Ablations after audit fixes (same 5 seeds x 12 episodes)

`default` = all channels/layers; `attention-off` disables adapter focus
(all present items encoded); `tm-off` disables the TM context block;
`needs-only` keeps only drive reduction; `env-only` keeps only env/shaping;
`teacher-only` keeps only kill feedback (env `:feedback` on the terminal
transition after fix 2, no drive/env reward).

| Scenario | Arm | Mean reward | SD | Mean steps | Reached | Delta vs default | Pre-fix mean (superseded) |
|---|---|---:|---:|---:|---:|---:|---:|
| basic | default | -234.38 | 172.28 | 59.1 | 13/60 | 0.00 | -58.75 |
| basic | attention-off | -234.38 | 172.28 | 59.1 | 13/60 | 0.00 | -58.75 |
| basic | tm-off | -246.72 | 177.52 | 59.0 | 13/60 | -12.33 | -48.43 |
| basic | needs-only | -36.12 | 165.62 | 24.6 | 40/60 | +198.27 | -58.52 |
| basic | env-only | -196.90 | 180.16 | 53.7 | 18/60 | +37.48 | -145.88 |
| basic | teacher-only | -159.10 | 201.37 | 43.2 | 20/60 | +75.28 | -130.12 |
| health_gathering | default | 484.73 | 153.90 | 134.9 | 32/60 | 0.00 | 451.80 |
| health_gathering | attention-off | 472.67 | 146.95 | 134.0 | 31/60 | -12.07 | 447.60 |
| health_gathering | tm-off | 437.20 | 148.09 | 126.8 | 24/60 | -47.53 | 447.53 |
| health_gathering | needs-only | 389.00 | 113.89 | 119.3 | 14/60 | -95.73 | 426.87 |
| health_gathering | env-only | 392.00 | 134.79 | 118.0 | 14/60 | -92.73 | 441.53 |
| health_gathering | teacher-only | 375.33 | 77.02 | 118.0 | 8/60 | -109.40 | 375.33 |
| defend_the_center | default | 2.22 | 1.51 | 108.1 | 40/60 | 0.00 | 2.33 |
| defend_the_center | attention-off | 2.22 | 1.51 | 108.1 | 40/60 | 0.00 | 2.33 |
| defend_the_center | tm-off | 2.48 | 1.56 | 110.3 | 49/60 | +0.27 | 2.23 |
| defend_the_center | needs-only | 0.67 | 1.73 | 87.1 | 16/60 | -1.55 | 1.22 |
| defend_the_center | env-only | 2.55 | 1.78 | 108.2 | 41/60 | +0.33 | 1.75 |
| defend_the_center | teacher-only | 1.07 | 1.61 | 93.5 | 20/60 | -1.15 | 0.70 |

Reading the ablations:

- **Attention**: attention-off is identical to default on basic and defend;
  on health_gathering it differs only on seeds 4 (default - off +68.33) and
  5 (default - off -8.00); pooled default - off is +12.07 (attention-off -
  default -12.07; reached 31/60 vs 32/60). With the 7-item selection rows
  visible in selection-diff, attention-on/off changes health outcomes but
  gives no consistent benefit, so attention stays opt-in and is **not
  adopted** on Doom evidence. The earlier pre-audit claim of a uniform
  no-effect was wrong for health and is corrected here.
- **TM context**: tm-off lowers basic (-12.33) and health (-47.53) mean
  reward, with mixed per-seed health effects (default - off: seeds
  1 -10.7, 2 -21.7, 3 +67.3, 4 +213.3, 5 -10.7), and slightly helps defend
  mean/ reached (default - off: 1 +0.6, 2 -1.3, 3 -1.3, 4 +0.3, 5 +0.4;
  tm-off 2.48/49 vs default 2.22/40). The bearing-context fix makes TM
  context informative for target bearings and the engine toy T8 remains
  1.0; TM stays optional in the adapter.
- **Reward channels**: on basic, needs-only (drive reduction only) is much
  better than the default combined channel (-36.12/40 vs -234.38/13), while
  env-only (-196.90) and teacher-only (-159.10) are worse; on health,
  default (484.73) beats needs-only (389.00), env-only (392.00) and
  teacher-only (375.33; no kills so feedback is absent); on defend, env-only
  (2.55, 41/60) and default (2.22, 40/60) are close, tm-off slightly higher
  mean, while needs-only (0.67) and teacher-only (1.07) are weak. The
  combined channel is not uniformly best, and the pre-fix numbers are shown
  alongside to make the changes visible.

## Realtime latency and async smoke

Measured on `defend_the_center` from `demos/doom` with 1200 requested
decisions per frame-skip (`demos/doom/results/latency.txt`; episode resets
reported separately and excluded from decision percentiles):

| Frame-skip | End-to-end median | p95 | p99 | Mean | Decisions/s | Budget (median<=2, p99<=5) |
|---:|---:|---:|---:|---:|---:|---|
| 2 | 0.889 ms | 1.187 ms | 1.378 ms | 0.920 ms | 1087.1 | PASS |
| 4 | 0.900 ms | 1.182 ms | 1.386 ms | 0.921 ms | 1086.1 | PASS |
| 8 | 1.088 ms | 1.505 ms | 1.741 ms | 1.126 ms | 888.3 | PASS |

Breakdown at frame-skip 4 (median / p99): sidecar round-trip + JSON decode
0.191 / 0.354 ms; classify + events 0.026 / 0.077 ms; action encode 0.003 /
0.007 ms; env-side total 0.288 / 0.477 ms; agent compute (features + TM +
attention + act + credit + critic + update) 0.605 / 0.972 ms; episode reset
(`new_episode`, excluded) 1.967 / 2.107 ms. Feature width 627; 1190
steady-state decisions after 10 resets. Full per-k breakdown is in
`demos/doom/results/latency.txt`. These were measured with no leftover
vizdoom children after fixes 1-7. Latency runs/tests need a quiet host for
the p99 budget; under heavy external load the median still passes but p99
can exceed 5 ms.

Async realtime smoke (`demos/doom/results/async-smoke.txt`, basic, 40
decisions in ASYNC_PLAYER): 160 tics requested, 40 play-log decisions, 0
skipped tics (one scheduler overrun tic on the first measured decision:
delta 5 then 4), achieved 35.11 tics/s against the 35 tics/s engine rate,
elapsed 4.56 s, state live at end; play log included in the JSON file.
Zero orphan vizdoom processes remained after the batch.

## D4: pixel-only basic (post-audit)

`basic_pixels` uses labels/objects off and only 8x6 gray tile items (top-6
goal-weighted saliency tiles, class bright/dark/motion/edge), with
raw+shaping internal reward and corrected linear-Q/trace/TM behavior.

| Policy | Mean reward | SD | Mean steps | Reached |
|---|---:|---:|---:|---:|
| random | -143.80 | 182.75 | 42.5 | 17/60 |
| linear-Q | -163.95 | 196.52 | 45.6 | 19/60 |
| agent | -226.77 | 181.11 | 56.8 | 14/60 |

Per-seed agent means (seeds 1-5): `[-307.9, -163.4, -238.8, -162.5, -261.2]`;
frames-to-threshold per seed: `[never, 636, 876, 448, 516]`. Linear-Q per-seed:
`[-90.3, -120.8, -198.8, -234.7, -175.1]`.
The agent remains worse than random and slightly below linear-Q; D4 is a
negative result relative to D2 (post-audit agent -234.38 / 13 reached on
basic vs -226.77 / 14 reached on pixels; linear-Q -108.57 / 27 basic vs
-163.95 / 19 pixels). Tile items lack persistent entity identity and
aim-bearing geometry.

## Memory

A Doom agent state after 20 toy steps (627-bit space, both action groups,
attention items, sparse traces 174 entries/group) serializes to 73,346 bytes
of EDN via `holon.agent.state/agent-state`; policy weights are 3,135 doubles
(~25 KB), critic 627 doubles (~5 KB), attention and sparse traces add the
rest. Attention items grow to at most the item-id vocabulary; the sidecar is
a separate Python process with ViZDoom's own footprint (not included).

## Verification

- Engine suite: 278 tests / 19,130 assertions green (includes new
  trace-clear, env-feedback, reinforce! and pass-through loop assertions;
  layout test keeps engine sources free of Doom/domain literals).
- Demo unit tests (no ViZDoom needed): 33 tests / 241 assertions green
  (`cd demos/doom && jolt -M:test`), including new tests for fixes 1-7 and
  the attention selection-diff synthetic row.
- Demo unit + sidecar integration tests with `DOOM_PYTHON` set: 39 tests / 264 assertions green
  (seeded pairing, wandering raw reward, teacher kill feedback, scripted
  basic, async realtime smoke, 1000-step latency budget).
- Bench suite 2 tests / 11 assertions; bnm-compat 11 tests / 175 assertions
  green. Engine diff remains generic.
- Artifacts: `demos/doom/results/{trials.jsonl,summary.edn,d4.jsonl,
  d4_summary.edn,ablations.jsonl,ablations_summary.edn,traces.jsonl,
  attention.txt,latency.txt,async-smoke.txt}`.
