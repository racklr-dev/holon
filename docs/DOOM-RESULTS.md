# Doom demo results (Phase 6, post-audit rerun + shaped-only amendment #2)

Adapter and experiment code live in `demos/doom/`; the engine under
`src/holon` stays generic. Generic engine changes behind this demo are the
`holon.agent.loop/step!` `:env-info`/`:probs` pass-through, env `:feedback`
consumption in the same transition, and episode-boundary eligibility-trace
clearing (`holon.agent.policy/clear-traces`), all covered by engine
`loop_test`. Pre-registration, the post-hoc audit fixes (amendment #1) and
amendment #2 restoring the original shaped-only learning reward on
`basic`/`basic_pixels` are in `demos/doom/PREREGISTRATION.md`. Official logs
are under `demos/doom/results/` with these scenario config hashes (byte-
identical to the original pre-registration after amendment #2):

- `basic`: `fnv1a32-5b25066f` (amendment #1 raw+shaping diagnostic
  `fnv1a32-527f6b86`, superseded)
- `health_gathering`: `fnv1a32-e3db6126`
- `defend_the_center`: `fnv1a32-42f1f773`
- `basic_pixels` (D4): `fnv1a32-f5a3d495` (amendment #1 raw+shaping
  diagnostic `fnv1a32-a6d061c0`, superseded)

Setup: ViZDoom 1.3.3 (Python 3.11), 160x120 GRAY8 headless rendering, paired
seeds 1-5, 12 training episodes per seed, frame-skip 4. Reported rewards are
always the raw simulator episode reward, including for the agent. On `basic`
and `basic_pixels` the internal learning reward is `:reward-mode :shaped-only`
(needs + event shaping); raw reward remains the reported metric and episode
threshold. The raw+shaping artifacts from between amendments #1 and #2 are
retained under `demos/doom/results/diagnostic-raw-shaping/` and summarized in
the diagnostic subsection below.

## Post-audit remediation (2026-12-18)

A Phase 6 audit found seven correctness issues. Each was fixed with
regression tests first; no hyperparameter tuning was done, and seeds,
episodes, thresholds, needs, event-shaping weights and learning rates are
unchanged (amendments #1 and #2 in `PREREGISTRATION.md`). Official
basic/basic_pixels artifacts below were regenerated after amendment #2
(shaped-only); health/defend artifacts are unchanged from the amendment #1
rerun:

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
5. `basic` and `basic_pixels` were briefly switched to raw simulator reward
   + event shaping in amendment #1. That experimental configuration is
   **superseded by amendment #2**: both scenarios are restored byte-for-byte
   to `:reward-mode :shaped-only`, with raw reward preserved in
   `:env-info/:raw-reward` and used for episode reward/threshold
   (`doom.scenarios-test` covers scenario flags, hashes, zero wandering env
   reward, event-shaping kill reward, raw info pass-through and threshold;
   sidecar tests cover wandering and kill steps). The raw+shaping diagnostic
   is retained below and under `results/diagnostic-raw-shaping/`.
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

Post-fix official numbers are from amendment #2 (shaped-only learning reward
on `basic`/D4); raw+shaping diagnostic numbers are in the next subsection.

| Scenario | Policy | Pre-fix mean | Pre-fix reached | Post-fix mean | Post-fix reached |
|---|---|---:|---:|---:|---:|
| basic | random | -143.80 | 17/60 | -143.80 | 17/60 |
| basic | scripted | 57.95 | 59/60 | 57.95 | 59/60 |
| basic | linear-Q | -201.60 | 13/60 | -181.97 | 15/60 |
| basic | agent | -58.75 | 33/60 | -62.63 | 30/60 |
| health_gathering | random | 370.67 | 7/60 | 370.67 | 7/60 |
| health_gathering | scripted | 453.20 | 19/60 | 453.20 | 19/60 |
| health_gathering | linear-Q | 551.87 | 44/60 | 523.80 | 39/60 |
| health_gathering | agent | 451.80 | 26/60 | 484.73 | 32/60 |
| defend_the_center | random | 0.78 | 13/60 | 0.78 | 13/60 |
| defend_the_center | scripted | 1.00 | 19/60 | 1.03 | 19/60 |
| defend_the_center | linear-Q | 3.50 | 46/60 | 3.00 | 40/60 |
| defend_the_center | agent | 2.33 | 43/60 | 2.22 | 40/60 |
| basic_pixels | random | -143.80 | 17/60 | -143.80 | 17/60 |
| basic_pixels | linear-Q | -206.33 | 16/60 | -173.73 | 18/60 |
| basic_pixels | agent | -203.08 | 19/60 | -127.55 | 28/60 |

The pre-fix numbers are from commit `24d7988` (accepted before the audit) and
are **superseded** by the post-amendment #2 rerun. Main changes from the
audit fixes (traces, teacher feedback, nearest ordering, full-trace Q,
bearing context) plus restored shaped-only reward: basic agent stays close to
pre-fix (`-58.75 -> -62.63`; reached `33 -> 30`) instead of collapsing under
raw living cost, while linear-Q improves from the full-trace fix
(`-201.60 -> -181.97`; reached `13 -> 15`); health agent improves
(`451.80 -> 484.73`; reached `26 -> 32`) with the TM bearing context fix,
linear-Q shifts slightly down (`551.87 -> 523.80`); defend is nearly
unchanged (`2.33 -> 2.22`; linear-Q `3.50 -> 3.00`); D4 agent improves
(`-203.08 -> -127.55`; reached `19 -> 28`) and D4 linear-Q improves
(`-206.33 -> -173.73`; reached `16 -> 18`).

### Diagnostic: raw living cost in the learning reward (superseded)

Amendment #1 temporarily put raw living cost into the learning reward on
`basic`/`basic_pixels`. A reviewer diagnostic on the `aabffbf` code (fixes
retained; 5 seeds x 12 episodes, same seeds) isolated a critic/reward
collapse on `basic`:

| basic arm (fixes retained) | mean | reached | mean steps | fire-on |
|---|---:|---:|---:|---:|
| default raw+shaping | -234.38 | 13/60 | 59.1 | 20.4% |
| shaped-only (needs+shaping, no raw) | -62.63 | 30/60 | 30.0 | 66.0% |
| no-adapt (raw+shaping, scale-rate 0) | -251.92 | 9/60 | 62.1 | 25.6% |
| cold-start EMA centering (in-process) | -218.50 | 13/60 | 59.4 | 5.7% |
| warm-start EMA centering (in-process) | -221.78 | 15/60 | 56.3 | 28.5% |
| needs-only (committed ablation) | -36.12 | 40/60 | 24.6 | 58.2% |

Mechanism: the constant negative living cost with a zero-initialized critic
makes early TD deltas negative for every sampled action (939/954 composed
rewards negative in default episode-0 logs), i.e. uniform anti-reinforcement:
fire-on probability starts at 0.5 and collapses to ~0.0-0.12 within 3-20 steps
on seeds 1/2/4 before any kill; shaped-only keeps fire-on ~0.5-0.9 and kills
in 5-16 steps on all seeds. The shared-normalizer dilution hypothesis is
refuted (no-adapt is slightly worse than default), and simple centering does
not rescue it (mean lags early; the +100 kill spike poisons the mean
afterwards). Longer episodes are a consequence, not a cause. Raw+shaping
official artifacts and the accompanying D4 (`-226.77`, 14/60; linear-Q
`-163.95`, 19/60) and ablation/attention rows are retained in
`demos/doom/results/diagnostic-raw-shaping/`; needs-only is an ablation only,
not an adopted mode. The generic actor-critic limitation is noted in
`docs/AGENT-RESULTS.md`; no engine code was changed for it.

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
  channels, events, needs (threat + aim) and event shaping; internal learning
  reward is shaped-only per amendment #2 (raw reward reported/thresholded).
  Agent reaches 30/60 vs random 17/60, but linear-Q is 15/60 and scripted
  59/60 (see below).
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

## Official results after audit fixes and amendment #2 (raw episode reward, 5 paired seeds x 12 episodes)

Pre-registered per-episode thresholds: basic >= 0.0, health_gathering >=
450.0, defend_the_center >= 2.0. `reached` counts episodes meeting the
threshold. `mean` is pooled over 60 episodes; `sd` is per-episode sample SD
(n-1). `doom.run/summarize-episodes` emits population SD (n), slightly
smaller (e.g. basic agent 160.23 vs 161.58 here; D4 agent 211.91 vs 213.70).

| Scenario | Policy | Mean reward | SD | Mean steps | Reached |
|---|---|---:|---:|---:|---:|
| basic | random | -143.80 | 182.75 | 42.5 | 17/60 |
| basic | scripted | 57.95 | 44.17 | 8.6 | 59/60 |
| basic | linear-Q | -181.97 | 176.77 | 51.3 | 15/60 |
| basic | agent | -62.63 | 161.58 | 30.0 | 30/60 |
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
| basic | linear-Q | -312.1 | -145.0 | -211.1 | -126.5 | -115.2 |
| basic | agent | -84.7 | -45.2 | 1.2 | -165.3 | -19.1 |
| health_gathering | random | 353.3 | 380.3 | 364.0 | 361.7 | 394.0 |
| health_gathering | scripted | 425.7 | 463.7 | 474.3 | 479.7 | 422.7 |
| health_gathering | linear-Q | 580.7 | 591.3 | 523.7 | 504.7 | 418.7 |
| health_gathering | agent | 318.7 | 480.3 | 501.7 | 602.0 | 521.0 |
| defend_the_center | random | 0.7 | 1.2 | 0.5 | 0.6 | 0.9 |
| defend_the_center | scripted | 1.8 | 0.9 | 0.4 | 1.0 | 1.0 |
| defend_the_center | linear-Q | 3.9 | 2.3 | 4.5 | 3.2 | 1.1 |
| defend_the_center | agent | 3.0 | 1.6 | 1.0 | 3.0 | 2.5 |

Episode learning curves (mean raw reward across 5 seeds, episodes 0-11):

- basic agent: `[46.4, -38.6, -314.0, -65.4, -78.4, -37.0, -54.2, -42.8, -99.8, -38.0, -35.0, 5.2]`
  (shaped-only learning reward; one bad episode-to-episode spike to -314);
  scripted `[65, 57, 61, 65, 57, 11, 65, 68, 57, 61, 72, 57]`; linear-Q
  `[-164.0, -254.4, -251.0, -206.6, -114.0, -291.0, -114.4, -82.4, -361.0, -116.6, -13.0, -215.2]`.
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
| basic | linear-Q | never | 16 | 2728 | 972 | 28 |
| basic | agent | 20 | 20 | 64 | 56 | 64 |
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
| basic | linear-Q | 72.1 / 12.7 / 15.2% | 74.9 / 25.1% |
| basic | agent | 33.6 / 35.7 / 30.7% | 34.0 / 66.0% |
| health_gathering | random | 33.3 / 33.5 / 33.1% | 48.8 / 51.2% |
| health_gathering | scripted | 8.4 / 85.8 / 5.8% | 73.6 / 26.4% |
| health_gathering | linear-Q | 35.1 / 29.0 / 35.8% | 42.9 / 57.1% |
| health_gathering | agent | 50.6 / 27.1 / 22.3% | 18.9 / 81.1% |
| defend_the_center | random | 34.0 / 33.9 / 32.1% | 48.5 / 51.5% |
| defend_the_center | scripted | 2.8 / 95.7 / 1.5% | 84.4 / 15.6% |
| defend_the_center | linear-Q | 39.1 / 39.1 / 21.8% | 46.0 / 54.0% |
| defend_the_center | agent | 56.4 / 16.4 / 27.2% | 19.7 / 80.3% |

### Reading the results after the audit fixes and amendment #2

- **basic**: under the restored shaped-only learning reward (raw simulator
  reward still reported and thresholded), the agent has mean -62.63 and
  reaches 30/60, above random (-143.80, 17/60) and linear-Q (-181.97, 15/60),
  but well below scripted (57.95, 59/60). All five seeds reach the threshold
  (20/20/64/56/64 frames), though the episode curve stays noisy with one
  -314 episode. Linear-Q now learns from the event-shaping env reward and
  keeps the full-trace fix (-201.60/13 -> -181.97/15). The amendment #1
  raw+shaping diagnostic (-234.38/13) is in the diagnostic subsection above.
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
  defend and recovers basic under shaped-only reward; the core limitation
  exposed by raw living cost is tracked in `docs/AGENT-RESULTS.md` and no
  engine change was made for it here.

### Reward decomposition and traces

`demos/doom/results/traces.jsonl` contains 1,572 agent trace rows (every 10
decisions, all scenarios/seeds, with config hash, action probabilities,
drives, phase, present items, item saliences, engine focus, adapter selected
items and raw/env/shaped/composed rewards). Under amendment #2 the internal
env reward for basic/basic_pixels is event shaping only (`:reward-mode
:shaped-only`): wandering carries 0 (148 basic trace rows), a recorded kill
carries hit1+kill5 = +6 (4 trace rows); raw simulator reward remains in
`:reward` and `:env-info/:raw-reward` (e.g. recorded kill raw 99, wandering
raw -4), and drive reduction enters the composed reward. Recorded basic
kill-step decomposition: threat drive drop +4.0, event shaping +6.0; turning
away raises aim drive (negative goal-reward); killing drops threat to 0.
Sample trace rows:

- basic seed 1 episode 2 decision 10: drives `{:threat 4.0, :aim 10.75}`,
  item/selected `enemy-left-near`, actions `[right, fire-on]`, raw reward
  -4.0, shaped/env reward 0.0, composed -0.5, probs `[0.068,0.736,0.195]`
  / `[0.102,0.898]`.
- basic kill step (seed 1 episode 6 decision 30): actions `[still, fire-on]`,
  raw reward 99.0, shaped/env reward 6.0, composed 8.003 (threat drive 4.0
  -> 0), probs `[0.361,0.603,0.036]` / `[0.059,0.941]`.
- health_gathering seed 1 episode 4 decision 30: `{:health 0.512}`, items
  `[health-left-far, health-right-far]` selected both, actions
  `[still, forward]`, raw/shaped/env reward +4.0, composed 0.805.
- defend_the_center seed 1 episode 0 decision 20: `{:health 0.0, :ammo 0.0,
  :aim 3.5}`, item/selected `enemy-right-mid`, actions `[right, fire-on]`,
  raw/shaped 0.0, composed 1.25.

Attention relevance evaluated from the new traces
(`demos/doom/results/attention.txt`, budget 6):
basic/defend/health applicable positive-drive rows are 152/322/367, with
focus-hit 1.000 equal to top-K saliency-only and exact random-subset chance
on those rows. Selection-diff over **all** trace rows (fix 6) is the
important coverage check: basic has 152 rows with 0 diffs (max present 1),
defend 622 rows with 0 diffs (max present 3), health has 798 rows with 7
diffs (0.9%; all 7 have 7 present items and select 6; max present 7,
max missing 1; 5 are positive-drive applicable rows, including 5 selective
`n > budget` rows with focus-hit 1.000, and 2 have zero health drive and are
visible only in selection-diff). The health 7-item rows mean attention focus
can drop one present item; the ablation (below) shows this changes health
results on seeds 4 and 5 only (default - off seed-mean differences +68.33
and -8.00; pooled default - off +12.07, or attention-off - default -12.07)
and is identical to attention-off on basic and defend.

## Ablations after audit fixes and amendment #2 (same 5 seeds x 12 episodes)

`default` = all channels/layers; `attention-off` disables adapter focus
(all present items encoded); `tm-off` disables the TM context block;
`needs-only` keeps only drive reduction; `env-only` keeps only env/shaping;
`teacher-only` keeps only kill feedback (env `:feedback` on the terminal
transition after fix 2, no drive/env reward).

| Scenario | Arm | Mean reward | SD | Mean steps | Reached | Delta vs default | Pre-fix mean (superseded) |
|---|---|---:|---:|---:|---:|---:|---:|
| basic | default | -62.63 | 161.58 | 30.0 | 30/60 | 0.00 | -58.75 |
| basic | attention-off | -62.63 | 161.58 | 30.0 | 30/60 | 0.00 | -58.75 |
| basic | tm-off | -67.73 | 180.55 | 29.8 | 34/60 | -5.10 | -48.43 |
| basic | needs-only | -36.12 | 165.62 | 24.6 | 40/60 | +26.51 | -58.52 |
| basic | env-only | -129.78 | 215.84 | 37.4 | 30/60 | -67.15 | -145.88 |
| basic | teacher-only | -159.10 | 201.37 | 43.2 | 20/60 | -96.47 | -130.12 |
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
- **TM context**: tm-off slightly lowers basic mean (-67.73 vs -62.63,
  delta -5.10; reached 34/60 vs 30/60) and lowers health (-47.53), with
  mixed per-seed health effects (default - off: seeds 1 -10.7, 2 -21.7,
  3 +67.3, 4 +213.3, 5 -10.7), and slightly helps defend mean/reached
  (default - off: 1 +0.6, 2 -1.3, 3 -1.3, 4 +0.3, 5 +0.4; tm-off 2.48/49 vs
  default 2.22/40). The bearing-context fix makes TM context informative for
  target bearings and the engine toy T8 remains 1.0; TM stays optional in
  the adapter.
- **Reward channels**: on basic with shaped-only env reward, needs-only
  (drive reduction only) is better than default (-36.12/40 vs -62.63/30;
  ablation only, not selected), while env-only (-129.78/30) and
  teacher-only (-159.10/20) are worse; on health, default (484.73) beats
  needs-only (389.00), env-only (392.00) and teacher-only (375.33; no kills
  so feedback is absent); on defend, env-only (2.55, 41/60) and default
  (2.22, 40/60) are close, tm-off slightly higher mean, while needs-only
  (0.67) and teacher-only (1.07) are weak. The combined channel is not
  uniformly best, and the pre-fix numbers are shown alongside to make the
  changes visible.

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

## D4: pixel-only basic (amendment #2 shaped-only)

`basic_pixels` uses labels/objects off and only 8x6 gray tile items (top-6
goal-weighted saliency tiles, class bright/dark/motion/edge), with restored
shaped-only learning reward (amendment #2), raw reward reported/thresholded,
and corrected linear-Q/trace/TM behavior.

| Policy | Mean reward | SD | Mean steps | Reached |
|---|---:|---:|---:|---:|
| random | -143.80 | 182.75 | 42.5 | 17/60 |
| linear-Q | -173.73 | 182.28 | 49.8 | 18/60 |
| agent | -127.55 | 213.70 | 37.0 | 28/60 |

Per-seed agent means (seeds 1-5): `[-28.8, -77.9, -107.9, -245.7, -177.5]`;
frames-to-threshold per seed: `[20, 20, 852, 1944, 476]`. Linear-Q per-seed:
`[-312.1, -58.0, -211.1, -186.7, -100.8]`; frames `[never, 16, 2728, 1164, 28]`.
The agent now beats random (28/60 vs 17/60) and linear-Q (18/60), but D4
remains a negative result relative to D2 (agent -127.55 / 28 reached on
pixels vs -62.63 / 30 reached on structured basic; linear-Q -173.73 / 18 vs
-181.97 / 15). Tile items lack persistent entity identity and aim-bearing
geometry.

### Phase 8 pixel encoder A/B (negative; D4 stays on tiles)

Pre-registered in `demos/doom/PREREGISTRATION.md` ("Phase 8 pixel encoder
A/B", 5662115 + reporting amendment 89bdf3b); full results, paired bootstrap,
latency and reporting tables are in `docs/PHASE8-RESULTS.md`. E1 tiles
reproduces D4 exactly (agent -127.55/28, linear-Q -173.73/18, random
-143.80/17). E2 conv front-end (`basic_pixels_conv`, 40x30 grid, fixed 5x5
stride-2 kernels 18x13 maps, max-pooled 3x4 buckets) scored agent -145.00 /
29/60 and linear-Q -229.22 / 12/60; E3 random-projection control scored
agent -234.07 / 15/60 and linear-Q -211.95 / 15/60. E2 failed adoption gate
1 (mean < -100.0; paired E2-E1 -17.45 [-48.33,+17.55] and E2-random -1.20
[-53.85,+51.45] both include 0) and gate 3 latency (median 4.685 ms, p99
10.996 ms vs <=2/<=5 ms; conv classify alone ~2.04 ms median, sidecar
JSON+decode 0.715 ms reported separately). E2 passed gate 2 (beats E3:
+89.07 [+41.93,+132.42]), gate 4 exact rerun, and gate 5 structured
bit-identity. E4 no-pooling was skipped by rule. Two harness/design causes
explain the negative result rather than evidence against conv features per
se: (1) the frozen target rule made pixel-derived scalars degenerate (E2
threat rate 0.000/no bearings because raw DoG-medium never reached 0.30; E3
threat 1.0 with |bearing| ~0.017; E1 threat 1.0/no bearing), so no arm got a
usable aim/threat signal; (2) interpreted conv classify (~2.04 ms) plus
40x30 grid JSON (~0.7 ms) broke the realtime budget. Gate 2 (E2 beats E3 by
+89.07 [+41.93,+132.42]) shows locality/weight sharing gives better features
than width-matched random projections. Decision: **E2 not adopted, D4
remains the validated 8x6 tile encoder**, official D4 artifacts unchanged, no
adoption amendment or D4 rerun; optional Phase 8b is not started/approved.

## Reward-robustness diagnostics (R1/R2, opt-in, not adopted)

Pre-registration and full tables are in `docs/REWARD-ROBUSTNESS.md`
(engine options are opt-in; no defaults changed; official artifacts above
are unchanged). Diagnostics ran seeds 1-5 x 12 episodes on basic with the
raw+shaping learning reward (`:basic` with `:reward-mode` cleared; reproduces
control -234.38/13 exactly), plus official health/defend with the option ON:

| Arm | basic mean / reached / steps / fire-on | health mean / reached | defend mean / reached | Toy gate | Decision |
|---|---|---|---|---|---|
| control raw+shaping | -234.38 / 13 / 59.1 / 20.4% | 484.73 / 32 | 2.22 / 40 | old pass | reference |
| control shaped-only | -62.63 / 30 / 30.0 / 66.0% | - | - | - | gate 1 |
| R1 (current-history median; superseded pre-fix diagnostic) | -170.77 / 26 / 41.97 / 88.16% | 491.13 / 32 | 2.10 / 43 | all pass (corrected T6) | reject (gate 1 fails; gates 2-3 pass) |
| R1 (previous-history median; corrected) | -199.08 / 22 / 48.98 / 54.19% | 398.87 / 19 | 2.48 / 42 | all pass (corrected T6) | reject (gates 1 and 2 fail; gate 3 passes) |
| R2 `:reward-centering {:clip 3.0}` | -127.48 / 27 / 40.60 / 29.29% | 391.27 / 15 | 2.73 / 49 | all pass | reject (gates 1 and 2 fail) |

Both mechanisms stay opt-in and the actor-critic limitation stays open; R3
(optional PopArt-lite) was not run in this bounded round. T6's env was
corrected after a harness bug (reward now uses the acted context; oracle test
>= 23/24); default/R1/R2 all score on 1.0 / off 1.0, so attention benefit on
T6 is NOT established and attention acceptance is open pending T6b
(`docs/AGENT-RESULTS.md`). R2 zeroes constant task reward after warm start and
is diagnostic-only/not a general fix (see `docs/REWARD-ROBUSTNESS.md`).
Diagnostic artifacts (per-arm episodes/summary/report/toys numbers) are under
`demos/doom/results/diagnostic-reward-robustness/`.

### Round 2 diagnostics and evaluation erratum (opt-in, not adopted; track closed)

Round 2 (`docs/REWARD-ROBUSTNESS.md`, commit `eedd236`) tested C1 critic
TD(lambda), C2 visit-scaled critic step, R3 advantage scale/clip, A5
independent channel normalization and D1 no-TM diagnostic; A6 was skipped
because A5 failed the basic/health gates despite meeting the drift criterion.
No mechanism was adopted; all remain opt-in, official artifacts/scenarios are
unchanged, and shaped-only remains the validated official Doom configuration.
Brief arm summary (basic raw+shaping mean/reached; health mean/reached;
outcome-conditioned quick-kill V-G final-third with n):

| Arm | basic mean/reached | health mean/reached | outcome-conditioned quick-kill V-G final-third (n) | Decision |
|---|---:|---:|---:|---|
| A0 control | -234.383 / 13 | 484.733 / 32 | -12.126 (10) | reference |
| shaped-only | -62.633 / 30 | n/a | -1.132 (56) | validated official |
| A1 R3 | -196.917 / 17 | 380.600 / 14 | -13.146 (36) | opt-in only |
| A2 C1 | -220.200 / 13 | 427.000 / 21 | -18.475 (6) | opt-in only |
| A3 C2 | -237.183 / 18 | 461.067 / 29 | -12.000 (21) | opt-in only; toy gate 3 fails T3 |
| A4 C1+R3 | -219.683 / 12 | 401.467 / 17 | -16.142 (31) | opt-in only |
| A5 channel-norm | -110.317 / 27 | 392.400 / 16 | -7.276 (41) | opt-in only; health fails |
| A6 | skipped | skipped | skipped | A5 gates 1-2 failed |
| D1 no-TM | -246.717 / 13 | n/a | -20.589 (7) | diagnostic only |

**Erratum (2026-12-18).** The claim that "critic underestimation is
established" from quick-kill aligned V-G is retracted. The metric conditions
on a future outcome (aligned state AND a quick kill actually happens,
ttk <= 3); for a perfect critic E[V-G | s, quick kill happened] is negative
whenever quick kills are uncertain because V averages over outcomes while G
conditions on success. It is not a critic-accuracy measure. Round 2 gate 4
(quick-kill |V-G bias| <= 3.0 final third) was therefore ill-posed, and its
failures are NOT evidence about C1/C2, propagation or mechanism quality.
The future-outcome filter flips the sign across every mechanism.

Verified reanalysis from committed Round 2 checkpoint traces (episodes
0,1,5,11 pooled seeds 1-5; V-G with n):

| Arm | all aligned | quick-kill aligned | other aligned | all states |
|---|---:|---:|---:|---:|
| A0 control (default raw+shaping) | +3.21 (230) | -14.98 (19) | +4.84 (211) | +4.43 (1164) |
| shaped-only | -0.97 (68) | -3.26 (48) | +4.53 (20) | -3.08 (398) |
| A1 R3 | +4.72 (145) | -15.01 (15) | +7.00 (130) | +4.79 (1229) |
| A2 C1 | +2.97 (150) | -15.16 (18) | +5.44 (132) | +4.71 (1175) |
| A3 C2 | -3.69 (140) | -17.07 (24) | -0.93 (116) | +0.32 (1028) |
| A4 C1+R3 | +2.09 (271) | -18.58 (22) | +3.92 (249) | +4.25 (1192) |
| A5 channel-norm | +0.94 (256) | -7.91 (39) | +2.53 (217) | +2.94 (849) |
| D1 no-TM | +5.12 (102) | -15.44 (24) | +11.45 (78) | +5.32 (1187) |

Mixture plausibility: default all-12 -4.67 = p*(+8.18) + (1-p)*(-14.81)
gives p ~ 0.44 (checkpoint traces give ~0.39); a state with ~40%
quick-success probability would show exactly the observed conditional value
without any critic error.

Revised interpretation: the learning limitation on basic raw+shaping is
real, but its location is unresolved. Supported: no mechanism earned
adoption under basic/health/defend/toy/latency gates; A5 reduced kill-target
drift (6.810 -> 2.979) and improved basic descriptively (-234.383 ->
-110.317, reached 27/60 vs 13/60), but its paired improvement over raw
control is uncertain (+124.067 [-5.783, +253.917]) and health regressed
(484.733/32 -> 392.400/16); A6 was correctly skipped; shaped-only remains
the validated official Doom path; R1/R2/R3/C1/C2/A5 stay opt-in. Retracted:
"critic underestimation is established"; "C1/C2 failed because backup
starvation persists"; "no-TM proves backup starvation remains"; "root cause
supported"; gate 4 failures as evidence about C1/C2/propagation; and any
claim that the quick-kill bias requires experience replay or a nonlinear
critic. Reward-mechanism track CLOSED; no replay/nonlinear-critic phase
started; A5 + shaped-only skipped. Round 2 report/summary were regenerated
with the metric relabeled "outcome-conditioned quick-kill V-G (not an
accuracy measure)" and the all-aligned/other-aligned columns. Evaluation-first
follow-up (not executed; pre-registration required): freeze policy, critic
and reward normalization during evaluation; compare V with Monte Carlo
returns over ALL aligned states and all outcomes; for state-specific
evaluation use repeated rollouts from saved states or state groups defined
only from current/past observations; report quick-kill probability
calibration separately from value calibration; keep existing performance and
health gates.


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
- Demo unit tests (no ViZDoom needed): 34 tests / 256 assertions green
  (`cd demos/doom && jolt -M:test`), including the scenario/raw-reward
  amendment #2 tests, audit fixes 1-7 and the attention selection-diff
  synthetic row.
- Demo unit + sidecar integration tests with `DOOM_PYTHON` set: 41 tests / 284
  assertions green (seeded pairing, shaped-only wandering zero env reward +
  raw info, kill event shaping, teacher kill feedback, scripted basic, async
  realtime smoke, 1000-step latency budget).
- Bench suite 2 tests / 11 assertions; bnm-compat 11 tests / 175 assertions
  green. Engine diff remains generic.
- Artifacts: `demos/doom/results/{trials.jsonl,summary.edn,d4.jsonl,
  d4_summary.edn,ablations.jsonl,ablations_summary.edn,traces.jsonl,
  attention.txt,latency.txt,async-smoke.txt}`; superseded amendment #1
  raw+shaping diagnostic copies are under
  `demos/doom/results/diagnostic-raw-shaping/`.

## Doom effectiveness round v2: long-horizon benchmark + health_gathering diagnosis (2026-12-18)

Pre-registered in `demos/doom/PREREGISTRATION.md` (commit `982f384`);
artifacts under `demos/doom/results/effectiveness-v2/` (`summary.edn` plus
175 per-task shards). Official scenario files and 12-episode artifacts are
unchanged; no mechanism was adopted. The generic policy `:epsilon` option is
default off and bit-identical (tests-first: `holon.agent.policy-test`).

### V2-A long-horizon benchmark (5 seeds x 60 episodes = 300/ scenario/policy)

Raw simulator reward, official shaped-only scenarios; 12-episode block
means are blocks `0-11 / 12-23 / 24-35 / 36-47 / 48-59`. Per-seed means are
in `summary.edn`; block 0 reproduces the 12-episode reference exactly
(basic agent -62.6, defend 2.2, health 484.7).

| Scenario | Policy | Mean | SD | Steps | Reached | 12-episode block means |
|---|---|---:|---:|---:|---:|---|
| basic | agent | +17.72 | 102.92 | 16.1 | 237/300 | -62.6 / 7.6 / 43.6 / 46.9 / 53.1 |
| basic | linear-Q | -72.08 | 170.91 | 32.8 | 164/300 | -182.0 / -63.0 / -46.0 / -50.4 / -19.0 |
| basic | scripted | +57.03 | 51.01 | 8.8 | 287/300 | 58.0 / 59.9 / 47.5 / 54.0 / 65.9 |
| basic | random | -142.70 | 198.23 | 41.2 | 108/300 | -143.8 / -177.3 / -143.6 / -80.3 / -168.5 |
| health_gathering | agent | 466.65 | 154.67 | 131.4 | 142/300 | 484.7 / 467.5 / 483.5 / 454.7 / 442.9 |
| health_gathering | linear-Q | 516.27 | 152.16 | 139.7 | 194/300 | 523.8 / 470.3 / 513.3 / 551.8 / 522.1 |
| health_gathering | scripted | 457.64 | 103.91 | 134.2 | 105/300 | 453.2 / 447.3 / 463.0 / 463.1 / 461.6 |
| health_gathering | random | 396.63 | 106.98 | 121.6 | 67/300 | 370.7 / 420.0 / 421.3 / 381.8 / 389.4 |
| defend_the_center | agent | 3.18 | 2.48 | 113.6 | 216/300 | 2.2 / 2.3 / 3.6 / 3.4 / 4.4 |
| defend_the_center | linear-Q | 5.87 | 3.79 | 127.3 | 251/300 | 3.0 / 5.6 / 6.5 / 7.3 / 7.1 |
| defend_the_center | scripted | 0.98 | 1.14 | 79.9 | 79/300 | 1.0 / 1.1 / 1.0 / 0.7 / 1.0 |
| defend_the_center | random | 0.58 | 1.16 | 85.7 | 52/300 | 0.8 / 0.6 / 0.5 / 0.6 / 0.5 |

Agent per-seed 60-ep means/reached: basic -2.5/48, 32.6/49, 28.7/50,
-8.3/40, 38.1/50; health 321.3/1, 391.3/15, 538.1/42, 477.2/30, 605.3/54;
defend 3.6/55, 4.2/46, 0.3/7, 3.3/57, 4.5/51. The 60-episode protocol
confirms basic/defend improve over the 12-episode reference, while
health_gathering is flat-to-slightly-declining and remains the diagnosis
target; linear-Q is the strongest equal-budget health/defend baseline
(health 516.27, defend 5.87), scripted is strongest on basic (57.03).

### V2-B health_gathering diagnosis arms (5 seeds x 60 episodes = 300/arm/scenario)

Strength baseline on health = strongest equal-budget V2-A baseline
(linear-Q 516.27). `diff` is arm - linear-Q pooled paired-seed difference
with 95% bootstrap CI (10,000 resamples seed 20261217); adoption requires CI
lo > 0 and basic/defend no-regression gates.

| Arm | Health mean / reached | Health 12-ep blocks | Diff vs linear-Q [CI] | Basic mean / reached | Defend mean / reached | Basic NR | Defend NR | Adopt? |
|---|---:|---|---:|---:|---:|---|---|---|
| default | 466.65 / 142 | 485/467/483/455/443 | -49.61 [-161.73, +62.51] | 17.72 / 237 | 3.18 / 216 | yes | yes | no |
| explore-eps0.1 | 514.00 / 193 | 499/488/520/525/538 | -2.27 [-85.84, +67.71] | 28.86 / 237 | 2.82 / 221 | yes | yes | no |
| critic-c1 | 381.92 / 70 | 427/339/382/386/375 | -134.35 [-214.84, -23.60] | 21.96 / 241 | 3.57 / 276 | yes | yes | no |
| critic-alpha0.01 | 451.51 / 140 | 475/446/429/471/436 | -64.76 [-81.12, -44.37] | 18.90 / 229 | 3.19 / 253 | no | yes | no |
| critic-c1+alpha0.01 | 431.88 / 127 | 446/451/427/426/409 | -84.39 [-170.51, +1.73] | 18.00 / 234 | 3.60 / 268 | yes | yes | no |
| channel-norm-a5 | 388.08 / 79 | 392/381/384/389/394 | -128.19 [-208.15, -32.27] | 29.23 / 257 | 3.55 / 274 | yes | yes | no |
| env-only | 384.99 / 68 | 392/345/396/384/409 | -131.28 [-210.52, -45.67] | -160.26 / 136 | 4.03 / 274 | no | yes | no |
| tm-off | 410.33 / 103 | 437/428/418/393/376 | -105.93 [-186.48, +9.68] | 8.06 / 228 | 3.75 / 263 | no | yes | no |

No arm meets health efficacy (all CI lower bounds <= 0); `explore-eps0.1`
is the closest (514.0 vs 516.3, CI includes 0; it is above default +47.35
and passes basic/defend no-regression), but fails the primary efficacy gate,
so **adopted arms: none**. `critic-alpha0.01`, `env-only`, and `tm-off` also
fail basic no-regression (env-only collapses basic to -160.26).

### Outcome-independent frozen-checkpoint V calibration (health_gathering)

Frozen policy/critic snapshots at episode checkpoints [0,15,30,45,59],
one frozen probe episode per checkpoint/seed (probe seed `500+seed`; zero
learning rates), all probe decisions pooled across checkpoints/seeds, no
future-outcome filtering. G is the realized discounted composed learning
reward (gamma 0.95); V is pre-update critic estimate.

| Arm | n states | mean V | mean G | bias (V-G) | RMSE | corr |
|---|---:|---:|---:|---:|---:|---:|
| default | 3176 | 14.40 | 18.31 | -3.91 | 10.09 | 0.323 |
| critic-c1 | 2792 | 12.24 | 17.63 | -5.39 | 10.84 | 0.473 |
| critic-alpha0.01 | 3344 | 12.14 | 18.55 | -6.41 | 10.00 | 0.566 |
| critic-c1+alpha0.01 | 3120 | 12.11 | 18.36 | -6.25 | 10.37 | 0.562 |

All four arms underestimate mean returns on health; larger critic alpha and
C1 improve correlation but not mean bias. The pre-registered aligned subset
(enemy visible with `|enemy-bearing| <= 0.12`) is empty on health_gathering
because the scenario has no enemies; all-states calibration is reported and
the aligned-subset fields are nil/N/A.

### 200-episode ceiling curves (health_gathering, 5 seeds = 1000 episodes/policy)

| Policy | Mean | Reached | Steps | Per-seed means | 20-episode block means |
|---|---:|---:|---:|---|---|
| agent | 475.56 | 508/1000 | 132.0 | 297.1, 509.3, 582.5, 366.3, 622.6 | 472/484/444/470/475/503/501/470/470/467 |
| linear-Q | 547.33 | 740/1000 | 145.2 | 558.8, 567.0, 518.1, 551.0, 541.7 | 504/512/533/577/548/577/572/555/570/525 |

Longer training does not lift the agent's health ceiling above linear-Q; the
agent remains flat around 467-503 after episode 60 and seeds 1/4 remain weak.
No Doom official scenario/config/12-episode artifact changed; the 12-episode
protocol remains the short-horizon reference.

## Doom effectiveness round v3: defend-focused arms + 200-episode ceilings (2026-12-18)

Pre-registered in `demos/doom/PREREGISTRATION.md` (`0a24b3b`, typo fix
`56e0a73`); artifacts under `demos/doom/results/effectiveness-v3/`
(`summary.edn` + 90 shards). Official scenario files and engine/agent
defaults unchanged; no arm adopted. Adapter joint-action support expands one
6-way product group to the official component action map, with tests-first
shared-credit tests.

### V3-A 200-episode ceiling curves (5 seeds = 1000 episodes/policy)

Raw reward; 20-episode block means (`0-19,...,180-199`). Health reference
curves are the accepted v2 200-episode artifacts; `explore-eps0.1` health is
new in v3.

| Scenario | Policy | Mean | SD | Steps | Reached | Per-seed means/reached | 20-episode blocks |
|---|---|---:|---:|---:|---:|---|---|
| basic | agent | +44.26 | 65.4 | 11.3 | 900/1000 | 35.1/175, 45.5/180, 50.1/183, 39.8/175, 50.7/187 | -39.0 / 40.0 / 52.2 / 52.1 / 54.8 / 51.3 / 52.9 / 56.8 / 63.5 / 58.1 |
| basic | linear-Q | +7.17 | 130.4 | 18.2 | 790/1000 | -95.6/109, 34.7/177, 18.8/163, 39.7/172, 38.3/169 | -131.3 / -47.7 / -37.2 / 9.7 / 5.8 / 30.2 / 59.6 / 64.3 / 61.4 / 57.0 |
| basic | scripted | +55.51 | 56.6 | 8.9 | 955/1000 | 56.9/194, 59.2/194, 51.1/188, 54.9/188, 55.4/191 | 60.2 / 46.8 / 64.0 / 58.9 / 61.0 / 41.3 / 48.5 / 50.8 / 64.6 / 58.9 |
| defend_the_center | agent | 4.48 | 3.3 | 121.5 | 770/1000 | 6.4/194, 6.4/186, 0.0/8, 3.2/191, 6.3/191 | 2.1 / 3.4 / 4.0 / 4.7 / 5.0 / 5.0 / 5.0 / 4.9 / 5.1 / 5.5 |
| defend_the_center | linear-Q | 7.27 | 3.6 | 136.1 | 909/1000 | 7.3/192, 7.3/178, 6.7/179, 7.1/179, 8.0/181 | 4.0 / 6.3 / 7.4 / 7.2 / 8.2 / 8.3 / 7.6 / 8.2 / 7.3 / 8.3 |
| health_gathering | agent (v2) | 475.56 | 162.7 | 132.0 | 508/1000 | 297.1/1, 509.3/120, 582.5/164, 366.3/33, 622.6/190 | 471.9 / 484.4 / 443.6 / 470.5 / 474.7 / 502.7 / 500.7 / 470.2 / 469.9 / 466.9 |
| health_gathering | linear-Q (v2) | 547.33 | 138.2 | 145.2 | 740/1000 | 558.8/157, 567.0/157, 518.1/133, 551.0/149, 541.7/144 | 504.1 / 511.5 / 533.2 / 577.2 / 548.1 / 577.0 / 572.1 / 555.2 / 569.8 / 525.0 |
| health_gathering | explore-eps0.1 | 534.38 | 139.0 | 143.7 | 699/1000 | 508.2/124, 590.9/173, 570.7/164, 556.5/154, 445.6/84 | 493.4 / 509.2 / 539.4 / 527.1 / 570.4 / 558.6 / 541.5 / 534.2 / 534.2 / 535.8 |

Basic agent rises to ~52-63 after episode 40, near scripted (scripted 55.5
pooled); defend agent rises from 2.1 to ~5.0-5.5 but remains below linear-Q
(7.27 pooled, 8.3 final block); health `explore-eps0.1` at 200 episodes
improves on default (534.4 vs 475.6) and approaches but still trails
linear-Q (547.3).

### V3-B defend-focused arms at 60 episodes (5 seeds x 60 = 300/arm/scenario)

All arms on all three gated scenarios; strongest equal-budget baseline per
scenario from v2-A: basic scripted 57.03, health linear-Q 516.27, defend
linear-Q 5.87. Diffs (CI) are paired-seed bootstrap (10,000 resamples seed
20261217) vs that scenario's strongest baseline; deltas 15/15/0.3.

| Arm | Basic mean / reached [diff, CI] | Health mean / reached [diff, CI] | Defend mean / reached [diff, CI] | Health 12-ep blocks | Defend 12-ep blocks | NI all / SUP any / floors | Adopt? |
|---|---|---|---|---|---|---|---|
| `policy-eta-0.01` | -153.23/149 (-210.25 [-282.18,-110.04]) | 368.92/62 (-147.35 [-194.53,-100.16]) | 3.39/289 (-2.48 [-2.84,-2.16]) | 394/381/343/360/367 | 3.2/3.8/3.4/3.3/3.3 | no / no / no | no |
| `policy-tau-0.5` | -37.15/217 (-94.18 [-175.96,-37.27]) | 444.81/126 (-71.45 [-135.51,-27.07]) | 3.82/274 (-2.06 [-2.47,-1.53]) | 468/478/408/409/461 | 2.9/3.5/4.3/4.1/4.3 | no / no / no | no |
| `joint-action-group` | 16.66/242 (-40.36 [-49.34,-32.38]) | 395.25/82 (-121.01 [-209.88,-33.91]) | 4.08/256 (-1.80 [-2.97,-0.62]) | 408/432/424/355/358 | 2.3/2.9/4.4/4.9/6.0 | no / no / no | no |
| `eps-0.1-eta-0.01` | -126.89/134 (-183.91 [-235.99,-120.95]) | 424.97/115 (-91.29 [-153.32,-29.27]) | 1.95/177 (-3.93 [-4.86,-3.12]) | 479/472/385/397/392 | 1.8/2.2/1.9/1.7/2.2 | no / no / no | no |

Controls (v2-A 60-ep): default health 466.65/142, basic 17.72/237, defend
3.18/216; linear-Q health 516.27/194, defend 5.87/251; scripted basic
57.03/287. **Adopted arm: none** (no arm satisfies NI on all three or any
superiority; per the pre-registered rule, root-cause again and do not relax
gates post hoc). Joint-action-group reaches the defend absolute floor (4.08)
and lifts defend's late blocks to 6.0, but remains significantly below
linear-Q and misses basic/health non-inferiority; policy-tau-0.5 is also
better than default on defend (3.82) but not enough; eta 0.01 hurts all three
scenarios, and combining epsilon 0.1 with eta 0.01 loses the health gain of
epsilon 0.1 alone (424.97 vs 514.00 at 60 episodes). No official scenario,
12-episode reference, or engine/agent default changed.

## Doom effectiveness round v4: defend seed-3 collapse diagnosis + tau annealing + Q-actor (2026-12-18)

Pre-registered in `demos/doom/PREREGISTRATION.md` (`1f63bb0`); artifacts
under `demos/doom/results/effectiveness-v4/` (`summary.edn`, 80 shards,
`diagnose-seed3/`). Official scenario files/hashes and engine/agent defaults
unchanged when new options are off; no arm adopted.

### V4-A passive diagnosis: defend_the_center agent seed-3 200-episode collapse

Reproduced the accepted v3 200-episode shard exactly (all 200 episodes match
on rewards, steps, reached, action counts, mean/min drive, focus count, and
feature width). Per-group action marginals (normalized within each action
group, summing to 1), mean per-group policy entropy, and mean drive sum by
50-episode block:

| Episodes | Mean reward | Mean per-group entropy | Mean drive | Turn marginals (left/still/right) | Fire marginals (off/on) |
|---|---:|---:|---:|---|---|
| 0-49 | 0.24 | 0.377 | 6.72 | 0.096 / 0.826 / 0.078 | 0.726 / 0.274 |
| 50-99 | 0.04 | 0.155 | 5.42 | 0.005 / 0.989 / 0.006 | 0.848 / 0.152 |
| 100-149 | -0.32 | 0.122 | 4.36 | 0.009 / 0.974 / 0.017 | 0.929 / 0.071 |
| 150-199 | 0.14 | 0.183 | 6.25 | 0.002 / 0.993 / 0.004 | 0.727 / 0.273 |

Trace entropy (sum over groups) drops from mean 1.735 in episode 0 to 0.330
at episode 50, 0.106 at episode 100, and 0.040 at episode 199 (episode 199 is
66 decisions, 66/66 fire-off, almost all turn-still). `diagnose-seed3/`
contains `summary.edn` (period marginals/entropy/drive plus v3 match flags),
`episodes.jsonl` (200 rows with action counts, entropy, drive/focus/feature
stats), and `trace.jsonl` (633 decisions across episodes
0,1,2,50,100,150,199 with phase, health, ammo, enemy count/bearing,
need-values, drives, focus count, feature width, action probabilities and
entropy). This is a softmax policy collapse / stuck-action-distribution
failure on seed 3 (reward ~0 across all 200 episodes), not an environment-seed
corruption or code regression; no regression test was added (per
pre-registered rule).

### V4-B generic opt-in engine options

- `holon.agent.policy` `:tau-schedule {:start 1.0 :end 0.4 :decisions 6000}`
  linear annealing; tests-first exact tau sequence, default fixed-tau
  bit-identity, scheduled probabilities/act and loop diagnostics/retention.
  `probabilities`/`act!` and loop `:tau` diagnostics use
  `tau(n)=max(end, start-(start-end)*min(1,(n-1)/decisions))`; default path is
  unchanged.
- `holon.agent.q` + `holon.agent.loop` `:policy {:q-actor true ...}`:
  per-group linear Q(lambda) with dense eligibility traces, full update,
  epsilon-greedy argmax (ties lowest index), epsilon decay, composed credit
  reward, episode trace clearing (terminal loop step and adapter step-cap
  reset). Tests cover equality with `doom.baselines` linear-Q on a 60-step toy
  sequence (actions, epsilon/steps, weights, traces exact), epsilon mixing and
  probabilities, Q target from scaled composed reward vs raw env reward,
  terminal/reset trace clearing, and default (q-actor off) bit-identity. All
  new options are default off/bit-identical.

### V4-C 60-episode arms (300/arm/scenario; v3 adoption rule; strongest v2 baselines basic scripted 57.03, health linear-Q 516.27, defend linear-Q 5.87)

| Arm | Basic mean/reached (diff [CI]) | Health mean/reached (diff [CI]) | Defend mean/reached (diff [CI]) | NI all / SUP any / floors | Adopt? |
|---|---|---|---|---|---|
| `tau-anneal` | 23.21/248 (-33.82 [-46.83,-20.81]) | 360.13/52 (-156.13 [-210.59,-103.88]) | 4.26/272 (-1.61 [-2.36,-0.64]) | no / no / no | no |
| `tau-anneal+joint` | 29.00/250 (-28.03 [-32.00,-22.63]) | 305.69/14 (-210.57 [-242.81,-177.56]) | 3.25/266 (-2.62 [-3.17,-1.94]) | no / no / no | no |
| `tau-anneal+eps0.1` | 24.39/232 (-32.64 [-44.48,-21.87]) | 394.91/88 (-121.36 [-216.76,+10.04]) | 3.47/234 (-2.40 [-3.44,-1.37]) | no / no / no | no |
| `q-actor` | -40.40/177 (-97.43 [-132.37,-72.81]) | 451.77/138 (-64.49 [-85.64,-39.67]) | 1.96/155 (-3.91 [-4.26,-3.64]) | no / no / no | no |
| `q-actor+joint` | -63.44/149 (-120.46 [-170.54,-75.22]) | 471.53/156 (-44.73 [-72.77,-16.99]) | 2.96/202 (-2.92 [-3.61,-2.46]) | no / no / no | no |

Controls (v2-A 60-ep 300/scenario, embedded in `summary.edn :controls`):
default health 466.65/142, basic 17.72/237, defend 3.18/216; linear-Q health
516.27/194, defend 5.87/251; scripted basic 57.03/287. All arms ran without
failures (75 arm shards = 4,500 episodes; 5 curve shards = 1,000 episodes).

**Adopted arm: none** (no NI/SUP/floors pass; root-cause again per
pre-registered rule). `tau-anneal` is the best v4 defender (defend 4.26/272,
above default 3.18/216 and v3 joint 4.08/256) but collapses health to
360.13; tau-anneal+joint is the best v4 basic (29.00/250) but hurts health.
Q-actor with composed credit reward underperforms the linear-Q baseline on
all three scenarios (defend 1.96 vs 5.87; health 451.77 vs 516.27; basic
-40.40 vs scripted 57.03) despite exact Q-rule equivalence on the toy
sequence, isolating reward composition/feature/attention/TM differences from
the bare Q(lambda) update.

### V4-D best-defender 200-episode curve (tau-anneal, defend_the_center)

| Policy/arm | Mean | Reached | Per-seed means | 20-episode blocks |
|---|---:|---:|---|---|
| tau-anneal (v4 best defender) | 5.31 | 945/1000 | 6.425, 5.555, 6.725, 3.165, 4.670 | 3.03 / 4.68 / 5.08 / 5.18 / 5.85 / 5.99 / 5.65 / 5.93 / 5.76 / 5.93 |
| agent (v3 reference) | 4.48 | 770/1000 | 6.425, 6.435, 0.025, 3.215, 6.300 | 2.1 / 3.4 / 4.0 / 4.7 / 5.0 / 5.0 / 5.0 / 4.9 / 5.1 / 5.5 |
| linear-Q (v3 reference) | 7.27 | 909/1000 | 7.265, 7.335, 6.725, 7.065, 7.970 | 4.0 / 6.3 / 7.4 / 7.2 / 8.2 / 8.3 / 7.6 / 8.2 / 7.3 / 8.3 |

Tau annealing fixes the seed-3 collapse (6.725 vs 0.025) and lifts the
agent's defend 200-ep mean to 5.31 / 945 reached, but still trails linear-Q
(7.27 / 909) and is not adopted (fails 60-episode health/NI gates). No
official scenario, 12-episode reference, or engine/agent default changed.

## Doom effectiveness round v5: Bayesian arbiter over modular needs/env Q modules (2026-12-18)

Pre-registered in `demos/doom/PREREGISTRATION.md` (`f85f2da`); failing tests
committed before implementation (`38cb1af`); implementation at `e095cbd`;
artifacts under `demos/doom/results/effectiveness-v5/` (`summary.edn`, 60
60-episode arm shards, 5 curve shards, `latency.edn`). Adapter-side only:
official scenario files/config hashes unchanged (`basic` `fnv1a32-5b25066f`,
`health_gathering` `fnv1a32-e3db6126`, `defend_the_center`
`fnv1a32-42f1f773`), no engine/default changes, no Doom learned regions
(hand-picked modules are the interim arbiter test per standing direction);
S1b-2 work was not part of v5 and was later landed separately as the stopped
preflight baseline `04333ce` under the 2026-12-19 scope-change amendment
(`docs/S1C-SCOPE-AMENDMENT-S1B2-PAUSED.md`).

Runner commands (from `demos/doom`, `DOOM_PYTHON` set):
`jolt -M:doom -m doom.effectiveness-v5 arm --scenario <id> --arm <arm>
--seed <1-5> --episodes 60 --out <shard.edn>` (also `curve-arm`, `latency`,
`report`). All 4 arms x 3 scenarios x 5 seeds were reported; control D
(`modular-fixed`) is not an adoption candidate.

### V5-A mechanism implemented

`doom.modular` + `doom.effectiveness-v5` implement per-module per-group linear
Q(lambda) heads on the linear-Q feature vector (width 627), own reward
channels (`:env` learning reward, scenario needs drive reductions, `:explore`
0.2 x new item ids with per-episode reset), shared exploration RNG seed 17 and
epsilon schedule, 40-bit psi context vector, arbiter feature-width 40 seed
`seed+1000`, all-module updates on executed actions, chosen-module counts,
and fixed additive-sum control. Tests-first parity: single `:env`-only module
matches `doom.baselines` linear-Q exactly on deterministic random+greedy
sequences (weights/traces/eps/steps/actions/rewards and done/cap trace resets).

### V5-B 60-episode arms (300/arm/scenario; strongest v2-A baselines fixed: basic scripted 57.0267, health linear-Q 516.2667, defend linear-Q 5.8733)

Diffs/CI vs scenario strongest baseline (paired-seed bootstrap 10k seed
20261217; deltas 15/15/0.3). Means/reached are pooled 300 episodes.

| Arm | Basic mean/reached (diff [CI]) | Health mean/reached (diff [CI]) | Defend mean/reached (diff [CI]) | NI all / SUP any / floors | Adopt? |
|---|---|---|---|---|---|
| A `arbiter-needs-env` | -68.42/171 (-125.45 [-195.28,-80.05]) | 553.17/231 (+36.91 [+5.47,+62.15]) | 2.05/148 (-3.82 [-5.21,-2.73]) | no / yes / no | no |
| B `arbiter-needs-env-greedy` | -54.50/160 (-111.53 [-130.63,-98.81]) | 526.72/203 (+10.45 [-25.81,+46.72]) | 1.54/128 (-4.33 [-4.79,-3.87]) | no / no / no | no |
| C `arbiter-needs-env-explore` | -105.58/137 (-162.61 [-188.15,-138.98]) | 524.35/205 (+8.08 [-51.64,+79.03]) | 1.95/154 (-3.93 [-4.54,-3.21]) | no / no / no | no |
| D control `modular-fixed` | -11.69/208 (-68.72 [-80.91,-55.94]) | 558.49/233 (+42.23 [-14.60,+99.63]) | 3.26/230 (-2.62 [-3.01,-2.23]) | no / no / no | not a candidate |

Per-seed means (seeds 1-5):

- A: basic `-200.37, -9.43, -63.18, -25.70, -43.43`; health `594.53, 586.40, 526.33, 512.20, 546.40`; defend `0.20, 3.40, 2.25, 2.18, 2.22`.
- B: basic `-41.38, -35.58, -43.03, -98.60, -53.92`; health `560.47, 508.60, 544.07, 499.40, 521.07`; defend `1.47, 1.73, 1.30, 2.17, 1.05`.
- C: basic `-125.27, -57.25, -149.42, -97.92, -98.05`; health `444.60, 582.53, 467.87, 526.73, 600.00`; defend `3.80, 1.05, 2.13, 1.42, 1.33`.
- D: basic `12.80, -16.17, -29.88, -27.62, 2.40`; health `568.07, 485.73, 569.13, 567.40, 602.13`; defend `3.20, 3.18, 3.48, 3.38, 3.03`.

12-episode block means (five blocks per arm/scenario):

| Arm | Basic blocks | Health blocks | Defend blocks |
|---|---|---|---|
| A | -163.10 / -105.97 / -57.30 / 3.40 / -19.15 | 562.60 / 546.73 / 533.93 / 536.67 / 585.93 | 1.92 / 2.00 / 2.35 / 2.40 / 1.58 |
| B | -94.60 / -66.20 / -40.83 / -60.85 / -10.03 | 528.00 / 571.27 / 479.27 / 511.87 / 543.20 | 1.43 / 1.80 / 1.73 / 1.73 / 1.02 |
| C | -126.57 / -139.33 / -93.23 / -69.70 / -99.07 | 532.07 / 540.73 / 529.13 / 484.27 / 535.53 | 1.60 / 1.27 / 1.93 / 2.20 / 2.73 |
| D | -98.75 / 18.23 / -1.15 / -16.35 / 39.55 | 526.47 / 547.40 / 567.87 / 561.60 / 589.13 | 2.25 / 3.25 / 3.55 / 3.83 / 3.40 |

**Adopted arm: none** (no candidate satisfies NI all / floors all or SUP any
with NI all; control D alone also does not pass, so no control-alone finding).
A has a significant health superiority over linear-Q (`+36.91`, CI
`[+5.47,+62.15]`, floor 231/300 >= 180), and D health is non-inferior
(`+42.23`, CI lo -14.60 > -15) but not superior; both fail basic and defend
non-inferiority/floors. B's greedy arbiter collapses toward `:env` on health
(96.6% of decisions) and loses the A health gain; C's explore module takes
20.8-52.5% of decisions and reduces basic/defend returns. All failures are
reported without gate relaxation; per the pre-registered rule this round
fails adoption and requires root-cause again before any v6/pre-reg change.

Controls (accepted v2-A 60-ep, reused; embedded in `summary.edn :controls`):
default basic 17.72/237, health 466.65/142, defend 3.18/216; linear-Q basic
-72.08/164, health 516.27/194, defend 5.87/251; scripted basic 57.03/287,
health 457.64/105, defend 0.98/79; random basic -142.70/108, health 396.63/67,
defend 0.58/52. Accepted v4 references are embedded under `:reference-v4`.

### V5-C module-choice diagnostics (fraction of decisions; candidate arms)

| Arm | Basic | Health | Defend |
|---|---|---|---|
| A | env .377 / threat .370 / aim .253 | env .475 / health .525 | env .225 / health .344 / ammo .212 / aim .219 |
| B | env .549 / threat .098 / aim .353 | env .966 / health .034 | env .116 / health .354 / ammo .156 / aim .375 |
| C | env .292 / threat .112 / aim .348 / explore .247 | env .217 / health .258 / explore .525 | env .257 / health .124 / ammo .280 / aim .130 / explore .208 |

Totals (decisions): A basic 9,049, health 43,888, defend 29,253; B 8,811 /
42,504 / 28,562; C 10,978 / 42,576 / 29,810. Full counts per epoch/seed are
in the shards and `summary.edn :module-choice`.

### V5-D latency (defend_the_center seed 1, 400 non-reset decisions; ms)

| Arm | End-to-end median / p99 (mean) | V5 agent-side median / p99 (mean) | Env step median / p99 (mean) |
|---|---|---|---|
| A | 0.433 / 0.829 (0.473) | 0.200 / 0.351 (0.222) | 0.232 / 0.453 (0.250) |
| B | 0.424 / 0.684 (0.486) | 0.193 / 0.380 (0.226) | 0.230 / 0.443 (0.260) |
| C | 0.452 / 0.659 (0.467) | 0.225 / 0.382 (0.227) | 0.228 / 0.363 (0.240) |
| D | 0.403 / 0.621 (0.416) | 0.168 / 0.237 (0.171) | 0.230 / 0.411 (0.246) |

### V5-E 200-episode defend_the_center curve (best candidate defender: A `arbiter-needs-env`)

Selected by pre-registered rule among A-C: highest 60-episode defend pooled
mean (A 2.05 > C 1.95 > B 1.54). Seeds 1-5, 200 episodes each (1000 total),
20-episode block means:

| Policy/arm | Mean | Reached | Per-seed means | 20-episode blocks |
|---|---:|---:|---|---|
| A `arbiter-needs-env` (v5) | 2.105 | 516/1000 | -0.105, 2.875, 2.345, 2.670, 2.740 | 1.85 / 2.41 / 1.89 / 2.16 / 2.51 / 2.37 / 2.18 / 2.41 / 1.57 / 1.70 |
| agent (v3 reference) | 4.48 | 770/1000 | 6.425, 6.435, 0.025, 3.215, 6.300 | 2.14 / 3.40 / 4.00 / 4.70 / 5.00 / 4.98 / 4.99 / 4.93 / 5.14 / 5.52 |
| linear-Q (v3 reference) | 7.27 | 909/1000 | 7.265, 7.335, 6.725, 7.065, 7.970 | 3.95 / 6.28 / 7.39 / 7.18 / 8.19 / 8.30 / 7.64 / 8.22 / 7.27 / 8.30 |
| tau-anneal (v4 reference) | 5.31 | 945/1000 | 6.425, 5.555, 6.725, 3.165, 4.670 | 3.03 / 4.68 / 5.08 / 5.18 / 5.85 / 5.99 / 5.65 / 5.93 / 5.76 / 5.93 |

A's 200-episode defend curve remains well below all accepted references
(2.105/516 vs agent 4.48/770, linear-Q 7.27/909, tau-anneal 5.31/945), with
seed 1 near zero (-0.105/14) dominating the gap; the 60-episode health gain
did not transfer to defend.

### V5-F operations and determinism

- Clean-HEAD suites: engine **336 tests / 22,167 assertions**, bench **29 /
  2,511**, demo unit **70 / 3,473**, demo+sidecar **79 / 3,511** — all green.
- Engine generic/no domain tokens; no existing engine/default path changed;
  official scenario config hashes remain unchanged as listed above.
- Deterministic same-seed rerun: all 12 seed-1 arm shards (4 arms x 3
  scenarios) and the A defend curve seed-1 shard reproduced numeric EDN
  artifacts exactly; timing/latency fields excluded from equality checks.
- Standing architecture requirements (domain-generic regions/signals, no
  privileged player/self ontology, mixed-input controls, S1c cross-domain
  fixtures and region<->decision-node lifecycle) are recorded for the S1c
  amendment draft after v5; they did not alter any frozen v5 mechanism/value.
  Hand-picked v5 modules are an interim arbiter test, not end-state regions.

## Post-remediation v5 retest: Doom learning effectiveness (2026-12-19)

### Provenance and protocol

Re-ran the frozen v5 protocol from `demos/doom/PREREGISTRATION.md` on the
remediated engine base commit `a0b251e` (post-review fixes, S1b-2 cleanup,
scope amendment, final gate). Accepted artifacts under
`demos/doom/results/effectiveness-v5/` were left untouched; new artifacts are
under `demos/doom/results/effectiveness-v5-post-remediation/`
(`summary.edn`, 60 60-episode arm shards + 5 200-episode curve shards under
`shards/`, `latency.edn`, `telemetry-summary.edn/jsonl`, `report.html`,
`provenance.edn`).

Scenarios/config hashes are unchanged (`basic` `fnv1a32-5b25066f`,
`health_gathering` `fnv1a32-e3db6126`, `defend_the_center`
`fnv1a32-42f1f773`), seeds 1-5, 60 episodes/arm/scenario, arms A-D and
adoption rule identical (paired-seed bootstrap 10k seed 20261217; NI deltas
15/15/0.3; floors basic mean >= 0 + reached >= 240/300, defend mean >= 4.0,
health mean >= 500 + reached >= 180/300; strongest baselines fixed from
accepted v2-A; no gate changes). Default-off telemetry recorded compact
per-episode utilization summaries during arm shards (Q trace occupancy/cap
hits, module trace norms/weight means, arbiter posterior mu/var summaries,
action entropy) and a self-contained HTML report was generated from them.

### 60-episode arms (300 episodes/arm/scenario; strongest baselines fixed as in v5)

| Arm | Basic mean/reached (diff [CI]) | Health mean/reached (diff [CI]) | Defend mean/reached (diff [CI]) | NI all / SUP any / floors | Adopt? |
|---|---|---|---|---|---|
| A `arbiter-needs-env` | -41.27/177 (-98.29 [-125.84,-70.69]) | 561.77/232 (+45.51 [+16.23,+74.79]) | 1.88/139 (-4.00 [-4.90,-2.99]) | no / yes / no | no |
| B `arbiter-needs-env-greedy` | -52.06/167 (-109.08 [-116.17,-98.93]) | 524.79/203 (+8.52 [-32.25,+53.71]) | 1.19/104 (-4.68 [-5.33,-4.01]) | no / no / no | no |
| C `arbiter-needs-env-explore` | -95.60/139 (-152.63 [-179.33,-122.65]) | 521.83/202 (+5.56 [-61.36,+62.65]) | 1.52/133 (-4.35 [-4.61,-4.03]) | no / no / no | no |
| D control `modular-fixed` | -33.38/203 (-90.41 [-105.90,-64.07]) | 518.45/198 (+2.19 [-28.16,+31.96]) | 2.52/175 (-3.35 [-3.95,-3.00]) | no / no / no | not a candidate |

**Adopted arm: none.** No candidate satisfies NI on all three scenarios or
the absolute floors; control D alone also fails (no control-alone finding).
A keeps the health superiority over linear-Q (`+45.51`, CI
`[+16.23,+74.79]`, floor 232/300 >= 180) but fails basics and defend
non-inferiority/floors; B/C have no passing scenario. Full per-seed and block
means are in `summary.edn`; per-seed means (seeds 1-5):

- A: basic `-62.70, -23.33, -90.93, -30.55, 1.18`; health `551.87, 555.60, 576.07, 577.27, 548.07`; defend `4.37, 0.30, 2.00, 1.85, 0.87`.
- B: basic `-27.75, -48.97, -57.23, -63.98, -62.35`; health `551.87, 583.73, 442.80, 489.47, 556.07`; defend `0.75, 1.92, 0.83, 0.92, 1.53`.
- C: basic `-98.07, -133.63, -106.62, -92.30, -47.38`; health `519.20, 587.40, 525.07, 406.13, 571.33`; defend `1.78, 0.98, 1.72, 1.78, 1.33`.
- D: basic `-41.10, -43.08, -53.40, -46.60, 17.27`; health `563.67, 499.93, 487.53, 516.60, 524.53`; defend `2.00, 2.43, 2.48, 3.03, 2.67`.

Comparison to accepted v5 (pre-remediation, same protocol):

| Arm | Basic mean old -> new | Health mean old -> new | Defend mean old -> new |
|---|---:|---:|---:|
| A `arbiter-needs-env` | -68.42 -> -41.27 | 553.17 -> 561.77 | 2.05 -> 1.88 |
| B `arbiter-needs-env-greedy` | -54.50 -> -52.06 | 526.72 -> 524.79 | 1.54 -> 1.19 |
| C `arbiter-needs-env-explore` | -105.58 -> -95.60 | 524.35 -> 521.83 | 1.95 -> 1.52 |
| D `modular-fixed` | -11.69 -> -33.38 | 558.49 -> 518.45 | 3.26 -> 2.52 |

Qualitatively the outcome is unchanged: remediation gave A a better basic
mean and slightly higher health mean but did not remove the basic/defend
gap, and the other arms are flat or lower. Controls/default/linear-Q/
scripted/random are reused from accepted v2-A (embedded in `summary.edn`):
default basic 17.72/237, health 466.65/142, defend 3.18/216; linear-Q basic
-72.08/164, health 516.27/194, defend 5.87/251; scripted basic 57.03/287,
health 457.64/105, defend 0.98/79; random basic -142.70/108, health 396.63/67,
defend 0.58/52.

### Module-choice diagnostics (fraction of decisions; candidate arms)

| Arm | Basic | Health | Defend |
|---|---|---|---|
| A | env .225 / threat .376 / aim .399 | env .206 / health .794 | env .389 / health .337 / ammo .043 / aim .231 |
| B | env .561 / threat .141 / aim .298 | env .995 / health .005 | env .052 / health .050 / ammo .377 / aim .521 |
| C | env .325 / threat .148 / aim .229 / explore .298 | env .202 / health .256 / explore .543 | env .070 / health .317 / ammo .206 / aim .213 / explore .193 |

A now relies more on needs modules (`aim`/`health`) than accepted v5;
B's greedy arbiter collapses almost entirely onto `:env` on health (99.5%);
C's explore module takes 19-54% of decisions. None rescues basic.

### Utilization telemetry summary (arm shards, 3600 episodes)

| Arm | Mean Q trace occupancy (max) | Trace capacity | Cap-hit groups | Mean action entropy (nats) | Arbiter posterior mu max (mean over shards) | Posterior var mean |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.093 (0.141) | 9,405 | 0 | 0.687 | 0.460 | 0.00672 |
| B | 0.090 (0.139) | 9,405 | 0 | 0.648 | 0.437 | 0.00695 |
| C | 0.095 (0.142) | 12,540 | 0 | 0.710 | 0.375 | 0.00690 |
| D | 0.087 (0.137) | 9,405 | 0 | 0.551 | n/a (no arbiter) | n/a |

Q sparse traces are far below capacity and never hit caps (occupancy ~9%,
max ~14%), so trace-table capacity is not the v5 bottleneck. Module weight
means are near zero for `:aim` while `:env`/`:threat` carry more weight
(detail in `telemetry-summary.edn`). Per-shard summaries are committed rather
than raw per-episode streams to keep the artifact small; the streaming form
is available with `--telemetry-out`/`--telemetry-jsonl` (either flag alone
activates telemetry for both arm and curve-arm). The committed
`telemetry-summary.edn/jsonl` and `report.html` are produced from raw
per-shard `-tel.edn` streams by the committed
`doom.telemetry v5-aggregate` CLI; `provenance.edn` records the exact
commands and deterministic rerun check. Report latency p50/p99 uses the
nearest-rank quantile definition (`ceil(p*n)`), correcting the earlier
reversed p50/p99 display. The report now also includes the compact
learning-health diagnostics section (progress from pooled per-episode rewards
and capacity from per-seed telemetry-summary trace occupancy; all arms/scenarios
report progress `:plateaued`, capacity `:headroom`, informational
`:change-representation-or-learning-params`) without changing any shard or
summary numbers; pdt results remain valid.

### Latency (defend_the_center seed 1, 400 non-reset decisions; ms)

| Arm | End-to-end median / p99 (mean) | V5 agent-side median / p99 (mean) | Env step median / p99 (mean) |
|---|---|---|---|
| A | 0.438 / 0.848 (0.490) | 0.205 / 0.386 (0.224) | 0.232 / 0.453 (0.267) |
| B | 0.433 / 0.825 (0.492) | 0.200 / 0.410 (0.238) | 0.231 / 0.473 (0.253) |
| C | 0.472 / 0.708 (0.512) | 0.237 / 0.372 (0.242) | 0.237 / 0.415 (0.269) |
| D | 0.402 / 0.601 (0.420) | 0.174 / 0.254 (0.175) | 0.229 / 0.355 (0.244) |

All arms remain within the frozen realtime budget (median <= 2 ms, p99 <= 5
ms). Latency files are excluded from deterministic artifact equality.

### 200-episode defend_the_center curve (best candidate A)

By the frozen rule the best candidate defender among A-C is A (highest
60-episode defend pooled mean: A 1.88 > C 1.52 > B 1.19). Seeds 1-5, 200
episodes each (1000 total), 20-episode block means:

| Policy/arm | Mean | Reached | Per-seed means | 20-episode blocks |
|---|---:|---:|---|---|
| A `arbiter-needs-env` (post-remediation) | 2.508 | 539/1000 | 6.305, 0.625, 2.045, 2.060, 1.505 | 1.60 / 1.94 / 2.09 / 2.97 / 2.49 / 2.72 / 2.74 / 2.82 / 2.96 / 2.75 |
| A accepted v5 reference | 2.105 | 516/1000 | -0.105, 2.875, 2.345, 2.670, 2.740 | 1.85 / 2.41 / 1.89 / 2.16 / 2.51 / 2.37 / 2.18 / 2.41 / 1.57 / 1.70 |
| agent (v3 reference) | 4.48 | 770/1000 | 6.425, 6.435, 0.025, 3.215, 6.300 | 2.14 / 3.40 / 4.00 / 4.70 / 5.00 / 4.98 / 4.99 / 4.93 / 5.14 / 5.52 |
| linear-Q (v3 reference) | 7.27 | 909/1000 | 7.265, 7.335, 6.725, 7.065, 7.970 | 3.95 / 6.28 / 7.39 / 7.18 / 8.19 / 8.30 / 7.64 / 8.22 / 7.27 / 8.30 |
| tau-anneal (v4 reference) | 5.31 | 945/1000 | 6.425, 5.555, 6.725, 3.165, 4.670 | 3.03 / 4.68 / 5.08 / 5.18 / 5.85 / 5.99 / 5.65 / 5.93 / 5.76 / 5.93 |

A improves modestly over its accepted v5 curve (2.508/539 vs 2.105/516,
mainly seed 1), but remains far below agent, linear-Q and tau-anneal
references and far below the adoption floor (defend mean floor 4.0,
reached floor 240/300 in 60-ep criterion equivalent; curve 539/1000 meets no
adoption gate and adoption is evaluated only on the 60-ep arms).

### Operations, determinism and answer

- Clean-archive checks at `5f95418` (base `a0b251e` plus telemetry, report,
  sweep, v5-aggregation, audit/hygiene fixes and learning-health diagnostics
  with multi-seed episode-index/deep-snapshot pooling and corrected noise
  floor): engine **613 tests / 200,415 assertions**, bench **41 / 2,827**,
  demo unit **84 / 3,629**, demo+sidecar **93 / 3,665** — all green. C0 runner PASS (Revision 3, all 20 checks true; `summary.edn`,
  `rows.edn`, `calibration.edn` byte-identical to committed artifacts;
  `perf.edn` timing varies by run); engine generic/no domain tokens; accepted
  `effectiveness-v5/` artifacts unchanged. Quality gate baseline refreshed
  with clean-archive provenance and rationale in
  `docs/QUALITY-BASELINE-REVIEW.md`.
- Deterministic same-seed rerun: all 12 seed-1 arm shards (4 arms x 3
  scenarios) and the A defend 200-episode curve seed-1 shard reproduced
  committed EDN shards **byte-identically** (timing/latency excluded); one
  defend seed-1 arm shard was also re-run from the clean archive and matched
  byte-for-byte. Re-running the committed `doom.telemetry v5-aggregate` CLI
  from the clean archive on the raw `-tel.edn` streams reproduced
  `telemetry-summary.edn`, `telemetry-summary.jsonl` and `report.html`
  **byte-identically**. Example telemetry artifacts reproduce from the
  committed `doom.telemetry example` command with identical data excluding
  timing fields (`:decision-ms` and `:latency-ms`).
- Default-off telemetry emits values snapshots/summaries and leaves v5
  artifacts unchanged; accepted `effectiveness-v5/` files were not modified.
- **Does Holon learn to play Doom after remediation?** Honest answer: not to
  the frozen adoption standard. The remediated engine reproduces the same
  qualitative picture — candidate modular arms still fail basic and defend
  non-inferiority/floors; A retains a health-only superiority over linear-Q;
  no arm is adopted and no default changes are made. The health gain does not
  generalize into basic/defend competence, and the 200-episode defender curve
  remains well below both the default agent reference and the linear-Q /
  tau-anneal baselines. Telemetry shows v5 Q traces at ~9% of capacity with no
  cap hits, so further trace-table scaling is not indicated; health remains
  the only scenario where modular arbiter selection is competitive with
  linear-Q.

## Doom tuning round 1: diagnostics-guided TM sizing sweep (pre-fix baseline, 2026-12-19)

**Status: pre-fix baseline.** Run at code `41ac1f4` (parent accepted
diagnostics HEAD `3812bdc`) before the Wave 1+ agent/HTM correctness fixes;
kept as a reference baseline, not for adoption/default changes. New separate
artifacts: `demos/doom/results/tuning-r1/` (`README.md` protocol/results,
`provenance.edn`, per-scenario `summary.edn`, `sweep.edn`, `runs.edn`,
`telemetry.edn`, `telemetry.jsonl`, `report.html`). Accepted
`effectiveness-v5/`, `effectiveness-v5-post-remediation/` and `size-sweep/`
artifacts are untouched.

Protocol: default Doom agent, `basic` and `defend_the_center` (hashes
`fnv1a32-5b25066f`, `fnv1a32-42f1f773`), paired seeds 1-5, 40 episodes per
seed/config/scenario (200/config/scenario; 3200 episodes total), configs
`64x4` (baseline 256 cells), `64x8`, `64x16`, `64x32`, `128x4`, `128x8`,
`256x4`, `256x8` (up to 2048 cells); all non-TM blocks/config/scenario
unchanged. Paired bootstrap comparisons vs baseline use 10,000 resamples seed
20261217, margin 0; all configs reported.

| Scenario | Config | Mean reward | Reached/200 | Diff vs baseline [95% CI] | NI/SUP | State bytes | Trial ms p50/p99 | Diag progress/capacity |
|---|---|---:|---:|---|---|---:|---|---|
| basic | 64x4 | 20.82 | 158 | 0 [0,0] | yes/no | 125,184 | 913/1157 | plateaued/headroom |
| basic | 64x8 | 12.07 | 154 | -8.75 [-32.57,12.15] | no/no | 146,116 | 1144/1321 | plateaued/headroom |
| basic | 64x16 | 5.11 | 146 | -15.71 [-40.44,3.46] | no/no | 187,715 | 1551/2051 | plateaued/headroom |
| basic | 64x32 | 2.15 | 150 | -18.67 [-33.16,-3.53] | no/no | 270,571 | 2819/3087 | plateaued/headroom |
| basic | 128x4 | 17.68 | 154 | -3.14 [-11.91,5.62] | no/no | 145,449 | 963/1128 | plateaued/headroom |
| basic | 128x8 | 17.59 | 153 | -3.24 [-16.69,11.39] | no/no | 187,072 | 1121/1360 | plateaued/headroom |
| basic | 256x4 | -6.83 | 152 | -27.65 [-64.52,8.17] | no/no | 186,755 | 1097/1530 | plateaued/headroom |
| basic | 256x8 | 17.23 | 149 | -3.59 [-8.09,1.06] | no/no | 269,894 | 1390/1575 | plateaued/headroom |
| defend | 64x4 | 3.31 | 162 | 0 [0,0] | yes/no | 137,836 | 5399/5544 | peaked-declining/headroom |
| defend | 64x8 | 3.07 | 161 | -0.24 [-1.47,0.89] | no/no | 147,187 | 5407/5802 | plateaued/headroom |
| defend | 64x16 | 3.57 | 176 | +0.25 [-0.60,1.26] | no/no | 206,740 | 5616/6104 | plateaued/headroom |
| defend | 64x32 | 2.87 | 130 | -0.44 [-2.20,0.84] | no/no | 277,774 | 6964/7449 | plateaued/headroom |
| defend | 128x4 | 3.32 | 153 | 0.00 [-0.80,0.80] | no/no | 146,395 | 4401/4640 | plateaued/headroom |
| defend | 128x8 | 3.18 | 160 | -0.14 [-0.91,0.81] | no/no | 199,265 | 4882/5102 | plateaued/headroom |
| defend | 256x4 | 2.92 | 155 | -0.40 [-1.20,0.53] | no/no | 197,668 | 4551/4836 | plateaued/headroom |
| defend | 256x8 | 4.17 | 182 | +0.85 [0.00,1.68] | yes/no | 271,521 | 5442/5753 | peaked-declining/headroom |

Findings: no larger TM config is significantly superior to 64x4 (basic none,
64x32 significantly worse; defend 256x8 mean/reached higher but CI lower bound
touches 0 and its diagnostics flag a recent peaked-declining trend; selection
stays on smallest tied baseline 64x4 for both). All configs report capacity
`:headroom` (pressure/saturation rates 0; unused cells 79-86% at baseline and
96-98% at 1024-2048 cells), TM prediction accuracy falls with larger context
blocks (basic 0.414 -> 0.117 at 64x32; defend 0.911 -> 0.579), basic is
plateaued everywhere, defend is plateaued for 6/8 configs and peaked-declining
for 64x4/256x8; no config is improving. State bytes roughly double and trial
latency rises with size for no reliable reward gain. This confirms the
existing 3x12 sweep conclusion (no sizing signal, plateau/headroom) at a
longer horizon and points to representation/learning-parameter/algorithm
changes rather than TM cell count; defaults unchanged. Limits: default agent,
two scenarios, one sizing family, 5 seeds x 40 episodes, stochastic spawns;
this baseline predates the Wave 1+ agent/HTM fixes, so future tuning should
use a fresh pre-registered round after those fixes. Full protocol/results and
per-seed details are in `demos/doom/results/tuning-r1/README.md` and
`provenance.edn`. Clean archive `1a825eb`: engine 613/200,415, bench 41/2,827,
demo unit 85/3,633, demo+sidecar 94/3,669, quality PASS zero deltas, C0 PASS
20/20 with summary/rows/calibration byte-identical.


## Unified sensorimotor runtime arm (rfn, separate protocol, 2026-12-19)

Separate from the official v5 and tuning-r1 protocols; pre-registered in
`demos/doom/RFN-PREREGISTRATION.md` before the run (`fd11887` adapter/protocol,
post-processing commits `d39c6f2`, `1be5087`, `20fcf3a`; no defaults or
accepted artifacts changed, adoption out of scope). Arm
`sensorimotor-runtime` wires the unified `holon.sensorimotor.runtime` loop
(Doom classified 4x4 frame through generic visual adapter, SP/TM/scope/
regions/grounding, EFE + habitual + arbiter + skill proposals over multi-group
shared actions, agenda/curiosity/credit) with all Doom mapping in
`demos/doom`. Same scenarios/seeds/episodes (60 episodes x seeds 1-5) as
frozen v5 controls; raw simulator reward; paired seed bootstrap reference.
Artifacts: `demos/doom/results/rfn/` (`report.md`, `summary.edn`,
`diagnostics.edn`, `episodes.jsonl`, `latency.edn`, `protocol.edn`,
`provenance.edn`, `shards/`).

| Scenario | Arm mean reward | Frozen v5 best control | Diff vs strongest [95% CI] | Reached/300 (arm vs best) |
|---|---:|---:|---|---:|
| basic | -210.57 | scripted 57.03 | -267.59 [-275.32, -255.68] | 80 vs 287 |
| health_gathering | 430.55 | linear-q 516.27 | -85.72 [-113.68, -55.17] | 117 vs 194 |
| defend_the_center | 0.31 | linear-q 5.87 | -5.56 [-5.88, -5.22] | 47 vs 251 |

Honest result: the untuned unified runtime arm does not match any strong
frozen v5 control/baseline (beats only random on health_gathering; basic and
defend trail all controls), with learning diagnostics showing
peaked-declining/plateaued progress and capacity `headroom`, EFE fallback
rates below 3%, skill proposals active, and curiosity gated near zero under
critical drive in basic. Runtime step wall time on defend seed 1 was mean
3.68 ms / median 2.91 ms / p99 4.01 ms for 200 non-reset decisions
(informational, load-sensitive). No tuning or adoption is claimed; any
follow-up representation/parameter work must use a new reviewed amendment.

## Opt-in hierarchy Doom arm (hier, separate protocol, 2026-12-20)

Separate from the official v5, tuning-r1 and rfn protocols; pre-registered
in `demos/doom/HIERARCHY-PREREGISTRATION.md` before the controlled run. Arm
`sensorimotor-hierarchy` enables the generic hierarchy stage through the
Doom-side adapter `doom.hierarchy` (`0e8702c` adapter/tests, `c4cc21d`
preregistration + shard/aggregate/latency runner, `dc51df4` report duration
fix, `ad6d6dd` boundary-excluded latency re-measure; artifacts `ee3f22a`). All Doom mapping/config/diagnostics remain under
`demos/doom`; engine code is unchanged and default sensorimotor runs stay
default-off. The fixed hierarchy config is engine defaults plus
`:min-basin-size 1` (Doom's adapter-grounded state map has at most three phase
states), TM apical width 16 for goal-block SDRs, and one persistent runtime
per scenario/seed with episode-reset continuation across all 60 episodes
(unlike rfn's fresh runtime per episode; frozen v5 controls also learn across
episodes within a seed). Same scenarios/seeds/episodes as frozen v5 controls
(raw simulator reward; paired seed bootstrap reference). Artifacts:
`demos/doom/results/hierarchy/` (`report.md`, `summary.edn`,
`diagnostics.edn`, `episodes.jsonl`, `latency.edn`, `protocol.edn`,
`provenance.edn`, `shards/`).

| Scenario | Arm mean reward | Frozen v5 best control | Diff vs strongest [95% CI] | Reached/300 (arm vs best) |
|---|---:|---:|---|---:|
| basic | -212.13 | scripted 57.03 | -269.15 [-313.42, -231.81] | 106 vs 287 |
| health_gathering | 358.04 | linear-q 516.27 | -158.23 [-213.19, -107.31] | 44 vs 194 |
| defend_the_center | -0.98 | linear-q 5.87 | -6.86 [-7.19, -6.55] | 0 vs 251 |

Honest result: the untuned opt-in hierarchy arm does not match any frozen v5
control/baseline (trails all controls on all three scenarios; health vs random
CI upper bound just crosses zero). Learning diagnostics report basic
`peaked-declining`/capacity `pressure`/`reduce-or-regularize`, defend
`plateaued`/`pressure`/`increase-capacity`, health `improving`/`pressure`/
`increase-capacity`. No tuning, default or adoption change is claimed.

Hierarchy diagnostics (pooled over 300 episodes/scenario, plus per-episode
and final per-seed state in `diagnostics.edn`/`episodes.jsonl`):

- Emergent structure: maximum level count 2 (level 0 + one relational level)
  in all scenarios; level 1 emerged in 1/5 basic seeds (seed 2) because the
  other basic seeds stayed entirely in one grounded `:combat` phase state
  (single-state partitioner graph), and in 5/5 health and defend seeds,
  always with 2 basins and 4 relational options (2 stay + 2 reach). Basic
  relational-step fraction 0.159, health 0.991, defend 0.973; spawns 1/5/5,
  splits/merges 0, consolidations evaluated 230/528/330. Level-2+ step
  fraction 0 everywhere: level-1 basin graphs had diameter within the level
  horizon, so spawn criteria rejected level-2 candidates (`:diameter-within-horizon`
  37/528/322, plus `:no-relational-level` 193 basic, `:flat` 376 and
  `:no-sustained-residual` 243 health, `:no-sustained-residual` 145 and
  `:insufficient-evidence` 66/142/37, `:low-timescale-separation` 375 health,
  `:no-spectral-gap` 5/1). Active-option-kind fractions (basic/health/defend):
  stay 0.155/0.980/0.693, reach 0.0004/0.0018/0.266; selected option events
  reach/stay 1/60, 10/652, 446/414.
- Interrupts, relabels, failures: interrupts 2/15/314 (causes timeout 1/10/140,
  shock 1/5/174; mean elapsed 8.50/8.33/26.33), relabels 0/0/0 (no
  unexpected-basin exits produced relabel events; reach options ended in
  timeout/shock interrupts or stayed), failures 2.00/14.72/225.16, damage
  0.00 all scenarios. Observed option terminations 0/347/251 with mean
  duration 0.00/66.95/35.21 and max 0/151/93.
- Sojourn/duration/precision: relational sojourn n/mean/max
  2316/34.64/73 basic, 33313/33.28/158 health, 20431/20.92/92 defend; final
  Gamma-Poisson duration posterior nodes 0.4/4.0/4.0, mean predictive duration
  1.05/22.20/12.83, max upper bound 13/92/55. Top-down precision raw/effective/
  gate and positive-effective fraction: basic 0.017/0.000/0.000/0.000, health
  0.311/0.146/0.433/0.554, defend 0.294/0.111/0.349/0.403; attenuation means
  (total-drive/floor/urgency/surprise) basic 0.764/0/0.001/0, health
  0.497/0/1.067/0, defend 1.091/0/1.260/0; relational EFE confidence margin/
  efe-confidence/planning-uncertainty basic 0.273/0.107/0.961, health
  1.673/0.314/0.611, defend 1.604/0.302/0.621.
- Habitual confidence/selectivity: confidence/selectivity/top-gap/agreement
  basic 0.160/0.274/0.077/0.113, health 0.160/0.815/0.743/0.832, defend
  0.160/0.253/0.066/0.385; planning-mode and EFE fallback/runtime aggregates
  are in `diagnostics.edn` (fallback rates 0.002/0.000/0.000).

Latency probe (defend seed 1, persistent runtime, 200 runtime steps excluding
fresh-episode boundary steps): runtime step mean 8.76 ms / median 8.23 ms /
p99 23.52 ms; 3 episode-boundary steps mean 37.11 ms / median 9.38 ms / p99
9.38 ms; runtime init 243.6 ms (informational, load-sensitive). No tuning or
adoption is claimed; accepted v5/v5-post-remediation/tuning-r1/rfn and parked
S1b-2 artifacts are untouched. Limits: phase-grounded state map is coarse
(single-state basic runs cannot partition), persistent-runtime protocol
differs from rfn, and the hierarchy stage adds overhead relative to rfn;
further tuning/adoption requires a new reviewed amendment.

Reproduction: re-running `doom.hierarchy-eval aggregate` from a clean archive
of commit `ee3f22a` on the committed shards reproduced `summary.edn`,
`diagnostics.edn`, `protocol.edn`, `provenance.edn`, `episodes.jsonl` and
`report.md` byte-identically (SHA-256 `e4c39ee1...`, `cda3b23f...`,
`9ae3aff3...`, `cbeff57d...`, `0dc29a23...`, `efd3a19b...`).
All 15 committed shards (3 scenarios x 5 seeds) were also re-run from the
clean archive with `doom.hierarchy-eval shard` and matched their committed
EDN files byte-identically (shards contain no timing fields; the latency probe
is informational and not part of shard determinism).

## Post-review-6 Doom learning evaluation (learning-r2, separate protocol, 2026-12-20)

Separate from official v5, tuning-r1, rfn and hierarchy. Pre-registered in
`demos/doom/LEARNING-R2-PREREGISTRATION.md` before the controlled run, with a
pre-publication amendment (commit `98eebba`) fixing telemetry collection
bugs found in an internal first run: per-episode TM activity is now
accumulated over non-terminal steps instead of snapshotted after terminal
soft reset, per-step goal-block peak/mean levels and SDR bits accompany final
registry counts, and runtime aggregate counts normalize by episode steps; the
internal run was discarded and all 30 shards/artifacts regenerated. Same
protocol inputs/thresholds/arms/configs; no defaults or accepted artifacts
changed; adoption out of scope (`:adopted? false`). Artifacts under
`demos/doom/results/learning-r2/`: `summary.edn`, `diagnostics.edn`,
`protocol.edn`, `provenance.edn`, `episodes.jsonl`, `latency.edn`,
`report.md`, 30 per-shard files under `shards/`.

Two matched persistent-runtime arms (one runtime per scenario/seed across 60
episodes, terminal soft reset): `sensorimotor-flat` (no hierarchy stage, no
goal blocks, apical width 0) and `sensorimotor-hierarchy` (fixed hierarchy
config from `HIERARCHY-PREREGISTRATION.md`, apical width 16), identical
otherwise and to the rfn Doom mapping. Same scenarios/seeds/episodes as v5
(`basic`, `health_gathering`, `defend_the_center`; seeds 1-5; 60 episodes;
12-episode blocks). Raw simulator reward.

| Scenario | Arm | Mean reward | Reached/300 | Frozen v5 best control | Diff vs strongest [95% CI] |
|---|---|---:|---:|---|---:|
| basic | flat | -212.13 | 106 | scripted 57.03 | -269.15 [-313.42, -231.81] |
| basic | hierarchy | -212.13 | 106 | scripted 57.03 | -269.15 [-313.42, -231.81] |
| health_gathering | flat | 349.69 | 42 | linear-q 516.27 | -166.57 [-234.11, -99.04] |
| health_gathering | hierarchy | 353.37 | 40 | linear-q 516.27 | -162.89 [-213.19, -121.31] |
| defend_the_center | flat | -0.967 | 0 | linear-q 5.873 | -6.84 [-7.13, -6.55] |
| defend_the_center | hierarchy | -0.980 | 0 | linear-q 5.873 | -6.85 [-7.16, -6.56] |

Matched paired hierarchy - flat comparison (paired seeds): basic `0.000`
[CI 0.000, 0.000] (identical outcomes); defend `-0.013` [-0.037, 0.007];
health `+3.68` [-44.23, 55.87]. Honest answer: the post-review-6 runtime does
not learn to play Doom to the frozen adoption standard; all arms trail every
frozen control/baseline including random on health (flat diff -46.93
[-86.17, -7.71]; hierarchy -43.25 [-80.75, -5.76]), hierarchy broadly does
not help (basic identical, defend slightly negative, health CI includes
zero), and persistent-runtime
flat learning also didn't beat the earlier fresh-runtime rfn arm on
health/defend (rfn health 430.55, defend 0.310). No tuning/default/adoption
claim.

Learning and runtime diagnostics (`diagnostics.edn`): progress/capacity/
recommendations are basic `peaked-declining`/`pressure`/`reduce-or-regularize`
(both arms), defend `improving`/`pressure`/`increase-capacity` (both; the
tiny `-0.98`-scale rise is near-death reward noise), health flat
`plateaued`/`headroom`/`change-representation-or-learning-params` and
hierarchy `plateaued`/`pressure`/`increase-capacity`. 12-episode block means
are flat or noisy-declining (basic `-196.7/-213.3/-204.9/-191.7/-254.1` both;
defend `-1.0..-0.9` 0 reached every block; health flat
`350.9/352.0/340.1/347.1/358.4`, hierarchy `354.1/365.5/365.3/337.5/344.4`).
Per-step TM activity means: prediction accuracy 0.799 basic, 0.982 defend,
0.978 health flat (hierarchy 0.982/0.977) and burst rate 0.201/0.0176/0.0223
(hierarchy 0.201/0.0179/0.0231); TM used fraction 0.254/0.255/0.510. TM
sequence prediction is strong, and capacity reports TM headroom at baseline
size while SP reports `pressure` from its 16-column mix (always-active/unused
columns). Decision diagnostics: 100% `:deliberative` planning mode in every
scenario/arm (planning uncertainty ~0.55-0.63 above threshold 0.35), skill
proposal present on 100% of steps, EFE fallback ~0.002/0.0002/0.0002, habitual
selection weight fixed 0.160; group action distributions are near-random on
basic, almost never fire on defend (fire-on fraction 0.0085 flat / 0.0023
hierarchy -> 0 kills over 300 episodes), and health mostly turns still/moves
forward without a learning trend.

Hierarchy diagnostics (hierarchy arm): level 1 emerged in 1/5 basic seeds
(others single-state `:combat` grounding) and 5/5 health/defend seeds, always
2 basins/4 options (2 stay + 2 reach); max levels 2; level-2+ step fraction 0
everywhere (spawn rejection reasons mostly `diameter-within-horizon`
37/322/521 plus `no-relational-level` 193 basic, `flat` 348 /
`low-timescale-separation` 347 / `no-sustained-residual` 230 health,
`no-sustained-residual` 86 defend, `insufficient-evidence` 14/40/72).
Interrupts 2/268/15 (shock 1/178/5, timeout 1/90/10), relabels 0, failures
1.55/170.38/12.61, damage 0. Top-down precision raw/effective/gate/
positive-fraction: basic 0.093/0.000/0.000/0.000 (gate zeroes hierarchy
influence on basic, explaining identical flat outcomes), defend
0.560/0.140/0.225/0.279, health 0.622/0.280/0.427/0.549; confidence margin /
efe-confidence / planning-uncertainty basic 1.781/0.599/0.593, defend
1.651/0.581/0.632, health 1.916/0.634/0.553; habitual confidence/selectivity/
agreement basic 0.160/0.274/0.113, defend 0.160/0.290/0.558, health
0.160/0.835/0.862. Goal blocks: step-mean levels / SDR bits / peak levels /
peak SDR bits basic 0.19/0.78/0.20/4, defend 0.97/3.89/0.98/4, health
0.99/3.96/1.00/4 (goal-level-step fractions 0.158/0.973/0.991; final
registry active IDs 0.39/3.92/3.97; final state SDRs cleared by terminal
reset, hence step tracking). Latency probe (defend seed 1, 200 steps
excluding fresh-episode boundaries, informational/load-sensitive): flat
runtime step mean 8.31 ms / median 8.01 ms / p99 9.50 ms, init 268 ms,
3 boundary steps mean 36.8 ms; hierarchy mean 8.47 ms / median 8.22 ms / p99
9.74 ms, init 234 ms, boundary mean 12.0 ms.

Reproduction: re-running `doom.learning-eval aggregate` from the clean
archive of commit `98eebba` over the committed shards reproduced
`summary.edn`, `diagnostics.edn`, `protocol.edn`, `provenance.edn`,
`episodes.jsonl` and `report.md` byte-identically (SHA-256
`cb450c0f...`, `90127767...`, `dd2ea1ef...`, `a3fff1ae...`, `3146f8a9...`,
`d4710c1d...`); all 30 shards re-ran byte-identically from the clean archive
(`shards/` contain no timing fields; latency is informational and varies).

## Pre-registered Doom model-size sweep (model-size-sweep, separate protocol, 2026-12-20)

Separate from official v5, tuning-r1, rfn, hierarchy and learning-r2.
Pre-registered in `demos/doom/MODEL-SIZE-SWEEP-PREREGISTRATION.md` at commit
`a9a0086` before runs; artifacts under `demos/doom/results/model-size-sweep/`
(screening) and `demos/doom/results/model-size-sweep/validation/` (held-out
seeds 4-5). No defaults/adoption/accepted artifacts changed
(`:adopted? false`). Four bounded model-size variants on the Doom-side model
profile plumbing (engine remains domain-generic): `small` grid [1 1]/4/2,
16 columns x1 cell, SP activation 0.25; `medium` learning-r2 baseline grid
[2 2]/4/2, 16x1, 0.25; `large` grid [4 4]/4/2, 32x1, 0.25; `xlarge` grid
[4 4]/8/2, 64 columns x2 cells (descriptor HTM width 128), 0.1875. Screening:
seeds 1-3 x24 episodes x3 scenarios x flat/hierarchy arms = 1,728 episodes;
frozen reference read-only; paired bootstrap seed 20261217.

Screening pooled means (reached /72 per arm/scenario):

| Variant | Arm | basic | health_gathering | defend_the_center |
|---|---|---:|---:|---:|
| small | flat | -204.49 (25) | 352.28 (10) | -0.986 (0) |
| small | hierarchy | -204.49 (25) | 347.33 (10) | -0.958 (0) |
| medium | flat | -204.49 (25) | 352.28 (10) | -0.986 (0) |
| medium | hierarchy | -204.49 (25) | 347.33 (10) | -0.986 (0) |
| large | flat | -203.44 (25) | 361.61 (10) | -1.000 (0) |
| large | hierarchy | -203.44 (25) | 396.00 (18) | -0.986 (0) |
| xlarge | flat | -164.74 (32) | 375.44 (12) | -0.972 (0) |
| xlarge | hierarchy | -165.01 (32) | 377.78 (15) | -1.000 (0) |

Pre-registered ranking score (mean standardized paired-seed delta vs medium
across scenarios/arms): `xlarge` 0.1535 > `large` 0.0828 > `small` 0.0393;
`xlarge` and `medium` were promoted to held-out seeds 4-5 x60 episodes
validation (1,440 episodes). Screening diagnostics all reported `plateaued`
progress; TM prediction accuracy means ~0.76-0.80 basic / 0.98 health/defend
with burst ~0.20 basic / 0.02 health-defend and TM headroom; SP/TM capacity
flags mixed (xlarge basic/large etc. `sp-over-capacity? false`). Screening
latency (defend seed 1, 200 steps, informational/load-sensitive): flat
mean ~7.65-8.89 ms (p99 7.91-9.62 ms), hierarchy ~8.04-10.34 ms (p99
9.39-17.79 ms), runtime init ~220-233 ms.

Held-out validation pooled means and paired xlarge - medium deltas (paired
seeds 4-5, 120 episodes/arm/scenario):

| Scenario | Arm | medium mean (reached) | xlarge mean (reached) | diff [95% CI] |
|---|---|---:|---:|---:|
| basic | flat | -192.175 (52) | -191.842 (52) | +0.333 [0.000, 0.667] |
| basic | hierarchy | -192.175 (52) | -191.842 (52) | +0.333 [0.000, 0.667] |
| health_gathering | flat | 343.10 (15) | 286.13 (0) | -56.97 [-115.00, 1.07] |
| health_gathering | hierarchy | 380.97 (23) | 401.67 (30) | +20.70 [15.33, 26.07] |
| defend_the_center | flat | -0.983 (0) | -0.950 (0) | +0.033 [0.000, 0.067] |
| defend_the_center | hierarchy | -0.992 (0) | -1.000 (0) | -0.008 [-0.017, 0.000] |

Honest result: there is no model-size sweet spot that learns Doom. `small`
and `medium` are nearly indistinguishable; larger sizes gave a modest
screening lift on basic/health, but held-out validation reduced the basic
effect to near-noise, left defend at 0/120 reached and zero kills, made
health worse for flat (-57) while improving hierarchy (+21, still far below
frozen linear-Q 516.27). No variant/scale beats frozen v5 controls on any
scenario; capacity scaling is secondary to the policy/proposal problems
documented in `docs/DOOM-LEARNING-DIAGNOSIS.md`. No tuning/adoption/default
change is claimed.

Reproduction: from the clean archive of commit `a9a0086`,
`jolt -M:sweep aggregate` over the committed shards reproduced
screening and validation `summary.edn`, `diagnostics.edn`, `protocol.edn`,
`provenance.edn`, `episodes.jsonl` and `report.md` byte-identically; all 72
screening and 24 validation shards were also re-run from that clean archive
and matched committed EDN shards byte-identically (timing/latency fields are
informational and vary).

## Diagnosis round 1: proposal-weight fix (diagnosis-r1, separate protocol, 2026-12-20)

Separate from v5, tuning-r1, rfn, hierarchy, learning-r2 and model-size-sweep;
diagnosis in `docs/DOOM-LEARNING-DIAGNOSIS.md`, pre-registered in
`demos/doom/DIAGNOSIS-R1-PREREGISTRATION.md` at commit `f591822` (amended at
`3d897a9` before any held-out validation was observed to validate both
non-medium candidates because the standardized ranking was dominated by
defend's small SD). Artifacts under `demos/doom/results/diagnosis-r1/`
(screening) and `results/diagnosis-r1/validation/` (held-out seeds 4-5).
Engine code remains domain-generic and defaults/accepted artifacts are
unchanged (`:adopted? false`). The tested fix is Doom-side runtime config
only (using the existing model-profile `:combine` weights): baseline
`medium` (learning-r2 flat config), `noskill` (same EFE/habitual/arbiter
weights `{:efe 0.7 :habitual 0.2 :arbiter 0.1 :skill 0.0}` deliberative and
`{:efe 0.2 :habitual 0.5 :arbiter 0.3 :skill 0.0}` fast; skill proposal
weight zero), and `habit-major` (both phases use the fast mixture with skill
weight zero). Flat arm; screening seeds 1-3 x24 episodes x3 scenarios = 648
episodes; validation seeds 4-5 x60 episodes x3 scenarios x3 variants =
1,080 episodes; paired bootstrap seed 20261217; frozen v5 read-only.

Screening pooled means (reached/72):

| Variant (flat) | basic | health_gathering | defend_the_center |
|---|---:|---:|---:|
| medium (baseline) | -204.49 (25) | 352.28 (10) | -0.986 (0) |
| noskill | -3.90 (46) | 376.28 (18) | 5.792 (63) |
| habit-major | -37.25 (41) | 313.11 (6) | 6.403 (62) |

Screening paired vs medium: `noskill` basic +200.58 [168.13, 260.50],
defend +6.78 [5.21, 8.79], health +24.00 [-59.17, 133.83]; `habit-major`
basic +167.24 [116.00, 219.29], defend +7.39 [6.54, 8.29], health -39.17
[-72.33, 22.83]. Screening diagnostics: medium `plateaued` all scenarios;
`noskill` `improving` on all three (recommendations continue/increase);
`habit-major` `improving` basic/defend but `peaked-declining` health;
defend fire-on fraction rises from 0.008 (medium) to 0.742 (noskill) and
0.713 (habit-major) while TM prediction accuracy stays ~0.77-0.99; skill
proposal is still computed (rate 1.0) but carries zero weight.

Held-out validation pooled means (reached/120) and paired deltas vs medium
(paired seeds 4-5):

| Variant (flat) | basic | health_gathering | defend_the_center |
|---|---:|---:|---:|
| medium | -192.175 (52) | 343.10 (15) | -0.983 (0) |
| noskill | -0.875 (77) | 403.70 (31) | 7.267 (116) |
| habit-major | 14.325 (81) | 328.33 (14) | 6.217 (105) |

Held-out deltas vs medium: `noskill` basic +191.30 [168.55, 214.05],
defend +8.25 [8.02, 8.48], health +60.60 [19.07, 102.13] — positive on all
three scenarios with non-overlapping CIs; `habit-major` basic +206.50
[180.60, 232.40], defend +7.20 [5.85, 8.55], health -14.77 [-75.73, 46.20].
Against frozen v5 controls, `noskill` held-out defend 7.267 exceeds every
frozen v5 control (strongest linear-Q 5.873), basic -0.875 beats
linear-Q -72.08/random -142.70 but trails scripted 57.03/agent 17.72, and
health 403.70 beats random 396.63 but trails linear-Q 516.27/agent 466.65/
scripted 457.64. Latency (defend seed 1, 200 steps, informational):
medium 8.08 ms mean / 9.12 p99, noskill 7.88/8.22 ms, habit-major 7.91/8.83
ms; init ~221-231 ms.

Honest answer: removing the deterministic short-term skill proposal's
~0.20 weight (which locked the policy onto non-firing actions) is a large,
reproducible diagnosis-driven improvement on all three held-out scenarios
(`noskill` positive on basic/defend/health; `habit-major` trades health for
slightly better basic). It does not yet match the strongest frozen control
on basic/health, and no default/adoption change is made here; `noskill`
weights (or skill confidence smoothing) are recommended for joint review
and further tuning (Section 6 of the diagnosis). Artifacts were reproduced
byte-identically from clean archives: aggregate outputs for both screening
and validation matched; all 27 screening + 18 validation shards re-ran
byte-identically (timing/latency informational, varies).

## Post-review-6 Doom evaluation verification summary

Clean-archive verification at source `baaf575` with refreshed quality
baseline `c28552ba...`: engine **848 tests / 203,186 assertions**, bench
**42 / 2,832**, Doom unit **105 / 3,933**, Doom full+sidecar **115 / 3,975**,
quality selftest **15 / 76**, quality gate PASS zero deltas, C0 PASS 20/20
with C0 `summary.edn`/`rows.edn`/`calibration.edn` byte-identical. All 171
evaluation shards across learning-r2 (30), model-size sweep (72 screening +
24 validation) and diagnosis-r1 (27 screening + 18 validation) re-ran
byte-identically from their clean archives; aggregate artifacts matched
byte-identically. Engine `src/holon` was unchanged since review-6; accepted
v5/v5-post-remediation/tuning-r1/rfn/hierarchy artifacts and parked S1b-2
files are untouched. No defaults or adoption changed (`:adopted? false`).


## Active-inference SP/scope smoke evaluation (2026-12-21)

The generic capability, episodic, consolidation, and cross-domain gates passed
before this adapter evaluation. The protocol and independent output directories
are in `demos/doom/ACTIVE-INFERENCE-PREREGISTRATION.md`. Grounding uses
SP/scope context with deferred next-state closure rather than the adapter's old
`:explore`/`:combat`/`:retreat` phase IDs.

Two episodes were run for each seed `1`, `2`, and `3`, with seeds `2` and `3`
held out. Values below are raw simulator reward. The small protocol is a smoke
check and does not establish Doom competence.

| Arm | Seed 1 mean | Seed 2 mean | Seed 3 mean | Overall mean | Reached |
|---|---:|---:|---:|---:|---:|
| Structured `basic` | -55.5 | -377.5 | -151.0 | -194.667 | 2/6 |
| Pixel-only `basic_pixels` | -55.5 | -380.0 | -153.5 | -196.333 | 2/6 |

The structured seed-1 learning curve was `68.0` then `-179.0` raw reward.
Both arms have high variance and negative means. Structured results are below
the committed random reference (`-142.697`), linear-Q reference (`-72.080`),
frozen agent reference (`17.717`), and scripted reference (`57.027`). Those
references used a larger, different evaluation protocol, so their paired
confidence intervals are not evidence of statistical significance for this
smoke run. Pixel-only has no compatible frozen, random, linear-Q, or scripted
reference in `results/effectiveness-v5`; the summary explicitly contains nil
reference comparisons.

Artifacts:

- `demos/doom/results/active-inference-r1/structured/`
- `demos/doom/results/active-inference-r1/pixel-only/`

No seeds, rewards, model sizes, or acceptance gates were changed after seeing
these results. A larger confirmatory evaluation needs a new preregistration.
