# Doom demo results (Phase 6)

Adapter and experiment code live in `demos/doom/`; the engine under
`src/holon` stays generic (the only engine change is passing the env `:info`
map and action probabilities through `holon.agent.loop/step!`). Pre-registered
thresholds and hyperparameters are in `demos/doom/PREREGISTRATION.md` (commit
`d89722f`, before the official runs). Official logs are under
`demos/doom/results/` with scenario config hashes:

- `basic`: `fnv1a32-5b25066f`
- `health_gathering`: `fnv1a32-e3db6126`
- `defend_the_center`: `fnv1a32-42f1f773`
- `basic_pixels` (D4): `fnv1a32-f5a3d495`

Setup: ViZDoom 1.3.3 (Python 3.11), 160x120 GRAY8 headless rendering, paired
seeds 1-5, 12 training episodes per seed, frame-skip 4. Reported rewards are
always the raw simulator episode reward, including for the agent.

## Stages and harness

- **D0 harness**: `demos/doom/sidecar/doom_env.py` line-delimited JSON
  sidecar; sync PLAYER mode for training, ASYNC_PLAYER mode for realtime
  smoke; seeded episode starts use `seed + 1000003 * episode_index` so
  episode spawns vary within a run and are paired across policies.
  Observation protocol: labels/objects/game variables/optional 8x6 tile grid.
  Action groups: turn, move, fire, strafe, use mapped to ViZDoom buttons.
  Episode termination carries the last seen labels/objects/tiles so a timeout
  or death is never misread as the room going empty (this fixed a false
  enemy-lost/drive-drop bug on terminal steps). Sidecar shutdown sends a
  `close` command (and handles SIGTERM/SIGINT) so ViZDoom's native child
  exits cleanly; this was fixed after long batch runs leaked orphaned
  `vizdoom` processes when the Python parent was killed directly.
- **D1 in-Jolt toys**: engine agent toy suite (T1-T8, all green in
  `docs/AGENT-RESULTS.md`; T8 shows TM context separating cue-dependent
  situations at 1.0 accuracy) covers delayed credit, goal switching,
  attention, teacher feedback and TM context. Doom adapter tests add a
  mid-episode checkpoint round-trip on the toy env, reward sign checks on
  recorded states, and the full-width decision latency budget.
- **D2 basic** structured observations: items from labels/objects, scalar
  channels, events, needs (threat + aim) and event shaping; agent learns
  turn-and-shoot (see below).
- **D3 health_gathering / defend_the_center**: survival/pickup and
  survival/ammo/aim goals over longer horizons.
- **D4 basic_pixels**: labels and objects off; 160x120 GRAY8 frame
  downsampled to 8x6 tiles, tile center-surround/motion/edge saliency with
  goal-weighted top-6 attended tiles encoded as item SDRs.

## Features and classification

Feature space width is 627 bits: item SDR block 256 (class x sector x
distance, 12-bit overlapping codes; pixel mode uses 8-bit tile-class x
position codes), scalar blocks (health 12, ammo 10, threat 8, enemy
proximity 7, enemy bearing 22, health bearing 12, ammo bearing 12), event
and phase bits 32, temporal-memory context 256. The Doom entity table is
data-driven (demon/enemy types with danger weights, medikits/health bonuses,
armor, ammo, weapons, projectiles, effects, self) with pattern fallbacks.

Classification is checked offline on recorded sidecar states in
`demos/doom/fixtures/` (basic 6 states, defend 8, health 5, pixel 4):

- entity categories, sector from relative bearing (threshold 0.15), distance
  buckets (15/8 at 160x120), overlap of item SDR codes;
- scalar channels (health, ammo fraction, threat count, enemy proximity,
  aim error) and needs;
- events from deltas: hit/kill/damage dealt, damage taken, health/ammo
  pickup, shot, enemy sighted/lost, episode start, death;
- recorded basic reset -> kill sequence (kill event, threat 1 -> 0, no false
  sighting on the carried terminal frame); recorded defend kill with both
  kill delta and label disappearance (no double subtraction); pixel tiles on
  recorded frames.

All recorded-state expectations pass (0 mismatches across the 23 fixture
states); during development two classification bugs were found and fixed via
these checks: the sidecar seed was consumed by `init` (making episode 0
differ from later resets), and terminal states with empty labels fabricated
an enemy-lost drive drop/re-sighting; both have regression assertions.

Limitations: multiple entities of the same class/sector/distance collapse to
one item id (multiplicity is lost in item codes); labels are screen-space
bboxes, not ground-truth 3D positions; occlusion/depth are not modelled; the
aim/supply drives are adapter heuristics over classified geometry.

## Official results (raw episode reward, 5 paired seeds x 12 episodes)

Pre-registered per-episode thresholds: basic >= 0.0, health_gathering >=
450.0, defend_the_center >= 2.0. `reached` counts episodes meeting the
threshold. `mean` is pooled over 60 episodes; `sd` is the per-episode sample
standard deviation (n-1). `doom.run/summarize-episodes` emits population SD
(n), so its `summary.edn` values are slightly smaller (e.g. basic agent 158.78
vs 160.12 here; D4 agent 209.50 vs 211.27).

| Scenario | Policy | Mean reward | SD | Mean steps | Reached |
|---|---|---:|---:|---:|---:|
| basic | random | -143.80 | 182.75 | 42.5 | 17/60 |
| basic | scripted | 57.95 | 44.17 | 8.6 | 59/60 |
| basic | linear-Q | -201.60 | 171.69 | 54.7 | 13/60 |
| basic | agent | -58.75 | 160.12 | 29.9 | 33/60 |
| health_gathering | random | 370.67 | 95.82 | 116.0 | 7/60 |
| health_gathering | scripted | 453.20 | 95.56 | 134.1 | 19/60 |
| health_gathering | linear-Q | 551.87 | 140.47 | 145.5 | 44/60 |
| health_gathering | agent | 451.80 | 151.26 | 129.2 | 26/60 |
| defend_the_center | random | 0.78 | 1.06 | 90.7 | 13/60 |
| defend_the_center | scripted | 1.00 | 1.28 | 81.1 | 19/60 |
| defend_the_center | linear-Q | 3.50 | 2.57 | 115.3 | 46/60 |
| defend_the_center | agent | 2.33 | 1.48 | 108.0 | 43/60 |

Per-seed means (seeds 1-5):

| Scenario | Policy | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 |
|---|---|---:|---:|---:|---:|---:|
| basic | random | -123.7 | -88.8 | -71.5 | -224.4 | -210.7 |
| basic | scripted | 60.2 | 61.8 | 47.5 | 57.0 | 63.3 |
| basic | linear-Q | -312.1 | -103.4 | -211.1 | -216.2 | -165.2 |
| basic | agent | -40.4 | -85.6 | -0.9 | -170.1 | 3.2 |
| health_gathering | random | 353.3 | 380.3 | 364.0 | 361.7 | 394.0 |
| health_gathering | scripted | 425.7 | 463.7 | 474.3 | 479.7 | 422.7 |
| health_gathering | linear-Q | 618.3 | 626.3 | 569.7 | 415.7 | 529.3 |
| health_gathering | agent | 496.7 | 321.3 | 453.0 | 591.0 | 397.0 |
| defend_the_center | random | 0.7 | 1.2 | 0.5 | 0.6 | 0.9 |
| defend_the_center | scripted | 1.8 | 0.9 | 0.5 | 1.0 | 0.8 |
| defend_the_center | linear-Q | 2.7 | 3.0 | 5.7 | 1.9 | 4.2 |
| defend_the_center | agent | 1.5 | 2.3 | 2.8 | 3.0 | 2.1 |

Episode learning curves (mean raw reward across 5 seeds, episodes 0-11):

- basic agent: `[50, -98, -312, -55, -238, -42, -55, -45, 39, 14, 36, 1]`
  (volatile: learns to kill, then occasionally collapses for an episode);
  scripted `[65, 57, 61, 65, 57, 11, 65, 68, 57, 61, 72, 57]`; linear-Q
  `[-164, -243, -260, -216, -241, -286, -227, -116, -218, -133, -117, -199]`.
- health_gathering agent: `[484, 484, 446, 406, 426, 536, 406, 426, 588, 400, 432, 387]`
  (no clear upward trend; linear-Q rises to 640 survival
  `[348, 484, 446, 498, 588, 640, 594, 569, 640, 640, 588, 588]`).
- defend_the_center agent: `[1, 3, 2, 1, 2, 3, 3, 2, 2, 3, 3, 3]`
  (rises from ~1 to ~3 kills/episode and stays); linear-Q rises to ~5;
  scripted stays ~1.

Frames-to-threshold per seed (cumulative frames `steps * 4` through the
first episode meeting the scenario threshold; `never` if none):

| Scenario | Policy | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 |
|---|---|---:|---:|---:|---:|---:|
| basic | random | 328 | 12 | 492 | 2092 | 1276 |
| basic | scripted | 20 | 48 | 20 | 36 | 20 |
| basic | linear-Q | never | 16 | 2728 | 2064 | 28 |
| basic | agent | 20 | 20 | 48 | 56 | 64 |
| health_gathering | random | 3456 | 3232 | 4160 | 1024 | 1024 |
| health_gathering | scripted | 1056 | 2112 | 1600 | 1088 | 1600 |
| health_gathering | linear-Q | 1120 | 576 | 992 | 2752 | 2272 |
| health_gathering | agent | 2368 | never | 640 | 640 | 640 |
| defend_the_center | random | 896 | 1568 | 1468 | 724 | 712 |
| defend_the_center | scripted | 480 | 408 | 392 | 608 | 332 |
| defend_the_center | linear-Q | 444 | 1316 | 436 | 1272 | 976 |
| defend_the_center | agent | 2660 | 712 | 804 | 460 | 796 |

Action distributions (fraction per group action; for basic/defend group 0 =
turn {left,still,right}, group 1 = fire {off,on}; for health group 1 = move
{still,forward}):

| Scenario | Policy | turn L/S/R | fire off/on or move still/fwd |
|---|---|---|---|
| basic | random | 34.4 / 32.8 / 32.8% | 48.4 / 51.6% |
| basic | scripted | 25.8 / 58.3 / 15.9% | 0.0 / 100.0% |
| basic | linear-Q | 64.4 / 21.1 / 14.5% | 75.3 / 24.7% |
| basic | agent | 29.3 / 30.1 / 40.6% | 57.5 / 42.5% |
| health_gathering | random | 33.3 / 33.5 / 33.1% | 48.8 / 51.2% |
| health_gathering | scripted | 8.4 / 85.8 / 5.8% | 73.6 / 26.4% |
| health_gathering | linear-Q | 40.3 / 27.5 / 32.3% | 29.7 / 70.3% |
| health_gathering | agent | 21.0 / 31.4 / 47.7% | 41.3 / 58.7% |
| defend_the_center | random | 34.0 / 33.9 / 32.1% | 48.5 / 51.5% |
| defend_the_center | scripted | 3.5 / 94.5 / 2.0% | 83.3 / 16.7% |
| defend_the_center | linear-Q | 39.9 / 33.0 / 27.0% | 47.0 / 53.0% |
| defend_the_center | agent | 45.8 / 17.9 / 36.3% | 28.4 / 71.6% |

### Reading the results

- **basic**: the agent reaches the threshold in 33/60 episodes vs 17/60
  random and 13/60 linear-Q, and all five seeds reach a positive-reward
  episode within 64 frames. It is below the scripted bot (59/60), and the
  learning curve is unstable: a single late kill can credit a random
  trajectory and collapse the next episode. This is an honest positive
  learning signal, not a solved task. Linear-Q on sparse kill-only reward
  without needs is weaker.
- **health_gathering**: the agent (451.8) matches the scripted bot (453.2)
  and beats random (370.7), but linear-Q (551.9) is clearly better; the
  threshold >= 450 is met in 26/60 agent episodes vs 44/60 linear-Q and 7/60
  random. Average reward is flat across episodes; the agent mostly survives
  by moving forward rather than reliably seeking pickups.
- **defend_the_center**: the agent (2.33 mean, 43/60 reached) beats random
  (0.78, 13/60) and scripted (1.00, 19/60), and the curve climbs from ~1 to
  ~3 kills/episode; tuned linear-Q (3.50, 46/60) remains stronger.
- The generic needs/event-shaping/credit pipeline is doing real work in all
  three scenarios; the sparse online actor-critic is sensitive to delayed
  kill credit and hyperparameters (reported here truthfully).

### Reward decomposition and traces

`demos/doom/results/traces.jsonl` contains 1,537 agent trace rows (every 10
decisions, all scenarios/seeds, with config hash, action probabilities,
drives, phase, present items, item saliences, engine focus and adapter
selected items). Example recorded basic kill-step decomposition (from the
fixture test and trace): threat drive 4.0 + aim drive 0 at aligned kill,
plus event shaping hit 1 + kill 5 = 6; measured goal-reward +4.0, event
shaping +6.0 (total +10 before credit scaling), while turning away raises
aim drive (negative goal-reward) and killing/losing the target drops threat
to 0. Sample trace rows:

- basic seed 1 episode 2 decision 10: drives `{:threat 4.0, :aim 10.75}`,
  item `enemy-left-near`, selected `enemy-left-near`, actions `[right, fire-on]`,
  probs `[0.08,0.517,0.403]` / `[0.1,0.9]`.
- health_gathering seed 1 episode 1 decision 30: `{:health 0.512}`,
  present/selected `health-right-near`, actions `[still, forward]`, reward
  +4 raw (living reward).
- defend_the_center seed 1 episode 0 decision 20: `{:health 0.0, :ammo 0.0,
  :aim 3.5}`, present `enemy-right-mid`, actions `[right, fire-on]`.

Attention relevance evaluated from the same traces
(`demos/doom/results/attention.txt`, budget 6): 155/323/386 applicable rows
for basic/defend/health; focus-hit rate 1.000 for all three, equal to
top-K saliency-only (1.000) and exact random-subset chance (1.000), with 0
selective scored rows where present items exceed the budget. (One trace row,
health seed 1 episode 7 decision 140, has 7 present items with health drive
0.0 and is excluded because attention-eval only scores rows with a positive
target drive.) Among all scored/applicable rows the present item set fits the
budget 6, so the focus includes all of them and top-down goal bias has no
room to improve overlap; attention stays opt-in and neutral on Doom. This is
a negative signal-learning result for the attention layer in this adapter,
not evidence of goal modulation.

## Ablations (same 5 seeds x 12 episodes)

`default` = all channels and layers as in the official table above;
`attention-off` disables ECAN focus (all present item codes encoded);
`tm-off` disables the temporal-memory context block; `needs-only` keeps only
drive reduction (`w-drive 1`, `w-env 0`, `w-feedback 0`); `env-only` keeps only
the env/shaping reward channel; `teacher-only` keeps only kill feedback
(`loop/reinforce!` on kill, no drive/env reward).

| Scenario | Arm | Mean reward | SD | Mean steps | Reached | Delta vs default |
|---|---|---:|---:|---:|---:|---:|
| basic | default | -58.75 | 160.12 | 29.9 | 33/60 | 0.00 |
| basic | attention-off | -58.75 | 160.12 | 29.9 | 33/60 | 0.00 |
| basic | tm-off | -48.43 | 166.66 | 27.0 | 36/60 | +10.32 |
| basic | needs-only | -58.52 | 162.83 | 29.4 | 36/60 | +0.23 |
| basic | env-only | -145.88 | 210.38 | 40.8 | 26/60 | -87.13 |
| basic | teacher-only | -130.12 | 207.32 | 38.5 | 27/60 | -71.37 |
| health_gathering | default | 451.80 | 151.26 | 129.2 | 26/60 | 0.00 |
| health_gathering | attention-off | 447.60 | 156.80 | 127.7 | 25/60 | -4.20 |
| health_gathering | tm-off | 447.53 | 153.92 | 128.1 | 25/60 | -4.27 |
| health_gathering | needs-only | 426.87 | 139.27 | 125.5 | 22/60 | -24.93 |
| health_gathering | env-only | 441.53 | 148.67 | 127.5 | 24/60 | -10.27 |
| health_gathering | teacher-only | 375.33 | 77.02 | 118.0 | 8/60 | -76.47 |
| defend_the_center | default | 2.33 | 1.48 | 108.0 | 43/60 | 0.00 |
| defend_the_center | attention-off | 2.33 | 1.48 | 108.0 | 43/60 | 0.00 |
| defend_the_center | tm-off | 2.23 | 1.76 | 104.2 | 41/60 | -0.10 |
| defend_the_center | needs-only | 1.22 | 1.98 | 91.5 | 27/60 | -1.12 |
| defend_the_center | env-only | 1.75 | 1.67 | 101.0 | 32/60 | -0.58 |
| defend_the_center | teacher-only | 0.70 | 1.36 | 88.7 | 15/60 | -1.63 |

Reading the ablations:

- **attention on/off is neutral**: identical to default on basic and defend
  (0.00 delta), -4.2 reward on health_gathering; this matches the attention
  overlap evaluation where no scored/applicable row has more present items
  than the budget, so focused and unfocused encodings nearly coincide.
  Attention remains opt-in and is not adopted on Doom evidence.
- **TM context is mixed/neutral in Doom**: tm-off is +10.3 reward on basic,
  -4.3 on health_gathering, -0.1 on defend_the_center. The TM context block
  is kept optional in the adapter; the engine toy T8 (1.0 accuracy) shows the
  mechanism works on cued contexts, but this Doom structured task does not
  need it consistently.
- **Reward-channel ablations**: combining drive reduction + env shaping +
  feedback (default) is strongest or tied across scenarios. In defend,
  default (2.33) beats needs-only (1.22), env-only (1.75) and teacher-only
  (0.70); in basic default ties needs-only (-58.7 vs -58.5) and both beat
  env-only (-145.9) and teacher-only (-130.1); in health default (451.8)
  beats all three. Teacher feedback alone gives only a sparse kill signal
  (health_gathering has no kills, so teacher-only sits near random at 375.3);
  env shaping alone without needs learns slower in defend; needs alone learn
  basic/defend but lose the dense survival/aim shaping from env+drive mix.
  Per-seed deltas vary, so these are reported as descriptive paired
  comparisons over 5 seeds, not significance claims.

## Realtime latency and async smoke

Measured on this machine from `demos/doom` with `defend_the_center`
(`demos/doom/results/latency.txt`, 1200 requested decisions per frame-skip,
episode resets reported separately):

| Frame-skip | End-to-end median | p95 | p99 | Mean | Decisions/s | Budget (median<=2, p99<=5) |
|---:|---:|---:|---:|---:|---:|---|
| 2 | 1.297 ms | 2.621 ms | 3.450 ms | 1.468 ms | 681.1 | PASS |
| 4 | 1.613 ms | 3.011 ms | 4.300 ms | 1.769 ms | 565.1 | PASS |
| 8 | 1.798 ms | 3.641 ms | 4.768 ms | 2.004 ms | 499.1 | PASS |

Breakdown at frame-skip 4 (median / p99): sidecar round-trip + JSON decode
0.429 / 3.113 ms; classify + events 0.044 / 0.504 ms; action encode 0.004 /
0.022 ms; env-side total 0.700 / 3.247 ms; agent compute (features + TM +
attention + act + credit + critic + update) 0.746 / 1.826 ms; episode reset
(`new_episode`, excluded from decision percentiles) 3.376 / 4.896 ms.
Feature width 627; 1188 steady-state decisions after 12 resets. The full
breakdown for k=2,4,8 is in `demos/doom/results/latency.txt`. These figures
were measured on a quiet host; latency runs and the sidecar integration
latency test need a quiet host for the p99 budget (under heavy external load
the median still passes but p99 can exceed 5 ms).

Async realtime smoke (`demos/doom/results/async-smoke.txt`, basic, 40
decisions in ASYNC_PLAYER): 160 tics requested, 40 play-log decisions, 0
skipped tics (one scheduler overrun tic on the first measured decision,
delta 5 then 4), achieved 35.18 tics/s against the 35 tics/s engine rate,
elapsed 4.55 s, state live at end; play log included in the JSON file.

## D4: pixel-only basic

`basic_pixels` uses labels/objects off and only 8x6 gray tile items (top-6
goal-weighted saliency tiles, class bright/dark/motion/edge). Policies:
random (no observation use), linear-Q on the pixel features, and agent.
Pre-registered threshold >= 0.0.

| Policy | Mean reward | SD | Mean steps | Reached |
|---|---:|---:|---:|---:|
| random | -143.80 | 182.75 | 42.5 | 17/60 |
| linear-Q | -206.33 | 177.28 | 54.5 | 16/60 |
| agent | -203.08 | 211.27 | 48.8 | 19/60 |

Per-seed agent means: `[-209.4, -225.2, -162.8, -252.0, -166.0]`.
Tile items carry far less information than the structured D2 observation
(no persistent entity identity across turns, coarse 20x20-pixel tiles, no
enemy bearing); the agent does not learn to aim and shoot from pixels and is
not better than random on mean reward. D4 is a negative result relative to
D2 (agent -58.75 / 33 reached vs -203.08 / 19 reached), consistent with the
pre-registered expectation that structured observations come first.

## Memory

A Doom agent state after 20 toy steps (627-bit space, both action groups,
attention items, sparse traces 174 entries/group) serializes to 73,346 bytes
of EDN via `holon.agent.state/agent-state`; policy weights are 3,135 doubles
(~25 KB), critic 627 doubles (~5 KB), attention and sparse traces add the
rest. Attention items grow to at most the item-id vocabulary
(categories x sectors x distances, bounded); the sidecar is a separate
Python process with ViZDoom's own footprint (not included).

## Verification

- Engine suite: 273 tests / 19,113 assertions green (includes new
  env-info/probs loop assertions and the layout test keeping engine sources
  free of Doom/domain literals).
- Demo unit tests (no ViZDoom needed): 22 tests / 181 assertions green
  (`cd demos/doom && jolt -M:test`).
- Demo integration tests with `DOOM_PYTHON` set: 26 tests / 199 assertions
  green (unit + seeded pairing, scripted basic episode, async realtime smoke,
  1000-step end-to-end latency budget).
- Bench suite unaffected (2/11 green) and bnm-compat facade suite unaffected
  (11/175 green).
- Artifacts: `demos/doom/results/{trials.jsonl,summary.edn,d4.jsonl,
  d4_summary.edn,ablations.jsonl,ablations_summary.edn,traces.jsonl,
  attention.txt,latency.txt,async-smoke.txt}`.
