# Doom demo pre-registration

Registered before the official five-seed runs on 2026-12-18. Earlier smoke
runs were used to debug the sidecar, classification and reward scaling; the
thresholds, scenario files, agent hyperparameters and baselines below were
frozen (content hashes in the table) before the logged runs.

## Scenarios and thresholds

All scenarios run paired seeds `1,2,3,4,5` (same base seed per policy), 12
training episodes per seed (agent and linear-Q keep learning across episodes;
random and scripted are stateless), frame-skip 4 tics, screen 160x120 GRAY8
with headless rendering options off, synchronous PLAYER mode for training.

| Scenario | Config hash | Actions | Max steps/ep | Pre-registered episode threshold |
|---|---|---|---|---|
| `basic` | `fnv1a32-527f6b86` | turn {left,still,right}, fire {off,on} | 75 | mean episode reward >= 0.0 |
| `health_gathering` | `fnv1a32-e3db6126` | turn {left,still,right}, move {still,forward} | 160 | mean episode reward >= 450.0 |
| `defend_the_center` | `fnv1a32-42f1f773` | turn {left,still,right}, fire {off,on} | 160 | mean episode reward >= 2.0 |
| `basic_pixels` (D4) | `fnv1a32-a6d061c0` | turn {left,still,right}, fire {off,on} | 75 | mean episode reward >= 0.0 |

"Mean episode reward" in the threshold column is the threshold applied to
each individual episode's raw simulator reward (`reward` field in JSONL) to
decide `reached?`; policy summaries also report the pooled episode mean.
`basic` and `basic_pixels` use raw living cost -1/tic, kill +100, so a
threshold of 0 means a reasonably quick kill (or equivalent net positive).
`health_gathering` reward is living +1/tic and death -100, so 450 requires
surviving ~138+ steps with pickups (640 = surviving the 160-step cap).
`defend_the_center` gives +1/kill and -1/death, so 2 requires at least two
net kills in an episode. Rewards in logs are always the raw simulator reward,
including for the agent whose internal learning reward additionally includes
need drives and event shaping.

## Agent configuration

Engine layers are unchanged and opt-in. `doom.agent` builds a 627-bit sparse
feature space: item SDR block 256 (class x sector x distance, plus pixel
tile-class codes in D4), scalar blocks (health, ammo fraction, threat,
nearest-enemy proximity, enemy/health/ammo bearing), event/phase bits 32,
and a 256-cell temporal-memory context block. Attention (ECAN-style focus,
budget 6) and temporal memory are on by default.

Learning rates are scaled for ~100 active bits: policy `eta 0.002`,
`lambda 0.8`, `gamma 0.95`, `tau 1.0`; critic `alpha 0.002`, `gamma 0.95`;
credit `w-drive=w-env=w-feedback=1.0`, adaptive scale rate 0.05, floor 1.0.

Scenario reward/need setup:

- `basic`: `:reward-mode :shaped-only` with event shaping hit +1, kill +5,
  damage-taken -0.2; goals (goal-exponent 1): threat weight 4 (drive drops on
  kill) and aim weight 40 over |enemy bearing| outside tolerance 0.12.
- `health_gathering`: raw env reward; health need weight 0.0005, exponent 2,
  range [70,100], setpoint 100, no lethal floor (death penalty comes from
  the env).
- `defend_the_center`: raw env reward + event shaping hit +1, kill +5,
  damage-taken -0.2; health need weight 0.002 exp 2 range [70,100], ammo need
  weight 0.1 exp 1 range [0.2,1], aim need weight 8 tolerance 0.12.
- `basic_pixels` (D4): labels/objects off, 8x6 gray tile grid from the
  sidecar; tile saliency classes bright/dark/motion/edge, top 6 goal-weighted
  tiles encoded as item SDRs; single-enemy threat from kill count, event
  shaping as basic.

Baselines:

- `random`: uniform action per group with RNG seed `1000 + seed`.
- `scripted`: hand-weighted utility bot using the same needs/attention/item
  ids, turns toward the highest-priority goal item and fires when an enemy is
  visible; not defined for pixel-only mode.
- `linear-q`: linear Q(lambda) on the same encoded observation features
  (no goals/attention/TM context), epsilon-greedy with `eta 0.01`,
  `lambda 0.8`, `gamma 0.95`, `epsilon 0.1`, `epsilon-min 0.02`,
  `epsilon-decay 0.9995` (frozen in each scenario's `:baseline` map).

## Metrics and reporting

- Raw episode reward per episode, pooled mean +/- sd per scenario/policy,
  fraction of episodes meeting the threshold, mean steps/frames.
- Frames-to-threshold per seed: cumulative frames (`steps * frame-skip`)
  through the end of the first episode whose raw reward meets the threshold;
  reported as `never` when no episode meets it in 12 episodes.
- Action distributions from per-episode action counts.
- Drive/attention/action traces written every 10 decisions to JSONL (config
  hash, drive map, action probabilities, focused/present items, phase).
- Attention-relevance report from traces: focused category vs drive-relevant
  category, compared with top-K saliency alone and exact random-subset chance.
- Ablations on all three structured scenarios, same seeds/episodes:
  `default`, `attention-off`, `tm-off`, `needs-only` (w-drive only),
  `env-only` (w-env only), `teacher-only` (feedback only, kill signal).
- Realtime budget on `defend_the_center` at frame-skips 2, 4, 8: end-to-end
  decision median <= 2 ms and p99 <= 5 ms at the default frame-skip 4, with
  breakdown (sidecar round-trip, classify, action encode, agent compute,
  episode reset reported separately). Async realtime smoke: 40 decisions in
  ASYNC_PLAYER mode, no skipped tics (`skipped_tics == 0`), achieved tick
  rate reported.
- D4 (`basic_pixels`) is expected to be a negative/honest result: pixel tiles
  carry far less information than labels/objects; reported against D2 basic.

No seed or arm will be dropped from the report; adoption of optional layers
follows the paired-comparison rule (improvement on target with no meaningful
cost regression; neutral optional; harmful dropped).


## Post-hoc bug-fix amendment (2026-12-18)

A Phase 6 audit found seven correctness issues after the official runs.
These are bug fixes only: no tuning was performed. Paired seeds (1-5), 12
episodes/seed, per-episode thresholds (basic >= 0, health_gathering >= 450,
defend_the_center >= 2, basic_pixels >= 0), scenario needs, event-shaping
weights, policy/critic/credit learning rates, and baseline hyperparameters
are unchanged. The original official results (scenario hashes
`fnv1a32-5b25066f` for basic and `fnv1a32-f5a3d495` for basic_pixels) are
superseded by the rerun under the amended configuration.

Fixes included in the rerun:

1. Engine eligibility traces are cleared at episode boundaries
   (`holon.agent.policy/clear-traces`): on the terminal env step in
   `holon.agent.loop/step!` and on the adapter's step-cap manual reset.
2. Teacher feedback is consumed through the env step result `:feedback` in
   the same transition (summed with any pending `loop/reinforce!` valence),
   not injected post-hoc into the next episode; the adapter returns kill
   feedback from `step-env` when `:teacher?` is set.
3. Nearest health/ammo candidates are ordered by distance bucket then
   absolute bearing (shared helper with enemy ordering), not label order.
4. `doom.baselines/linear-q-update` applies the Q(lambda) update to every
   nonzero trace entry across all actions/features after decaying traces and
   adding current active features.
5. `basic` and `basic_pixels` no longer set `:reward-mode :shaped-only`; the
   agent's internal learning reward is raw simulator reward + event shaping
   (same channel as health/defend). All other scenario fields are identical.
6. Attention evaluation reports selection-diff coverage over all trace rows
   separately from positive-drive applicable rows; docs no longer claim
   blanket attention neutrality.
7. TM context SDR includes quantized target bearing buckets for enemy,
   health and ammo targets (columns 45-59, disjoint from legacy columns
   0-44; constants at 60-63); feature width remains 627 and TM cells 256.

Content hashes after the amendment:

| Scenario | New config hash | Superseded hash |
|---|---|---|
| `basic` | `fnv1a32-527f6b86` | `fnv1a32-5b25066f` |
| `health_gathering` | `fnv1a32-e3db6126` | unchanged |
| `defend_the_center` | `fnv1a32-42f1f773` | unchanged |
| `basic_pixels` (D4) | `fnv1a32-a6d061c0` | `fnv1a32-f5a3d495` |
