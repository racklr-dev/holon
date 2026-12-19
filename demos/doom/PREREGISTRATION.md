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
| `basic` | `fnv1a32-5b25066f` | turn {left,still,right}, fire {off,on} | 75 | mean episode reward >= 0.0 |
| `health_gathering` | `fnv1a32-e3db6126` | turn {left,still,right}, move {still,forward} | 160 | mean episode reward >= 450.0 |
| `defend_the_center` | `fnv1a32-42f1f773` | turn {left,still,right}, fire {off,on} | 160 | mean episode reward >= 2.0 |
| `basic_pixels` (D4) | `fnv1a32-f5a3d495` | turn {left,still,right}, fire {off,on} | 75 | mean episode reward >= 0.0 |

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

## Post-audit amendment #2: restore shaped-only learning reward on basic/basic_pixels (2026-12-18)

After amendment #1's raw+shaping rerun, a reviewer diagnostic on the
`aabffbf` code (fixes retained; 5 paired seeds x 12 episodes, same seeds)
isolated a reward/critic interaction on `basic`:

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
fire-on probability starts at 0.5 and collapses to ~0.0-0.12 within 3-20
steps on seeds 1/2/4 before any kill; shaped-only keeps fire-on ~0.5-0.9 and
kills in 5-16 steps on all seeds. The shared-normalizer dilution hypothesis is
refuted (no-adapt is slightly worse than default), and simple centering does
not rescue it (mean lags early; the +100 kill spike poisons the mean
afterwards). Longer episodes are a consequence, not a cause.

Directive applied with tests first (scenario tests assert `:shaped-only`,
zero wandering env reward, event-shaping kill reward, raw reward retained in
`:env-info/:raw-reward`, and raw episode reward/threshold):

- `basic` and `basic_pixels` are restored to `:reward-mode :shaped-only`:
  needs + event shaping is the internal learning reward, while the raw
  simulator reward stays the reported metric and per-episode threshold. The
  scenario files are byte-identical to the original pre-registration
  (hashes back to `fnv1a32-5b25066f` and `fnv1a32-f5a3d495`); amendment #1
  item 5 is superseded for these two scenarios. No tuning was done.
- Official basic/D4 artifacts (trials for random/scripted/linear-Q/agent,
  ablations, D4, traces, attention) are rerun under shaped-only; health and
  defend are unchanged (their raw rewards are not constant-negative).
- Raw+shaping results are retained as a diagnostic only, under
  `demos/doom/results/diagnostic-raw-shaping/` and in the diagnostic
  subsection of `docs/DOOM-RESULTS.md`; needs-only is reported as an ablation
  only and is not selected.
- Engine code is not changed here; the generic actor-critic limitation and a
  separately pre-registered follow-up candidate are noted in
  `docs/AGENT-RESULTS.md`.

## Phase 8 pixel encoder A/B (pre-registered 2026-12-18)

Scope: Doom `basic_pixels` pixel-conv front-end A/B only. Engine `src/holon`
stays untouched; all changes are adapter/demo code. No tuning: every value
below is fixed before any arm run. Pre-registered before tests, encoders, or
runs. The brief's named kernel list had seven entries but specified eight
maps/classes and eight E3 kernels; to freeze an exact 8-class layout we add
one fixed hand-designed eighth kernel `:dog-large` (center minus 5x5
surround). Exact weights, output shape (valid 5x5 stride-2 on 40x30 = 18x13),
pooling, band indexing, targets and E3/E4 definitions are fixed below so
there is no implementation-time choice. Any correction requires an amendment
before any run.

Arms (all on `basic_pixels` family, identical agent hyperparameters,
seeds `1,2,3,4,5` x 12 episodes, max-steps 75, frame-skip 4; policies
`agent` and `linear-q`; `random` is encoder-independent and also run for
each arm as a consistency baseline):

- **E1 control**: committed 8x6 tile-saliency encoder (`basic_pixels`,
  hash `fnv1a32-f5a3d495`, unchanged).
- **E2 conv front-end**: `basic_pixels_conv` (`fnv1a32-84417dce`).
- **E3 random-projection control**: `basic_pixels_randproj`
  (`fnv1a32-9f8b9132`).
- **E4 no-spatial-pooling ablation** (`basic_pixels_nopool`,
  `fnv1a32-a1f87448`): run ONLY if E2 passes all five adoption gates.

New scenario files are byte-copies of `basic_pixels.edn` with only these
changes: id, `:pixels-grid [40 30]`, and `:pixel-encoder` = `:conv` /
`:randproj` / `:nopool` respectively. `basic_pixels.edn` and structured
scenarios are not edited. Scenario hashes are FNV-1a32 of the exact file text
(verified against existing files), recorded in `demos/doom/scenarios/`.

### Sidecar grid and exact conv encoder

- Sidecar option `pixels_grid: [40 30]` (rows, cols) emitted by the adapter
  when the scenario has `:pixels-grid [40 30]` and `:pixels-only true`.
  The payload gains `"grid"`: 1200 ints, row-major 40x30 mean-pooled GRAY8
  (160x120 -> 40x30, 4x4 block means rounded like tiles). Tiles remain
  emitted for compatibility. Terminal payloads carry the last grid.
- Intensities normalized to [0,1] by `max(0,min(255,v))/255.0`.
- All convs: 5x5 valid, stride 2, weight-shared across positions, output
  shape 18 rows x 13 cols; patch for output cell (i,j) is grid rows
  `2i..2i+4`, cols `2j..2j+4` (row 39 / col 29 unused by valid conv).
- Fixed kernels (5x5 row-major, offsets 0..4; class order fixed):
  0 `:dog-small`: center (2,2)=+1, eight cells in the 3x3 ring=-1/8, rest 0.
  1 `:dog-medium`: inner 3x3 (rows 1..3, cols 1..3)=+1/9, outer 5x5 ring
    (16 cells)=-1/16.
  2 `:dog-large`: center (2,2)=+1, all other 24 cells=-1/24.
  3 `:edge-h`: rows 0..1=+0.1, rows 3..4=-0.1, row 2=0.
  4 `:edge-v`: cols 0..1=+0.1, cols 3..4=-0.1, col 2=0.
  5 `:edge-d1`: r<c +0.1, r>c -0.1, r=c 0.
  6 `:edge-d2`: r+c<4 +0.1, r+c>4 -0.1, r+c=4 0.
  7 `:motion`: inner 3x3 ones (rows/cols 1..3), outer 0, applied to
    `|grid_t - grid_{t-1}|`; zero map when no previous grid (reset).
- Responses: kernels 0..6 use absolute response `|sum k*grid|`; motion is
  nonnegative sum of `|diff|`. Every map is then normalized per frame by
  dividing by that map's max value (zero map if max <= 0).
- Pooling: 3 horizontal sectors by `min(2, floor(3*c/13))` = left, center,
  right; 4 vertical bands indexed bottom-up band `b = 3 - min(3,
  floor(4*r/18))`, so top->bottom rows are far(b=3), mid(b=2), mid(b=1),
  near(b=0). Bucket value = max over cells in (sector, band).
- Items: per kernel, 12 pooled buckets (sector 0..2, band 0..3), keep
  normalized bucket value >= 0.25; sort descending value then sector asc
  then band asc; take top 2. No global top-k truncation (up to 16 items).
- Pixel code: 12 sorted distinct bits inside the existing 256-bit item block:
  class index ci 0..7 -> bits `ci*4 .. ci*4+3` (0..31); sector s 0..2 ->
  bits `32+s*4 .. +3` (32..43); band b 0..3 -> bits `44+b*4 .. +3`
  (44..59). Items overlap by class/sector/band attributes. Item key
  `:conv-<class>-s<sector>-b<band>`, category `:conv`, salience = normalized
  bucket value, novelty 1.0.
- Targets from pixels (raw, pre-normalization maps): `enemy-bearing` =
  saliency-weighted centroid column of `(raw dog-medium + raw motion)` over
  the 18x13 map, cell column center normalized `2*(c+0.5)/13 - 1` in
  [-1,1]; if total weight <= 0 bearing = 0.0. `threat` = 1 iff max raw
  dog-medium >= 0.30 else 0. `enemy-prox` = `1 - b/3` of the strongest
  normalized pooled bucket (global max bucket; tie-break: highest raw bucket
  value, then class index, sector asc, band asc; 0.0 if all maps zero).
  Integration into `classify/observe` for pixel conv modes: scalars
  `:threat` <- 0/1, `:enemy-prox` <- prox, `:aim-error` <- |bearing| when
  threat=1 else 0; existing kill-delta threat drop still applies; targets
  `:enemy-bearing` <- bearing when final threat positive else nil,
  `:enemy-sector` from scenario sector-threshold 0.15, `:enemy-distance`
  from strongest band (0 near, 1/2 mid, 3 far), `:enemy-count` <- final
  threat; health/ammo scalars stay from vars as today. Feature width stays
  627; agent hyperparameters unchanged.
- E3 randproj: 8 seeded Gaussian 5x5 kernels, seed 20261218, classes
  `:rp-0`..`:rp-7` in indices 0..7. Generation fixed: `holon.rng/make-rng
  20261218`; for kernel ci=0..7, entries row-major 0..24: for each entry draw
  `u1 = rng/next-double!`, `u2 = rng/next-double!`, weight =
  `sqrt(-2*ln(max(1e-12,u1))) * cos(2*pi*u2)` (two draws per entry, 400
  draws total). Identical conv/abs response/per-map normalization/pooling/
  threshold/top-2/code layout, same bearing/threat formula structure using
  raw `rp-1` as slot-1 analogue and raw `rp-7` as slot-7 analogue in
  `(raw rp-1 + raw rp-7)`, `threat = max raw rp-1 >= 0.30`, and the same
  strongest-bucket prox. Measured active item count / active code bits on
  recorded frames must be within +/-10% of E2 (report measured).
- E4 nopool (conditional): E2 kernels, no spatial pooling. Per kernel pick
  top-2 exact cells of the normalized 18x13 map with value >= 0.25 (sort
  value desc, row asc, col asc). Item code: class bits `ci*4..+3` (0..31)
  plus 8-bit binary cell index `idx = r*13+c` at bits `60+k` for each set bit
  k of idx (0..7); key `:nopool-<class>-r<r>-c<c>`, category `:conv`,
  salience normalized cell value, novelty 1.0. Targets use the same slot-1 +
  slot-7 raw formulas and strongest exact cell mapped to band
  `3 - min(3,floor(4*r/18))` so prox = 1 - band/3. Runs only if E2 passes
  all gates.

### Tests first (written and observed failing before implementation)

- Synthetic grid tests: bright blob at known position -> expected
  sector/band items and bearing sign; moving blob -> motion kernel fires;
  uniform grid -> no items (and threat 0/prox 0); threshold/top-q rule
  (per kernel <=2 buckets, >=0.25); pixel code 12 bits and overlap-by-
  attribute; E4 cell-code layout.
- Weight-sharing test: translated 5x5 pattern produces the same kernel
  response at translated output positions (up to pooling bucket).
- Determinism: repeated encoder calls identical; E3 kernel generation
  deterministic; E3 sparsity/active counts within +/-10% of E2 on recorded
  frames.
- Sidecar grid fixture test: record 40x30 frames into
  `fixtures/pixels_grid_states.jsonl` (copy also under results fixtures),
  assert 1200-int grid shape, tiles still 48 ints, decode values.
- Scenario hashes: E1 unchanged `fnv1a32-f5a3d495`; E2
  `fnv1a32-84417dce`; E3 `fnv1a32-9f8b9132`; E4 `fnv1a32-a1f87448`;
  structured scenario hashes unchanged (`fnv1a32-5b25066f`,
  `fnv1a32-e3db6126`, `fnv1a32-42f1f773`).
- Feature width 627 unchanged for all encoders.
- Structured scenarios bit-identical: golden observations/features on
  committed structured fixtures + hashes unchanged; no code path change when
  `:pixels-only` is false.
- Integration latency budget test at full width on `basic_pixels_conv`
  agent, frame-skip 4, using the 40x30 grid (sidecar JSON+decode reported
  separately).

### Metrics, gates and reporting

All episode rewards are raw simulator reward from `:info/:raw-reward`;
`reached?` uses scenario threshold raw >= 0.0. Pooled mean over seeds 1-5 x
12 episodes per arm/policy. Paired-seed bootstrap: 5 seed clusters, paired
per-seed mean raw-reward differences, 10,000 resamples, seed 20261217,
percentile 95% CI (2.5/97.5 quantile as previous rounds). Report intervals
for every arm contrast (for agent and linear-q: pairwise E2-E1, E3-E1,
E2-E3, plus E4 contrasts if run, and each arm/policy vs random; random is
encoder-independent and also verified identical across encoders).

Gates (all required to adopt E2 as the D4 encoder):
1. E2 agent pooled raw mean >= -100.0 AND reached >= 27/60 AND paired-seed
   bootstrap E2 - E1 agent lower bound > 0 AND E2 - random lower bound > 0.
2. E2 agent beats E3 agent with paired-seed CI excluding 0 in the improving
   direction (lower bound > 0). If E2 ~ E3 (CI includes 0), report
   "width not structure" (valid finding, no adoption of E2 specifically).
3. Latency on `basic_pixels_conv` agent, 1200 requested decisions, seed 1,
   frame-skip 4, full 627 width with 40x30 grid, quiet host: end-to-end
   median <= 2.0 ms AND p99 <= 5.0 ms; sidecar JSON+decode reported
   separately in latency.txt (plus E1/E3/E4-if-run latency for context).
4. Reruns reproduce rows exactly: rerun every executed arm/policy
   (agent/linear-q/random) on seeds 1-5 x 12 episodes; every episode row
   must match the first run exactly (JSONL rows; no differing fields).
5. Structured scenarios bit-identical: no code path change when
   `:pixels-only` is false; structured hashes and structured fixture golden
   observations/features identical; existing structured tests pass.

E4 runs only if E2 passes all gates; otherwise E4 is skipped and reported.
If E2 is adopted: PREREG amendment + full D4 official rerun under the new
scenario hash. If E2 fails any gate, D4 stays on tiles and the result is
reported as negative. Runner: `doom.phase8`; artifacts under
`demos/doom/results/phase8-pixel-encoder/` (trials jsonl per encoder/policy,
`summary.edn`, `latency.txt`, fixtures) and results narrative in
`docs/PHASE8-RESULTS.md`.

### Phase 8 reporting amendment (before any arm run)

Reporting-only addition; no mechanism, gate, threshold or value changes.
Per arm and policy (agent/linear-q, plus random consistency), report:
(a) threat rate = fraction of decisions with final threat=1;
(b) aim-error / |enemy-bearing| distribution: fraction of decisions with a
    non-nil bearing, mean, median, p10, p90, min and max of |bearing|;
(c) active item count and active code bits per decision (mean/min/max;
    active item count = number of items in the observation, active code bits
    = sum of bit cardinalities of those item codes, before attention focus).
Risk note (frozen choices, not changes): per-map max normalization guarantees
items on every non-uniform frame, and the raw 0.30 DoG-medium / rp-1 threat
threshold may saturate threat=1 on textured frames, while the motion-based
bearing centroid is biased toward 0 when the view scrolls; these reported
rates are needed to interpret a negative E2 result (encoder uninformative vs
agent unable to use it) and do not alter any gate.

## Doom effectiveness round v2: long-horizon benchmark + health_gathering diagnosis (pre-registered 2026-12-18)

Status: pre-registered before implementing any new mechanism option or running
any v2 arm. Official scenario files and the 12-episode reference protocol are
unchanged. No tuning of the 12-episode configuration is performed or claimed;
v2 is a new evaluation with equal-budget curves and baselines.

### V2-A: long-horizon benchmark

- Scenarios: official `basic`, `health_gathering`, `defend_the_center`
  (shaped-only hashes unchanged: `fnv1a32-5b25066f`,
  `fnv1a32-e3db6126`, `fnv1a32-42f1f773`); max-steps/frame-skip/action
  groups/thresholds/needs/agent hyperparameters unchanged.
- Seeds 1-5, **60 episodes per seed for every policy** (`agent`, `linear-q`,
  `scripted`, `random`), paired seeds across policies. No seed/episode dropped.
  The 12-episode protocol remains the short-horizon reference.
- Report per scenario/policy: pooled mean raw episode reward, SD, mean steps,
  reached count/300, per-seed means/reached, and 12-episode block curves
  (`0-11,12-23,24-35,36-47,48-59`); paired-seed bootstrap contrasts (10,000
  resamples, seed 20261217) between agent and each baseline at 60 episodes.

### V2-B: health_gathering diagnosis arms at the 60-episode budget

Primary scenario `health_gathering`; the same arms are also run on `basic`
and `defend_the_center` at 60 episodes for the no-regression gates. Seeds 1-5,
60 episodes/seed, official thresholds; all arms use the official scenario as
base and change only the listed opt-in values:

| arm | fixed opt-in value |
|---|---|
| `default` | official agent (control; same as V2-A agent) |
| `explore-eps0.1` | policy `:epsilon 0.1` mixed epsilon-greedy sampling (generic opt-in; probability 0.1 uniform random action per group, else existing softmax sample at tau 1.0; traces/softmax probabilities unchanged) |
| `critic-c1` | critic `:lambda 0.8` (TD(lambda) critic) |
| `critic-alpha0.01` | critic `:alpha 0.01` (5x official 0.002) |
| `critic-c1+alpha0.01` | critic `:lambda 0.8 :alpha 0.01` (paired arm) |
| `channel-norm-a5` | credit `:channel-normalize true` (independent per-channel abs-EMA normalization A5; weights unchanged) |
| `env-only` | credit `:w-drive 0.0 :w-env 1.0 :w-feedback 0.0` under shaped-only rewards |
| `tm-off` | `:tm? false` for actor and critic (no TM context block) |

Entropy bonus is not run because the exploration arm is fixed to mixed
epsilon-greedy epsilon 0.1. No other arm/value is changed.

**Outcome-independent V calibration (critic arms default, critic-c1,
critic-alpha0.01, critic-c1+alpha0.01).** At training checkpoints after
episode indices `[0,15,30,45,59]`, snapshot/freeze policy and critic weights.
From each checkpoint snapshot, run one frozen evaluation probe episode on a
fresh sidecar with fixed probe seed `(+ 500 seed)` (same probe seed for every
arm/checkpoint/seed pair; policy and critic weights frozen via zero learning
rates, same scenario/max-steps/frame-skip/attention/TM options as the arm)
and record every decision's pre-update V(s) and the realized discounted return
G_t (discount gamma 0.95) of the agent's composed learning reward for that
probe episode. Pool all probe decisions across checkpoints/seeds (all states,
no future-outcome filtering) and report bias mean(V-G), RMSE, Pearson
correlation; also report the currently-aligned subset (enemy visible and
`|enemy-bearing| <= 0.12` from the current observation) across all outcomes.
Calibration is reported, not used to condition adoption on future outcomes.

**200-episode ceiling curves.** `health_gathering` only, policies `agent`
(official default) and `linear-q`, seeds 1-5 x 200 episodes; report per-seed
pooled means and 20-episode block curves (`0-19,...,180-199`) plus last-50
mean (episodes 150-199); paired-seed bootstrap 10,000 seed 20261217.

**Adoption criteria (all required):**
1. Health efficacy at 60 episodes: arm pooled mean raw reward minus the
   strongest equal-budget baseline among `linear-q`/`scripted`/`random`
   (strongest = highest 60-episode pooled mean in V2-A) paired by seed;
   bootstrap 95% CI lower bound > 0.
2. No gated regression on `basic` and `defend_the_center` at 60 episodes: for
   each scenario, arm pooled mean >= default 60-episode pooled mean -
   max(1.0, 0.05 * |default mean|), and arm reached count >= default reached
   - 3 episodes (out of 300).
3. All arms/seeds/blocks, calibration, and failures reported; no arm/value
   tuned after v2 results; official 12-episode artifacts unchanged.

Implementation is tests-first (generic policy epsilon option default off
bit-identical); no engine default changes. Artifacts will live under
`demos/doom/results/effectiveness-v2/`.

## Doom effectiveness round v3: defend-focused agent arms + 200-episode ceilings (pre-registered 2026-12-18)

Status: pre-registered before v3 adapter tests/code or runs. Official
scenarios, official 12-episode reference, and engine/agent defaults are
unchanged. V2 accepted artifacts (`0f8e427`) remain the control/baseline
reference; no parameter is retroactively tuned on the 12-episode reference.

### V3-A 200-episode ceiling curves

Seeds 1-5, 200 episodes/seed, official configs/thresholds/max-steps/frame-skip,
20-episode block curves (`0-19,...,180-199`) and pooled mean/reached/steps/
per-seed, paired-seed bootstrap 10,000 resamples seed 20261217:

- `defend_the_center`: `agent` and `linear-q` (official configs).
- `basic`: `agent`, `linear-q`, and `scripted` reference (official configs).
- Optional health curve: `explore-eps0.1` agent on `health_gathering` for
  200 episodes, seeds 1-5, compared against the accepted v2 200-episode
  `linear-q` and `agent` curves from `0f8e427`.

### V3-B defend-focused agent arms at the 60-episode budget

All arms run on all three gated scenarios (`basic`, `health_gathering`,
`defend_the_center`), seeds 1-5 x 60 episodes, official thresholds, paired
seeds, and all arms reported. Scenario copies change only the listed adapter
option/action-group value; official scenario files are never edited. The
`default` agent and equal-budget baselines (`linear-q`, `scripted`, `random`)
are reused from accepted v2 artifacts for comparisons.

| arm | fixed adapter option/value |
|---|---|
| `policy-eta-0.01` | scenario policy `:eta 0.01` (5x official 0.002; all other policy opts unchanged) |
| `policy-tau-0.5` | scenario policy `:tau 0.5` (sharper softmax; all other opts unchanged) |
| `joint-action-group` | scenario `:action-groups` replaced by one 6-way product group of the scenario's two official groups in official order: basic/defend values (`turn x fire`) = `[[:left :off] [:left :on] [:still :off] [:still :on] [:right :off] [:right :on]]`; health values (`turn x move`) = `[[:left :still] [:left :forward] [:still :still] [:still :forward] [:right :still] [:right :forward]]`; group `:id :compound`, `:components` = official group ids in order. Adapter `actions-map` expands the selected compound value into the official component action map sent to the sidecar; one policy group/action selection means shared credit/reward update across both components (tests-first: all 6 actions map to distinct component pairs, action round-trip, one scalar update credits the chosen compound action jointly; official files/hashes unchanged). No engine change. |
| `eps-0.1-eta-0.01` | scenario policy `:epsilon 0.1 :eta 0.01` (health exploration lever + defend step-size lever; existing generic epsilon option) |

### V3-C pre-registered adoption/effectiveness rule

Strongest equal-budget baseline per scenario is fixed from accepted v2-A
60-episode pooled means: `basic` scripted (57.0267), `health_gathering`
linear-Q (516.2667), `defend_the_center` linear-Q (5.8733); paired-seed
differences use the v2 per-seed baseline means. All CIs are paired-seed
bootstrap 10,000 resamples seed 20261217.

- **Non-inferiority** on scenario S: paired bootstrap lower bound of
  (arm - strongest baseline_S) > `-delta_S` with pre-registered deltas
  `delta_basic = 15.0`, `delta_health = 15.0`, `delta_defend = 0.3`.
- **Superiority** on scenario S: paired bootstrap lower bound > 0.
- **Absolute effectiveness floors** (all three required):
  - basic: pooled mean reward >= 0.0 AND reached >= 240/300 episodes (80%);
  - defend_the_center: pooled mean reward >= 4.0 (no reached floor);
  - health_gathering: pooled mean reward >= 500.0 AND reached >= 180/300 (60%).
- An arm is **adopted** iff either:
  - Branch A: non-inferiority on all three gated scenarios AND all three
    absolute floors met; or
  - Branch B: superiority on at least one gated scenario AND
    non-inferiority (no regression) on all three gated scenarios (floors
    still reported, not required for this branch), matching the
    pre-registered superiority alternative.
- If multiple arms pass, select the passing arm with highest health pooled
  mean, tie highest defend pooled mean, tie lexicographic arm name. Report
  all arms, controls, per-seed and block curves, and failures; if no arm
  passes, root-cause again; do not relax gates post hoc.

If an arm is adopted, the mechanism is committed as the new Doom default
via a PREREGISTRATION amendment, official 12-episode and long-horizon
artifacts are rerun under it, and before/after are recorded in
`docs/DOOM-RESULTS.md`. Artifacts: `demos/doom/results/effectiveness-v3/`.

## Doom effectiveness round v4: defend collapse diagnosis + tau annealing + Q-actor (pre-registered 2026-12-18)

Status: pre-registered before v4 engine options/tests/code or runs. Official
scenarios, official 12-episode reference, and engine/agent defaults remain
unchanged when options are off. V2/V3 accepted artifacts are the controls and
baselines; strongest equal-budget baseline per scenario remains fixed from
v2-A: basic scripted 57.0267, health linear-Q 516.2667, defend linear-Q
5.8733.

### V4-A passive diagnosis of defend_the_center agent seed-3 200-episode collapse

Run official `defend_the_center` agent, seed 3, 200 episodes (max-steps 160,
frame-skip 4) with per-episode action counts and per-decision policy
probabilities / entropy (natural log over both official action groups, summed
or averaged over groups; report both mean group entropy and per-group action
marginals). Compare episode rewards/reached/action counts to the accepted v3
200-episode shard (`curve-defend_the_center-agent-3.edn`; must reproduce
60/60-style deterministic episodes) and report collapse onset, dominant
actions, entropy trajectory, and phase/need/feature diagnostics for the
collapse episodes. If the diagnosis identifies a code/design bug, add a
regression test and fix it before evaluating v4 arms (and note the fix as an
amendment before rerunning any arm); otherwise report passive findings.
Artifacts: `demos/doom/results/effectiveness-v4/diagnose-seed3/`.

### V4-B generic opt-in engine options (tests-first; off bit-identical)

1. **Policy tau schedule** (`holon.agent.policy` opt-in):
   `:tau-schedule {:start 1.0 :end 0.4 :decisions 6000}` linear annealing in
   decision count. For 1-based policy decision n:
   `tau(n) = max(end, start - (start-end) * min(1, (n-1)/decisions))`; first
   decision uses start; after `decisions` decisions uses end. No schedule key
   = existing fixed `:tau` path bit-identical. `probabilities`, `act!` and
   loop diagnostics use the scheduled tau. Tests cover exact tau sequence,
   default bit-identity, probability/sampling response.
2. **Q-actor option** (`holon.agent` policy opt-in, generic, reusing the
   fixed full Q(lambda) learning rule): `:policy {:q-actor true ...}` uses
   per-group linear Q weights over the same sparse features with dense
   eligibility traces and full Q(lambda) update, Q targets from the composed
   learning reward (credit output) so needs/event shaping/credit still apply,
   epsilon-greedy argmax action selection (ties lowest action index), epsilon
   decay per decision, traces cleared at episode boundaries. Generic options
   read from the policy map when `:q-actor true`: `:eta 0.01`,
   `:lambda 0.8`, `:gamma 0.95`, `:epsilon 0.1`, `:epsilon-min 0.02`,
   `:epsilon-decay 0.9995`, `:rng-seed 17` (same values as the frozen linear-Q
   baseline); defaults if omitted are the same fixed values. Tests: Q actor
   update/action sequence equals the Doom linear-Q baseline on a toy with
   equivalent settings (weights, traces, actions, epsilon schedule); epsilon
   mixing; trace decay/reset; composed-reward credit; default (q-actor off)
   bit-identical.

### V4-C arms (60-episode budget, all three gated scenarios, seeds 1-5)

Scenario copies only; official files untouched. All arms run on basic,
health_gathering, defend_the_center at 60 episodes x 5 seeds (all reported;
controls/default/baselines reused from accepted v2 artifacts):

| arm | fixed adapter policy/action option |
|---|---|
| `tau-anneal` | scenario policy `:tau-schedule {:start 1.0 :end 0.4 :decisions 6000}` |
| `tau-anneal+joint` | tau schedule above + single 6-way compound action group (joint adapter group as v3) |
| `tau-anneal+eps0.1` | tau schedule above + policy `:epsilon 0.1` |
| `q-actor` | scenario policy `:q-actor true :eta 0.01 :lambda 0.8 :gamma 0.95 :epsilon 0.1 :epsilon-min 0.02 :epsilon-decay 0.9995 :rng-seed 17` with official action groups |
| `q-actor+joint` | Q-actor policy above + single 6-way compound action group (joint adapter group as v3) |

### V4-D evaluation and adoption rule

Same pre-registered adoption rule as v3, no gate relaxation:
- Strongest equal-budget baseline per scenario fixed from v2-A as above,
  paired-seed bootstrap 10,000 resamples seed 20261217; deltas
  `delta_basic=15.0`, `delta_health=15.0`, `delta_defend=0.3`.
- Non-inferiority: CI lower bound (arm - strongest baseline) > -delta on every
  scenario. Superiority: CI lower bound > 0 on >=1 scenario.
- Absolute floors: basic mean >= 0 and reached >= 240/300; defend mean >=4.0;
  health mean >=500 and reached >=180/300.
- Adopt iff Branch A (NI all + floors all) or Branch B (SUP any + NI all);
  if multiple, highest health mean, tie defend mean, tie lexicographic arm;
  report all arms/controls/failures; if none pass root-cause again.
- 200-episode curves: for any adopted arm (full official rerun of 12-episode
  and long-horizon artifacts required) and, if none adopted, the v4 arm with
  highest 60-episode defend mean (tie health mean, tie lex arm) for
  defend_the_center 200 episodes seeds 1-5 (20-episode blocks), compared to
  accepted v3 200-ep curves (agent 4.48, linear-Q 7.27). If an arm is adopted,
  commit mechanism as new Doom default via PREREGISTRATION amendment and
  record before/after in DOOM-RESULTS.md.

Artifacts: `demos/doom/results/effectiveness-v4/`.

## Doom effectiveness round v5: Bayesian arbiter over modular needs/env Q modules (pre-registered 2026-12-18)

Status: frozen pre-registration before any v5 code or run. Adapter-side only
(Doom demo); uses generic opt-in `holon.agent.arbiter`; no engine default
changes, no S1c dependency, no scenario/official file/config changes, official
12-episode reference unchanged. If any generic helper is added it must be
opt-in/default-off, tests-first, no domain tokens. Controls/default/linear-Q/
scripted/random are reused from accepted v2/v3/v4 artifacts; strongest
equal-budget baselines remain fixed from v2-A: basic scripted 57.0267, health
linear-Q 516.2667, defend linear-Q 5.8733.

### V5-A mechanism (adapter runner `doom.effectiveness-v5` + shared modular helpers)

- **Candidates/modules:** `:env`, then one module per scenario `:needs` id in
  scenario file order (`basic`: `:threat :aim`; `health_gathering`: `:health`;
  `defend_the_center`: `:health :ammo :aim`), then `:explore` last only in
  arm C. Candidate ids are these keywords; added to the arbiter in that order.
- **Features/Q heads:** `phi` for every module is
  `doom.agent/feature-vector` on `doom.agent/make-space` for the current
  observation (all items/scalars/events; no attention/TM/where), width
  `(:n space)` (627). Each module has its own per-group linear Q(lambda) heads
  with the same `doom.actions/make-groups` groups, zero weights/traces, same
  width. Q params per scenario `(:baseline scenario)` map: `eta=0.01`,
  `lambda=0.8`, `gamma=0.95`, `epsilon=0.1`, `epsilon-min=0.02`,
  `epsilon-decay=0.9995`.
- **Updates:** every env step all active modules update their Q heads on the
  EXECUTED action vector with their own reward channel via the full Q(lambda)
  update identical to `doom.baselines/linear-q-update` (same `next-phi` =
  empty if done? else feature-vector of next observation; `done?` = env
  done?). Clear traces of all modules at episode boundaries (`done?` or
  max-steps cap); keep weights/epsilon/steps across episodes.
- **Exploration/epsilon:** one shared exploration RNG seed `17` and exact
  `linear-q-act` schedule: at each decision increment steps and set
  `epsilon <- max(epsilon-min, epsilon*epsilon-decay)` using pre-update
  epsilon for this decision; per group draw one uniform: if `< eps` random
  action via `next-int!`, else the chosen module's greedy argmax for that
  group (ties lowest action index). A single `:env`-only module must reproduce
  `doom.baselines` linear-Q exactly (parity test: weights/traces/eps/steps/
  actions/rewards; random+greedy branches; done and cap trace resets).
- **Reward channels:** `:env` = env step learning reward `res :reward`
  (scenario reward-for: shaped-only for basic/defend, raw+shaping for health);
  need module `g` = `goals/drive(need-spec, need-values obs g) -
  goals/drive(need-spec, need-values obs2 g)`, obs = current observation,
  obs2 = post-step observation before episode reset (missing need value ->
  0.0); `:explore` = novelty: per-episode seen-item-id set initialized from
  reset-obs item ids; each step count item ids in obs2 not in seen; reward =
  `0.2 * count`; then add obs2 item ids to seen; reset seen at episode reset.
- **Arbiter context features psi (W=40, binary sorted distinct; same psi passed
  for every active candidate as `{id psi}`)** from current pre-step obs:
  0 bias always; 1 `health<30`; 2 `health<70`; 3 `ammo-frac<0.2`;
  4 `ammo-frac<0.5`; 5 `threat>0`; 6 `enemy-prox>=0.5`; 7 `aim-error>0.12`;
  8 health item visible (any `:items` value `:category :health`); 9 ammo item
  visible (`:category :ammo`); 10 enemy item visible (`:category :enemy`);
  11 phase `:combat`; 12 phase `:explore`; 13 phase `:retreat`; 14 event
  `:damage-taken`; 15 `:health-pickup`; 16 `:ammo-pickup`; 17 `:shot`;
  18 `:enemy-sighted`; 19 `:enemy-lost`; 20 `:hit`; 21 `:kill`; 22 `:death`;
  23 `health>=90`; 24 `ammo-frac>=0.8`;
  25 f1&f8; 26 f2&f8; 27 f2&f5; 28 f1&f5; 29 f5&f3; 30 f5&f7; 31 f6&f5;
  32 f6&f7; 33 f14&f2; 34 f12&f2; 35 f3&f9; 36 f10&f7; 37 f17&f5;
  38 f2&f3; 39 f23&f5. Missing scalars use defaults health 100, ammo-frac 1.0,
  threat 0, enemy-prox 0, aim-error 0.
- **Arbiter:** `make-arbiter {:feature-width 40 :prior-var 0.01 :sigma2 0.02
  :forget 0.999 :explore :thompson (or :greedy) :tau 1.0 :seed (+ seed 1000)}`;
  add candidates in module order. Per step: compute phi and psi from current
  obs; arbiter select -> chosen module; action selection uses chosen module's
  per-group greedy Q action, overridden by the shared epsilon random draw as
  above; env step; compute rewards; update all module Q heads; arbiter observe
  chosen module with psi and `y = env learning reward res :reward` (the `:env`
  module reward), even if epsilon random overrode actions; arbiter state
  persists across episodes; no traces.
- **Episode runner:** scenario copies only; sidecar env per scenario;
  `obs = env/reset-env`; per step: `shaped = res :reward`; recorded episode
  reward = `raw-reward` if present else shaped; `done?` = env done?;
  episode_end? = done? or step-in-ep >= max-steps; record existing fields
  (scenario, arm, policy/module info, seed, episode, config-hash, reward,
  steps, frames, done?, reached?, block 12/20, action-counts, feature-width)
  plus `module-counts` (chosen-module counts) for candidate arms; when episode
  ends and more episodes: reset env, clear all module traces, reset explore
  seen set to reset-obs item ids; module weights, epsilon/steps, arbiter state
  persist.
- **Control `modular-fixed`:** same modules/env+needs, same Q heads/updates/
  exploration, no arbiter; per group choose argmax of sum over active modules
  of `Q_m^g(a)` (Q-decomposition additive), ties lowest index.

### V5-B arms / evaluation / adoption / artifacts

- Candidate arms (adoption candidates):
  - A `arbiter-needs-env` (env+needs, `:thompson`)
  - B `arbiter-needs-env-greedy` (env+needs, `:greedy`)
  - C `arbiter-needs-env-explore` (env+needs+explore, `:thompson`)
- Control (reported, NOT an adoption candidate): D `modular-fixed`
  (env+needs). If D alone would satisfy adoption while no candidate arm does,
  report as a finding and root-cause rather than adopting D without review.
- All A-D run 5 seeds x 60 episodes x all three gated scenarios (300/arm/
  scenario); accepted v2/v3/v4 controls reused (default agent, linear-Q,
  scripted, random; strongest baselines fixed from accepted v2-A 60-ep pooled
  means basic scripted 57.0267, health linear-Q 516.2667, defend linear-Q
  5.8733; paired per-seed deltas use v2 per-seed baseline means).
- Adoption rule exactly v3/v4 (no gate relaxation): paired-seed bootstrap
  10,000 resamples seed 20261217; non-inferiority on all three scenarios with
  deltas basic 15, health 15, defend 0.3; superiority CI lo > 0 on >=1
  scenario; absolute floors basic mean >= 0 and reached >= 240/300, defend
  mean >= 4.0, health mean >= 500 and reached >= 180/300; adopt iff (NI all +
  floors all) or (SUP any + NI all); if multiple passing candidates, highest
  health mean, tie defend mean, tie lexicographic arm name; report all
  arms/controls/failures/per-seed/blocks; if none pass root-cause again.
- If an arm is adopted: PREREGISTRATION amendment + full official 12-episode
  and long-horizon rerun under it before/after in `docs/DOOM-RESULTS.md`. If
  none adopted: 200-episode `defend_the_center` curve for the best candidate
  arm among A-C (highest 60-episode defend pooled mean, tie health mean, tie
  lexicographic arm), seeds 1-5, 200 episodes, 20-episode blocks, compared to
  accepted v3 curves (agent 4.48/770, linear-Q 7.27/909, tau-anneal 5.31/945).
- **Artifacts:** `demos/doom/results/effectiveness-v5/` summary.edn +
  per-arm/scenario/seed shards (60-ep) + curve shards; runner command
  documented; `docs/DOOM-RESULTS.md` v5 section with all tables, CIs, gates,
  module-choice diagnostics, latency median/p99 per decision reported.
  Deterministic same-seed rerun numeric equality expected (timing/latency
  fields excluded). Latency pre-registration: for each arm A-D on
  `defend_the_center` seed 1 frame-skip 4, collect 400 non-reset decisions
  across episodes, timing (a) end-to-end per decision (V5 pre + env step + V5
  post/update) and (b) V5 agent-side compute (pre feature/psi/arbiter/action
  selection + post rewards/Q updates/arbiter observe, excluding env step);
  report mean/median/p99 ms per arm. Latency timing is excluded from
  same-seed numeric-artifact equality checks.

### V5-C tests first (before implementation)

Failing tests must be committed before implementation covering: single
`:env`-module parity with `doom.baselines` linear-Q exact on deterministic
sequence (weights/traces/eps/steps/actions/rewards; random+greedy branches;
done and cap trace resets); psi feature table all 40 indices/boundaries/
conjunctions/bias/sorted-distinct/W40; reward channels (per-need drive
reductions, env reward, explore novelty count/reset); module runner wiring
(module order, all modules update on executed action with own rewards, arbiter
chosen proposal, arbiter observe y=env reward and psi, epsilon schedule,
episode reset clearing traces/seen only, fixed sum control, determinism);
adoption/gate logic synthetic pass/fail/tie-break (reuse v3 rule exact);
official scenario config hashes unchanged; default/off bit-identical; engine
generic/no domain tokens; suites green.
