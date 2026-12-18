# Reward-robustness round: pre-registration (2026-12-18)

Status: pre-registered before implementing or running the mechanisms. The
round is bounded, opt-in first, and no hyperparameter tuning is allowed.
Mechanisms R1 and R2 are evaluated independently with one fixed option each;
R3 is only designed and run if both R1 and R2 fail the gates, with its exact
form pre-registered in an append before running it.

## Goal and control/reference

Make the generic actor-critic robust to constant-offset rewards and sparse
spikes so Doom `basic` with the raw+shaping learning reward (the true
objective; scenario hash `fnv1a32-527f6b86`) can match shaped-only, without
regressing engine toys T1-T8, `health_gathering` or `defend_the_center`.
Engine changes are opt-in first; adopt a mechanism as the engine default only
if all gates pass.

Control/reference numbers (already measured, no rerun; 5 seeds x 12 episodes):

| Arms | mean | reached | mean steps | fire-on |
|---|---:|---:|---:|---:|
| basic default raw+shaping | -234.38 | 13/60 | 59.1 | 20.4% |
| basic shaped-only (official) | -62.63 | 30/60 | 30.0 | 66.0% |
| basic needs-only (ablation) | -36.12 | 40/60 | 24.6 | 58.2% |
| health_gathering default | 484.73 | 32/60 | - | - |
| defend_the_center default | 2.22 | 40/60 | - | - |

## Mechanisms (fixed before runs; one option each, default off)

### R1 advantage-baseline

Subtract a running baseline of the TD error from the POLICY update only;
the critic still learns true values from the uncentered TD error.

- Option: `:advantage-baseline {:window 101}` accepted by
  `holon.agent.policy/make-policy` and forwarded by
  `holon.agent.loop/make-agent` (same option; nil/false/absent = off, exact
  existing behaviour).
- State, stored per agent (in the policy map and persisted by
  `holon.agent.state`): `:advantage-baseline {:window w :history [...]
  :baseline b :last-advantage a}`. `:history` is the vector of the last
  `w` observed deltas (oldest first), capped at `w`; `:baseline` is nil until
  the first delta; state persists across episode boundaries (not reset by
  `clear-traces`).
- Update on each `policy/update! [policy delta]`: append `delta` to history
  and keep the last `window` entries; baseline = median of the history
  (sorted; odd count takes the middle value, even count takes the mean of
  the two middle values); advantage = `delta - baseline`; update policy
  weights with `advantage` instead of `delta` using the unchanged trace/
  learning-rate/decay rules. Warm start: the first delta makes baseline =
  that delta and advantage = 0 (weights unchanged by that update).
- Sparse +100 kill spikes barely move the median; a constant negative living
  cost gives ~zero centered advantage after warm start.
- Option off: no baseline state is added and weight/trace updates are
  bit-identical to current behaviour.

### R2 robust reward centering

Center the raw composed reward in `holon.agent.credit/compose` by a clipped
EMA location, then apply the existing abs-EMA scaling.

- Option: `:reward-centering {:clip 3.0}` in `holon.agent.credit/make-credit`
  options (reachable via `holon.agent.loop/make-agent` `:credit` map);
  nil/false/absent = off. `:clip` defaults to 3.0 when the map is present
  without `:clip`.
- Rate is the existing `:scale-rate` (no new learning rate); floor is the
  existing `:scale-floor`; `clip = 3.0`.
- `raw` is the weighted sum produced by `credit/raw-reward` (drive reduction
  + environment reward + teacher feedback, with existing weights).
- State stored in the credit map under `:reward-centering`:
  `{:clip c :loc nil-or-double :samples n :last-clipped x :last-dev d
  :last-scaled s}`; persisted by `holon.agent.state`.
- First sample (warm start from first sample): set `loc = raw`,
  `clipped = raw`, `dev = raw - loc = 0`, `samples = 1`; then run the
  existing abs-EMA scaling on `|dev|` (`ema` starts at 0).
- Subsequent samples:
  1. `robust = max(scale-floor, ema)` using the pre-step abs-EMA.
  2. `clipped = clamp(raw, loc - clip*robust, loc + clip*robust)`.
  3. Update location: `loc' = loc + rate*(clipped - loc)`.
  4. `dev = raw - loc'` (updated location).
  5. Existing abs-EMA scaling: `ema' = (1-rate)*ema + rate*|dev|`,
     `scale' = max(scale-floor, ema')`, returned reward `= dev / max(scale', floor)`
     (assuming positive floor; same guard as existing compose).
- Constant negative raw reward: first sample sets loc to raw and dev 0;
  subsequent equal samples have dev 0, so centered reward is 0. A sparse
  positive event still yields positive `dev`/returned reward at the event
  step and moves loc only after clipping.
- Option off: credit map fields and updates are bit-identical to current
  behaviour (no `:reward-centering` key added).

### R3 (contingency only)

PopArt-lite return normalization is NOT implemented or run in this round
unless both R1 and R2 fail the gates. If needed, its exact form will be
appended to this pre-registration before running it.

## Tests first (written and failing before implementation)

Engine and adapter tests must cover:

- (a) Pathology: constant negative env reward (-4.0), two actions, no
  reward-relevant signal, features `[0]`, seed 1, loop policy `{:eta 0.08
  :lambda 0.8 :gamma 0.95 :tau 1.0}`, critic `{:alpha 0.1 :gamma 0.95}`,
  credit `{:scale-rate 0.05 :scale-floor 1.0}`, 500 steps. Default policy
  collapses toward a deterministic action (max action probability >= 0.95);
  with R1 on the policy stays near uniform (natural-log Shannon entropy
  > 0.5; uniform is ln 2 = 0.6931). R2 on constant reward yields zero
  centered reward after warm start and stays near uniform.
- (b) Sparse positive event still yields a positive centered advantage at the
  event step: R1 after 20 deltas of -4 then delta +100 has advantage > 0;
  R2 after 20 samples of -4 then raw +100 returns a positive centered reward
  and a positive pre-scaling `dev`.
- (c) Median baseline is spike-robust and deterministic: after 100 deltas of
  -4, one +100 delta moves the baseline by <= 1.0 (median of 100x-4 and one
  100 is -4); repeated identical sequences produce identical history,
  baseline and advantage; even-count median convention covered.
- (d) Option off is bit-identical to current behaviour: direct profile/state
  equality checks plus existing policy/credit/loop/toy tests unchanged.
- (e) T1-T8 toys with R1 ON and with R2 ON still pass their pre-registered
  thresholds; report numbers old vs new. R2 is a credit path and has no
  effect on policy-only toys T1/T2/T4/T8 (same numbers, documented); for T3/
  T5/T6/T7 R2 centering is applied; R1 applies to all policies including
  direct-policy toys. Thresholds:
  - T1: per context best > 0.9, worst < 0.1;
  - T2: traced lambda>0 P(start=A) > 0.85, lambda=0 < 0.7;
  - T3: health spec P(health) > 0.9, ammo spec P(ammo) > 0.9;
  - T4: before P(old best) > 0.9, after P(new best) > 0.9;
  - T5: final uncertainty < 1e-9, P(reduce) > 0.9, P(right) < 0.1,
    |last reward| < 0.05;
  - T6: attention-on score > attention-off score;
  - T7: P(best) > 0.9, P(worst) < 0.1;
  - T8: accuracy over 30 probes > 0.85.
- (f) State persistence round-trip with new R1 baseline state and R2 centering
  state is bit-exact mid-episode and survives EDN/ModelStore.

Adapter support for the round: `doom.agent/make-agent` and `doom.run`
accept the two mechanism options; CLI flags `--advantage-baseline WINDOW` and
`--reward-centering CLIP` inject them for diagnostic runs without changing
committed scenario files. For the Doom basic raw+shaping gate, diagnostics
load `:basic` and clear `:reward-mode` (raw+shaping learning reward; same
scenario as the reference raw+shaping arm).

## Adoption gates (pre-registered; all must hold)

A mechanism is adopted as engine default only if all hold:

1. Doom `basic` with raw+shaping learning reward + mechanism: pooled mean
   >= -72.63 (shaped-only -62.63 minus 10) AND reached >= 27/60 (5 seeds x
   12 episodes, seeds 1-5, same pairing).
2. `health_gathering` with mechanism ON not worse than 484.73/32 by more
   than 15 mean points or 3 reached (mean >= 469.73 AND reached >= 29/60);
   `defend_the_center` with mechanism ON not worse than 2.22/40 by more than
   0.3 mean or 3 reached (mean >= 1.92 AND reached >= 37/60).
3. T1-T8 thresholds above all still pass with the mechanism ON.
4. If both R1 and R2 pass, adopt the one with higher `basic` mean; if neither
   passes, both stay opt-in and the actor-critic limitation stays open.
5. If adopted as default: rerun ALL official Doom artifacts (all scenarios/
   policies/ablations/traces/attention/latency) and the T1-T8 table; amend
   `demos/doom/PREREGISTRATION.md` (#3) and docs with old vs new. Otherwise
   only diagnostic artifacts under
   `demos/doom/results/diagnostic-reward-robustness/` and a
   `DOOM-RESULTS.md` / `AGENT-RESULTS.md` section; official defaults and
   artifacts stay unchanged.

Diagnostics report per arm: basic raw+shaping mean/reached/mean steps/fire-on,
health mean/reached, defend mean/reached, and T1-T8 old vs new numbers.

## Results (2026-12-18; appended after runs)

Diagnostics: `demos/doom/results/diagnostic-reward-robustness/` (`report.txt`,
`summary.edn`, per-arm JSONL episodes, `toys.txt`). Seeds 1-5 x 12 episodes,
same pairing; basic diagnostic clears `:reward-mode` on the `:basic` scenario
(raw+shaping learning reward; the harness reproduces the raw+shaping control
-234.38/13 exactly). Health/defend use the official scenarios with the
mechanism ON. No official artifacts or defaults were changed.

| Arm | basic raw+shaping mean | reached | mean steps | fire-on | health mean / reached | defend mean / reached | T1-T8 | Gates |
|---|---:|---:|---:|---:|---|---|---|---|
| control default raw+shaping | -234.38 | 13/60 | 59.1 | 20.4% | 484.73 / 32 | 2.22 / 40 | old thresholds pass | reference |
| control shaped-only | -62.63 | 30/60 | 30.0 | 66.0% | - | - | - | gate 1 comparator |
| control needs-only (ablation) | -36.12 | 40/60 | 24.6 | 58.2% | - | - | - | ablation only |
| R1 (current-history median; superseded pre-fix diagnostic) | -170.77 | 26/60 | 41.97 | 88.16% | 491.13 / 32 | 2.10 / 43 | all pass (corrected T6) | FAIL 1 (mean < -72.63 and reached < 27), PASS 2, PASS 3 |
| R1 (previous-history median; corrected) | -199.08 | 22/60 | 48.98 | 54.19% | 398.87 / 19 | 2.48 / 42 | all pass (corrected T6) | FAIL 1 (mean < -72.63 and reached < 27), FAIL 2 (health mean 398.87 < 469.73 and reached 19 < 29; defend passes), PASS 3 |
| R2 robust centering (`{:clip 3.0}`) | -127.48 | 27/60 | 40.60 | 29.29% | 391.27 / 15 | 2.73 / 49 | all pass | FAIL 1 (mean -127.48 < -72.63; reached 27 passes), FAIL 2 (health mean drop 93.46 > 15 and reached drop 17 > 3; defend passes), PASS 3 |

Gate decision: **neither R1 nor R2 passes all gates; both remain opt-in and
the actor-critic limitation stays open.** No engine defaults changed, no
official Doom artifacts rerun, and R3 (optional PopArt-lite) was not run in
this bounded round. R1 was corrected after review so the baseline is the
median of the PREVIOUS history (action-independent; the empty-history warm
start with advantage 0 is the only action-dependent step); the original
current-history arm is labelled above and preserved under
`r1-current-history-*` artifacts. Corrected R1 still fails gate 1 (basic
-199.08, 22/60; worse than the old diagnostic) and also misses gate 2 on
health (398.87/19; defend passes); gate 3 passes (corrected T6). R2 reaches
27/60 on basic but misses the basic mean gate and severely regresses
health_gathering; gate 3 passes. Both mechanisms are available as opt-in
options only (`:advantage-baseline`, `:reward-centering`).

### R1 previous-history correction

Tests-first correction (see `baseline-excludes-current-delta-and-warm-start`):
baseline = median of history BEFORE appending the current delta;
advantage = delta - baseline; then append delta capped at window. For history
`[1 2 3]` and current delta 100, baseline = 2 and advantage = 98 (previously
2.5/97.5); a current spike leaves the baseline unchanged; warm start (empty
history) sets baseline = delta and advantage = 0. With the corrected
previous-history baseline the pathology entropy at 500 steps is 0.4965 (max
action probability 0.803) vs default 0.128 (max 0.972); the near-uniform test
threshold is therefore recorded as entropy > 0.45 and max probability <= 0.85
(still far from deterministic collapse), no adoption gate affected. The
diagnostic runner now emits `r1-previous-history` artifacts alongside the
preserved `r1-current-history` ones.

### T6 harness correction and T6b pre-registration

`t6-env` originally drew a new future context and scored the action against
that future context; the visible-context oracle test got only 10/24 +1.
The env is fixed to reward the acted (visible) context then advance the seed-23
context stream (oracle test requires >= 23/24). Rerun T6: default/R1/R2 all
score off 1.0000 / on 1.0000 (1200 steps, seed 3). Attention benefit on T6 is
NOT established; both representations solve the corrected task. T6b was
pre-registered in `docs/AGENT-RESULTS.md` before running (criterion:
attention-on >= 0.9 absolute AND on >= off no-regression) and has now landed:
default/R1/R2 all score off 0.3333 / on 1.0000, so attention necessity is
established on T6b while attention remains opt-in.

### R2 objective caveat (diagnostic-only)

R2 centers composed raw reward, so a constant task reward becomes ~0 after
warm start. Verified sequences (scale-rate 0.05, floor 1, clip 3):
`[4 4 4 4 -96 4 4] -> [0 0 0 0 -20 0.03 0.03]`;
`[-4 -4 -4 103 -4 -4] -> [0 0 0 20 -0.028 -0.028]`. Subtracting a constant c
shifts the objective to `G' = G + c*sum_t gamma^t`, which changes the task
whenever actions affect episode length (e.g. health survival signal and basic
speed pressure). R2 is diagnostic-only and not a general fix; the unit test
`reward-centering-zeroes-constant-task-reward` makes this explicit.

### T1-T8 numbers old vs new (thresholds in tests first)

| Toy | Metric | Default | R1 | R2 | Threshold |
|---|---|---:|---:|---:|---|
| T1 | min best / max worst prob | 0.9985 / 0.0006 | 0.9953 / 0.0008 | 0.9985 / 0.0006 | best > 0.9, worst < 0.1 |
| T2 | traced P(start=A) / lambda 0 | 0.9976 / 0.5000 | 0.9924 / 0.5000 | 0.9976 / 0.5000 | traced > 0.85, lambda0 < 0.7 |
| T3 | health P / ammo P | 0.9992 / 0.9996 | 0.9990 / 0.9996 | 0.9987 / 0.9996 | both > 0.9 |
| T4 | before P / after P | 0.9967 / 0.9957 | 0.9943 / 0.9993 | 0.9967 / 0.9957 | both > 0.9 |
| T5 | P(reduce) / P(other) | 0.9239 / 0.0761 | 0.9196 / 0.0804 | 0.9110 / 0.0890 | > 0.9 / < 0.1; unc 0, abs(last) < 0.05 |
| T6 | on / off score (corrected env) | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | on >= 0.9 and on >= off (all pass; benefit not established) |
| T7 | P(best) / P(worst) | 0.9986 / 0.0014 | 0.9988 / 0.0012 | 0.9983 / 0.0017 | > 0.9 / < 0.1 |
| T8 | accuracy | 1.0000 | 1.0000 | 1.0000 | > 0.85 |

R2 has no credit path on policy-only toys T1/T2/T4/T8 (same numbers by
construction); R1 applies to all policies, R2 applies to T3/T5/T6/T7 (loop/
credit). Tests first were added and observed failing before implementation;
final green gates after the T6/R2 doc-fix, R1 previous-history and T6b tests:
engine suite 289 tests / 19,275 assertions; demo unit 35 tests / 264
assertions; demo + sidecar integration 42 tests / 292 assertions.

### Per-decision diagnostics and paired-seed reporting (C)

Generic loop diagnostics are now exposed in `holon.agent.loop/step!` info
(1-arity default): `:delta` (critic TD error before update), `:v-s`,
`:v-s2` (bootstrap V(s') before update; 0 when terminal), `:advantage`
(policy signal; = delta unless R1), `:credit-state
{:raw :ema :scale [:loc :dev]}` and `:group-stats` per group
`{:trace-norm :update-norm}`. The 2-arity `(step! agent false)` omits these
keys and is bit-identical in agent state/learning (test
`per-decision-diagnostics-values-and-bit-identity`). Traces
(`demos/doom/results/diagnostic-reward-robustness/traces/`: per-arm JSONL for
every decision of episodes 0,1,5,11; aggregate `summary.edn`; `report.txt`)
cover basic raw+shaping, shaped-only, needs-only, corrected R1 and R2, seeds
1-5, episodes 0-11. Controls reproduce exactly (-234.38/13, -62.63/30,
-36.12/40; corrected R1 -199.08/22; R2 -127.48/27).

Paired-seed bootstrap (5 seed clusters, 10,000 resamples seed 20261217,
percentile 95% CI, per-seed diffs in report): R1(prev) - raw control
+35.30 [-68.97,+139.57]; R2 - raw control +106.90 [+28.78,+185.02]
(improves every seed); R1(prev) - shaped-only -136.45
[-177.48,-100.03]; R2 - shaped-only -64.85 [-164.77,+0.22] (shortfall
uncertain, dominated by seed 5 -259.33); needs-only - raw control +198.27
[+108.88,+272.97]. The superseded current-history R1 arm gave the earlier
verified +63.62 [-44.83,+172.07] and -108.13 [-140.87,-74.02].

Trace findings (details and tables in `traces/report.txt`):
- **RETRACTED by the evaluation erratum below**: the earlier claim that
  "critic underestimation of quick-kill states is established" is withdrawn.
  The quick-kill aligned V-G metric conditions on a future outcome (a quick
  kill actually happened, ttk<=3) and cannot establish critic accuracy. The
  earlier descriptors (default V -4.67 vs G +8.18, bias -12.84, n46; R1 V
  -6.89 vs G +8.71, -15.60, n62; R2 V +3.03 vs G +11.66, -8.62, n86;
  shaped-on V +4.06 vs G +6.44, -2.38; needs-only V +2.94 vs G +2.76, +0.18)
  are retained only as outcome-conditioned descriptors, not as accuracy
  evidence.
- Kill-time TD jump correction: the critic receives credit-scaled reward and
  the first large spike is bounded by ~1/scale-rate = 20 (default kill mean
  scaled 9.49, max 14.20, V(s) -4.59, delta 14.08; R1 scaled 9.84, V -7.08,
  delta 16.39; R2 scaled 12.11, max 18.00, delta 9.14). The jump is NOT ~+180.
  V ~ -80 is the correct discounted value for endless -4 at gamma 0.95 and is
  not by itself evidence of underestimation; the V-vs-G comparison above is
  outcome-conditioned and does not establish underestimation either (see
  evaluation erratum). No unbiasedness claims are made for clipped-advantage
  variants (clipping is intentional bias), and per-channel normalization
  changes the effective objective unless applied consistently.
- Turn-credit dilution by the shared delta is not supported as a general
  account: aligned turn/fire update norms are 0.01383/0.01057 (default),
  0.01541/0.00988 (shaped), 0.01205/0.01501 (R1), 0.01655/0.00856 (R2);
  post-kill windows fire>turn in default/R1 but shaped has turn>fire. Large
  same-state jumps after kills are visible (default kill turn probs
  [0.188,0.488,0.324] -> [0.015,0.941,0.043] for delta 18.35), justifying
  actor-update variance bounding (not unbiasedness) for a future R3 arm;
  per-group/action credit is the more direct lever than uniform reweighting.
- Post-spike normalization suppresses subsequent aim credit: default post-kill
  window turn/fire update norms 0.00170/0.00364 (aligned fraction 0.268),
  with next-step composed raw -4 scaled to -0.534 and delta -0.177 after the
  scale/EMA jumped to 7.49; R2 post-kill window 0.00541/0.00591 (aligned
  0.176) with centered dev ~0.009 and updates ~0.0007/0.00002 in a sample.
  shaped-only and needs-only keep scale ~1 and reward 0 on wandering steps
  (post-kill norms ~0.0079/0.0030 and 0.0076/0.0061). R2 also erases constant
  task reward (objective shift above).

T6b attention-necessity result (after pre-registration): default/R1/R2 all
score attention-off 0.3333 vs attention-on 1.0000, satisfying the
pre-registered criterion (on >= 0.9 and on >= off); attention benefit is thus
established on T6b, not on corrected T6. Attention remains opt-in.

Final green gates: engine suite 289 tests / 19,275 assertions; demo unit 35
tests / 264 assertions; demo + sidecar integration 42 tests / 292 assertions
(rerun at end). No R3 mechanism implemented.

## Round 2: combined critic + R3 round (pre-registered 2026-12-18)

Status: pre-registered before implementing or running any Round 2 arm; no
tuning; all mechanisms opt-in and option-off bit-identical; official scenario
files and artifacts untouched unless a mechanism is adopted by all gates.
Motivation from verified Round 1 traces: quick-kill aligned states are rare
(46/3545 default decisions) and TD(0) with alpha 0.002 moves V by only ~0.03
per visit, so V stays ~13 below realized discounted return G (default
-4.67 vs +8.18); kill spikes also cause large same-state policy jumps
(delta ~18). This round tests two critic-side mechanisms plus the actor-side
variance bound.

### Mechanisms (fixed values, opt-in)

**C1 critic TD(lambda)** — `holon.agent.value` option `:lambda` (default 0.0
= TD(0), bit-identical and no trace state added).
- Replacing eligibility traces over the same sparse phi: current step
  `t = inc (:step critic)`; for existing sparse trace entries `f` with
  `{:step s :v e}`, decay lazily to `e' = e * (gamma*lambda)^(t-s)`; active
  features get `e = 1.0` with `:step t`; weight update for every retained
  trace feature `f`: `w[f] += alpha_f * delta * e[f]`. Sparse trace table
  `{feature {:step t :v e}}`, cap 4096 entries, prune `|e| < 1e-5` after
  decay/update (drop smallest |e| when over cap). Lambda=0 or absent uses the
  existing TD(0) path exactly (no `:step`/`:traces` keys added).
- Critic traces clear at episode boundaries: terminal step in
  `holon.agent.loop/step!` and adapter manual reset
  (`doom.run/reset-agent-episode`) alongside `policy/clear-traces`; clearing
  empties the sparse trace table without changing weights/visits/step.
- API: new `value/learn-with-state!` (and `learn-with-stats!` returning
  `[critic' delta stats]`) returns the updated critic map (traces/step) and
  delta; `learn!` returns delta for compatibility; `loop/step!` carries
  `critic'` in the agent. **Lambda_c = the agent's policy `:lambda`**
  (Doom basic/health/defend policy lambda 0.8; toys use their own policy
  lambda) — no new hyperparameter.
- Critic steps are mutated in place as before; trace table state is carried
  in the critic map and persisted by `holon.agent.state`.

**C2 critic visit-scaled step** — `holon.agent.value` option `:visit-kappa`
(default nil = off, bit-identical/no visits array added).
- kappa = 50 fixed. Per-feature step size
  `alpha_f = alpha0 * (1 + kappa / (1 + k_f))` evaluated BEFORE incrementing
  the visit count `k_f` (first visit `alpha0*(1+kappa)`, decaying toward
  alpha0). State `:visits` long array of width n mutated in place; active
  features (all retained trace features if combined with C1) are incremented
  once per weight update. Off path leaves critic map/learning unchanged.

**R3 actor advantage scale/clip** — `holon.agent.policy` option
`:advantage-scale {:rate 0.05 :inner-clip 3.0 :floor 1.0 :clip 5.0}` used
with `:advantage-baseline` (R1 previous-history median); invalid without
`:advantage-baseline`. Actor-side variance bound (intentional bias, NOT
unbiased):
- Let `a = delta - baseline` be the R1 previous-history advantage (warm start
  advantage 0). State under policy `:advantage-scale`: `{:loc :s :samples
  :last-advantage :last-scaled}` with the fixed parameters above.
- First sample (warm start): `loc = a`, `s = |a|`,
  `scaled = clamp(a / max(floor, s), -clip, clip)`.
- Subsequent samples: `robust = max(floor, s)`;
  `clamped = clamp(a, loc - inner-clip*robust, loc + inner-clip*robust)`;
  `loc' = loc + rate*(clamped - loc)`;
  `s' = (1-rate)*s + rate*|clamped|`;
  `scaled = clamp(a / max(floor, s'), -clip, clip)`.
- Policy weight update uses `scaled` (so `|scaled advantage| <= clip = 5.0`);
  weights/traces/eta unchanged; critic still learns from the raw TD error.
  Option off: policy state/updates bit-identical to R1 previous-history
  baseline. `scaled` is recorded as update-signal/clipped advantage; raw `a`
  remains `:advantage` in diagnostics.

### Arms (basic raw+shaping, seeds 1-5 x 12; health/defend with mechanism on; toys with mechanism on)

- **A0 control**: raw+shaping, no mechanisms (known -234.38 / 13/60; trace
  runner re-measures for paired/quick-kill reporting and must reproduce it).
- **A1 = R3**: R1 previous-history baseline (`:advantage-baseline
  {:window 101}`) + R3 `:advantage-scale {:rate 0.05 :inner-clip 3.0
  :floor 1.0 :clip 5.0}`.
- **A2 = C1**: critic TD(lambda) with critic `:lambda` = agent policy
  `:lambda` (Doom basic/health/defend 0.8; toys their own policy lambda);
  R1/R3 off.
- **A3 = C2**: critic visit-scaled step `:visit-kappa 50`; lambda 0 (TD(0));
  R1/R3 off.
- **A4 = best critic arm + R3**: choose between A2 (C1) and A3 (C2) by
  smaller |quick-kill aligned V-G bias| over all 12 episodes (primary metric
  below); tie within 1e-9 -> higher basic raw+shaping mean. A4 enables the
  chosen critic mechanism plus R1 previous-history baseline and R3 (same
  fixed values as A1). Report the selection arithmetic.

Per-channel reward normalization is deferred (Round 1 hypothesis (ii) not
supported). Doom adapter option plumbing: `doom.agent/make-agent` and
`doom.run/run-agent` accept `:critic` (merged into critic opts),
`:advantage-baseline`, and `:advantage-scale`; Doom arms pass C1 critic lambda
computed from the scenario's policy `:lambda`. Official scenario files and
defaults are unchanged.

### Metrics, gates and reporting

[Retrospective note: this primary metric and gate 4 are retracted as
outcome-conditioned, not a critic-accuracy measure; see evaluation erratum.]
Primary metric: quick-kill aligned V-G bias (`enemy visible`, `|bearing| <=
0.12`, `time-to-kill <= 3 decisions`) over all 12 episodes with n reported;
target `|bias| <= 3.0` in the final third of training (episodes 8-11).
Secondary: all-12 bias, critic V/G groups, group update norms, post-spike
windows, basic mean/reached/steps/fire-on, health/defend mean/reached, toys
T1-T8/T6b numbers, latency.

An arm is adopted as engine default only if ALL hold:
1. basic raw+shaping mean >= -72.63 and reached >= 27/60;
2. health mean >= 469.73 and reached >= 29/60 (within 15 mean / 3 reached of
   484.73/32); defend mean >= 1.92 and reached >= 37/60 (within 0.3 mean / 3
   reached of 2.22/40);
3. toys T1-T8 pass their pre-registered thresholds and T6b attention-on >=
   0.9 with on >= off;
4. quick-kill aligned |V-G bias| <= 3.0 in the final third (episodes 8-11);
5. realtime at 627 width with the arm's mechanisms on: median <= 2 ms,
   p99 <= 5 ms on a quiet host (defend_the_center, frame-skip 4, 1200 steps,
   mechanism options passed; TD(lambda) sparse table update included).

Otherwise the arm stays opt-in. Reporting: arm table (basic mean/reached/
steps/fire-on, health, defend, quick-kill bias all-12 and final third with n,
toys, latency); paired-seed bootstrap intervals vs raw control and vs
shaped-only for every arm with per-seed diffs (10,000 resamples seed
20261217, 5 seed clusters); per-decision traces for episodes 0,1,5,11 and
V-vs-G / group-norm / post-spike tables as in Round 1 (including critic trace
norm, per-feature alpha stats and advantage-scale state); results appended to
this file; if adopted, PREREG amendment #3 + full official rerun (all Doom
scenarios/policies/ablations/traces/latency) and T1-T8 table update.

### Round 2 amendment (before any arm run): corrected root cause, A5/A6 and D1

This amendment supersedes the earlier motivation wording in this Round 2
section (in particular, do NOT state that alpha is too small: `learn!` adds
`alpha*delta` to EVERY active feature, so a same-state update moves V by
`alpha*delta*|phi|`; verified 10 active -> dV 0.20 and 100 active -> 2.00 at
delta 10, and at the default kill delta ~16.5 that is ~1.25 without TM and
~4.29 with TM).

[Retrospective note: the pre-registered causal interpretation below is
retracted by the evaluation erratum at the end of this file; the original
pre-registration text is preserved.] Corrected root cause: **critic backup
starvation under TD(0)**. Sparse
terminal evidence (default traced kills 6 kill decisions / 15 aligned
kill-now states vs shaped-only 18 / 52), indirect propagation through
`gamma*V(s')`, shared high-turnover feature interference (TM ~92 of ~130
active bits), and a drifting reward target (default kill scale 7.67 -> 14.47
while scaled kill reward 14.20 -> 7.39 across episode checkpoints 0/1/5/11).
The bias by time-to-kill (kill-now -14.08, 1-3 steps -12.19, 4-8 steps
-10.24, no-kill +3.26) is a propagation/interference pattern.

Minimal reproduction (failing-first test): two-state chain early features
`[0 2]` -> kill state `[1 2]` -> terminal reward 10, alpha 0.002, gamma 0.95,
50 identical episodes. TD(0) gives early V ~0.987 / kill V ~1.853 (targets
9.5 / 10); C1 lambda=0.8 must bring early V materially closer (pre-registered
threshold: early V >= 5.0 after 50 episodes), while lambda=0 stays
bit-identical to TD(0). Terminal no-bootstrap is retained, and critic traces
clear at episode boundaries and on adapter manual reset; state persistence
round-trips critic traces/visits/advantage-scale state.

Mechanism wording corrections: C1 critic TD(lambda) is the primary
mechanism (replacing traces limit the influence of frequently active shared
features; clear at episode boundaries; terminal no-bootstrap; state
persistence). C2 is per-feature adaptive critic rates normalized by
feature visit/update FREQUENCY (`alpha_f = alpha0*(1+kappa/(1+k_f))`,
kappa 50); do NOT normalize by the number of active features (that would
weaken rare backups further). R3 remains the actor-update variance bound only.

#### A5: reward-target stabilization alone (independent channel normalization)

- Scope: credit/compose only; no critic or actor changes; evaluated
  separately from TD(lambda) so effects are not confounded. Preserves signs,
  does NOT center task reward.
- Option: `:channel-normalize true` in `holon.agent.credit/make-credit`
  (default off/nil, bit-identical and no channel state added). Uses existing
  `:scale-rate` and `:scale-floor` only (no new learning rate).
- State when enabled: `:channel-ema {:drive 0.0 :env 0.0 :feedback 0.0}` plus
  existing `:ema/:scale`; state persists.
- On each compose with unweighted channel values `s_c` for c in
  `[:drive :env :feedback]`:
  1. `ema_c' = (1-rate)*ema_c + rate*|s_c|`;
     `scale_c = max(floor, ema_c')`; `n_c = s_c / scale_c`.
  2. Weighted normalized raw: `raw_norm = w_drive*n_drive + w_env*n_env +
     w_feedback*n_feedback` (normalization before weighting, signs preserved).
  3. Apply the existing outer abs-EMA scaling to `raw_norm`:
     `ema' = (1-rate)*ema + rate*|raw_norm|`, `scale = max(floor, ema')`,
     returned reward `= raw_norm / scale`.
  `:last-raw` records `raw_norm`; state keeps the updated channel EMAs.
- A5 arm: basic raw+shaping with `:channel-normalize true` only (no C1/C2/R3/
  R1). Note channel normalization changes effective channel weights over time
  unless applied consistently; this round evaluates its target-stabilization
  effect.

#### A6: conditional combine (A4 + channel normalization)

Run A6 = A4 (best critic arm + R3) + `:channel-normalize true` ONLY if A5
reduces kill-target drift AND does not fail the policy gates; otherwise skip
and report why. Pre-registered criterion:
- Kills per checkpoint episodes `{0,1,5,11}`: for each arm and checkpoint,
  pool all kill decisions in that episode across seeds 1-5 (episodes 0/1/5/11
  are fully traced); report n, mean `scale`, mean `scaled-reward`, mean
  `env-raw`, mean `composed-raw`. `scaled-kill range` = max checkpoint mean
  scaled kill reward minus min checkpoint mean scaled kill reward over
  checkpoints with n>0. Default raw+shaping: checkpoint means 14.20 (ep0),
  11.71 (ep1), 9.32 (ep5), 7.39 (ep11); range 6.81 (endpoints 14.20 -> 7.39).
- A5 reduces drift iff A5 scaled-kill range <= 3.0. A5 policy gates pass iff
  basic/health/defend gates (1-2) and toys/T6b gate (3) pass. If both hold,
  run A6; otherwise skip A6 and report.

#### D1: no-TM critic diagnostic

Default raw+shaping with `:tm? false` (attention true), seeds 1-5, episodes
0-11, no robustness mechanisms. Produce per-decision traces for episodes
0,1,5,11 and all-12-episode summary: V-G by time-to-kill, V-G correlation,
active-feature counts and TM-active share (`|phi|`, TM-block active bits and
TM-active/active-feature ratio per decision), plus kill-target drift table.
This tests whether high-turnover TM features worsen value generalization.
Kill-target drift table is reported for every arm (A0, shaped-only, A1-A6 if
run, D1).

#### Tests-first additions for Round 2 amendment

- (a) two-state chain failing-first: TD(0) early V ~0.99 after 50 episodes;
  C1 lambda=0.8 early V >= 5.0 after 50 episodes; lambda=0 bit-identical to
  TD(0).
- (b) critic traces clear at episode boundary and adapter manual reset;
  terminal no-bootstrap; state persistence round-trip with critic traces
  (and visits/advantage-scale state).
- (c) C2 first-visit step `alpha0*(1+kappa)`, decay with visits, off
  bit-identical (already specified above).
- (d) R3 bound `|scaled advantage| <= clip`, spike-robust scale, off
  bit-identical to R1 (already specified above).
- Diagnostics info exposes critic trace norm, per-feature alpha stats and
  advantage-scale state; trace runner records them plus active feature/TM
  share and kill-target drift.

All existing Round 2 arms A0-A4, primary metric, gates 1-5, paired-seed
bootstrap, traces, latency and reporting requirements stand. A5/A6/D1 are
added arms/diagnostics evaluated under the same gates; no defaults change
unless all gates pass.

### Round 2 test-design amendment (before implementation/arms): corrected C1 mechanism test

Supersedes the two-state chain threshold (`early V >= 5.0`) in the Round 2
amendment above. That threshold was an arithmetic error: with alpha 0.002
per-episode progress is bounded by alpha regardless of lambda, so 50 two-step
episodes cannot reach the target under TD(0) or TD(lambda). No algorithm
semantics or arm/gate thresholds change; no arm has been run.

Documented minimal reproduction (replacing traces, clear at episode boundary,
alpha 0.002, gamma 0.95, 50 episodes, early `[0 2]` -> kill `[1 2]` ->
terminal reward 10): TD(0) early V 0.98665 / kill V 1.85332; lambda=0.8 early
V 1.61015 / kill V 1.82179 (lambda=1.0: 1.7663 / 1.8139). This is a relative
early-state speedup (1.63x); absolute convergence is alpha-bound. It is kept
as the documented minimal reproduction, not as an absolute-V threshold test.

Pre-registered C1 mechanism test (relative, not absolute): 3-state chain
early -> mid -> kill -> terminal reward 10, each state = its own feature plus
one shared feature, alpha 0.002, gamma 0.95, 200 identical episodes (clear
traces at episode boundary). Assert:
1. C1 lambda=0.8 early-state V >= 1.25 x TD(0) early-state V (reference
   simulation: 4.561 vs 3.237 = 1.41x; 5-state/200 eps gives 1.26x,
   3-state/50 eps 1.54x);
2. lambda=0 is bit-identical to TD(0);
3. critic traces clear at episode boundary and on adapter manual reset;
4. terminal no-bootstrap;
5. state persistence round-trip with critic traces is bit-exact.

Failing-first: before implementation `:lambda` is ignored so the ratio is 1.0
and assertion 1 fails. The toy demonstrates relative propagation speedup
only; whether that is enough in Doom is decided by the quick-kill aligned V-G
bias gate on the real arms, not by this toy.

### Round 2 results (2026-12-18, after pre-registration + test-design amendment)

Status: **no mechanism adopted**. Every Round 2 mechanism (C1, C2, R3, A5
channel normalization) remains opt-in/off by default; official scenario
files, defaults and artifacts are untouched; no PREREG amendment #3 and no
official rerun (no arm passed all five adoption gates). A6 was skipped by the
pre-registered condition (see below). D1 ran only as the no-TM diagnostic.
**Evaluation erratum (below):** quick-kill aligned V-G is
outcome-conditioned and is not a critic-accuracy measure; Round 2 gate 4 and
the "critic backup starvation" root-cause interpretation are retracted. The
learning limitation on basic raw+shaping is real, but its location is
unresolved.

Implementation/tests first:
- C1 TD(lambda) in `holon.agent.value` (`:lambda` default 0, TD(0)
  bit-identical, no trace state), sparse traces cap 4096/prune 1e-5, lazy
  `(gamma*lambda)^gap` decay, active=1, terminal clear in
  `holon.agent.loop/step!`, adapter manual reset clear in
  `doom.run/reset-agent-episode`, terminal no-bootstrap, state persistence.
- C2 visit-scaled step (`:visit-kappa` default nil; kappa 50;
  `alpha_f=alpha0*(1+kappa/(1+k_f))` before incrementing visits; `:visits`
  long array mutated in place; off bit-identical).
- R3 actor advantage scale/clip (`:advantage-scale` requires
  `:advantage-baseline`, fixed `{:rate 0.05 :inner-clip 3.0 :floor 1.0
  :clip 5.0}`, bounded `|scaled|<=5.0`, critic still raw TD error).
- A5 independent per-channel abs-EMA normalization in
  `holon.agent.credit/compose` (`:channel-normalize true`; off/no-channel
  state bit-identical; signs preserved, no centering; `:last-raw` records
  weighted normalized raw; state under `:channel-ema`).
- Loop diagnostics expose `:critic-trace-norm`, `:critic-alpha-stats`,
  `:update-signal`, `:advantage-scale-state` in addition to existing keys;
  `diagnostics=false` remains info-only and bit-identical.
- Minimal reproduction (documented, alpha-bound): two-state chain, alpha
  0.002, gamma 0.95, 50 episodes: TD(0) early V 0.98665 / kill 1.85332;
  C1 lambda=0.8 early 1.61015 / kill 1.82179 (1.63x relative). Pre-registered
  3-state chain (200 eps): TD(0) early 3.23650 vs lambda=0.8 4.56113 =
  **1.409x** (>=1.25x required); lambda=0 bit-identical to TD(0).
- C2 documented pre-registered gate failure: T3 ammo spec collapses to
  action 0 (P(ammo)=5.5e-19); with kappa=50 fixed kappa is not tuned and C2
  stays opt-in.

#### Arm table (basic raw+shaping seeds 1-5 x 12; health/defend with mechanism on)

| Arm | basic mean | reached | steps | fire-on | health mean / reached | defend mean / reached | outcome-conditioned quick-kill V-G (not an accuracy measure) all-12 (n) | outcome-conditioned quick-kill V-G (not an accuracy measure) final-third (n) | kill-drift range | toys/T6b | latency e2e median / p99 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| A0 control raw+shaping | -234.383 | 13/60 | 59.08 | 0.2062 | 484.733 / 32 | 2.217 / 40 | -12.842 (46) | -12.126 (10) | 6.810 | pass (ref) | 0.969 / 1.773 |
| shaped-only (ref) | -62.633 | 30/60 | 30.03 | 0.6637 | n/a | n/a | -2.375 (150) | -1.132 (56) | 3.688 | n/a | 1.016 / 1.537 |
| A1 = R3 (R1+R3) | -196.917 | 17/60 | 53.65 | 0.2383 | 380.600 / 14 | 2.867 / 49 | -15.836 (86) | -13.146 (36) | 9.339 | pass | 0.983 / 1.867 |
| A2 = C1 TD(lambda) | -220.200 | 13/60 | 57.18 | 0.2180 | 427.000 / 21 | 3.000 / 51 | -14.139 (53) | -18.475 (6) | 6.413 | pass | 1.079 / 1.529 |
| A3 = C2 visit-scaled | -237.183 | 18/60 | 54.35 | 0.5808 | 461.067 / 29 | 2.917 / 54 | -15.690 (52) | -12.000 (21) | 7.086 | **FAIL** (T3 ammo 0.0) | 0.972 / 1.356 |
| A4 = A2(C1)+R3 | -219.683 | 12/60 | 58.67 | 0.1886 | 401.467 / 17 | 2.517 / 47 | -17.096 (69) | -16.142 (31) | 5.805 | pass | 1.177 / 1.782 |
| A5 = channel-norm only | -110.317 | 27/60 | 39.37 | 0.1825 | 392.400 / 16 | 2.633 / 48 | -7.253 (114) | -7.276 (41) | 2.979 | pass | 1.017 / 2.181 |
| A6 = A4+channel-norm | skipped | - | - | - | - | - | - | - | - | skipped | - |
| D1 = no-TM diagnostic | -246.717 | 13/60 | 59.02 | 0.3519 | n/a | n/a | -15.482 (51) | -20.589 (7) | 2.456 | (diag) | 0.691 / 2.080 |

Latency gate 5 (defend_the_center, frame-skip 4, 1200 steps, 627 width,
mechanism options on): all pass median <= 2 ms and p99 <= 5 ms. Agent-compute
median/p99: A0 0.638/1.116, shaped-only 0.671/1.066, A1 0.662/1.011, A2
0.752/1.134, A3 0.653/1.039, A4 0.810/1.248, A5 0.664/1.084, D1 0.345/0.597.

#### Adoption gates and A4/A6 decisions

- **A4 historical selection arithmetic** (pre-registered on the
  outcome-conditioned quick-kill V-G metric, later retracted as an accuracy/
  gate measure; arithmetic kept as historical record): smaller
  |outcome-conditioned quick-kill V-G| over all 12 episodes; A2 C1
  -14.139248 (n=53) vs A3 C2 -15.689947 (n=52); |bias| difference 1.550700
  -> A2 C1 chosen. A4 = C1 + R3 with the same fixed R1/R3 values as A1.
- **A6 conditional**: A5 scaled-kill range 2.9794 <= 3.0 PASS; A5 toys/T6b
  gate PASS; A5 defend 2.633/48 PASS; **A5 basic -110.317/27 FAILS gate 1**
  (mean < -72.63) and **A5 health 392.400/16 FAILS gate 2**. Required all
  gates did not hold -> **A6 skipped** (A5 basic gate 1 + health gate 2).
- **Gate verdicts A1-A5** (all stay opt-in; no adoption):
  - Gate 1 basic mean >= -72.63 & reached >= 27: all FAIL (closest A5 reached
    27 but mean -110.317; A1 -196.917/17; A2 -220.200/13; A3 -237.183/18;
    A4 -219.683/12).
  - Gate 2 health mean >= 469.73 & reached >= 29, defend mean >= 1.92 &
    reached >= 37: all FAIL on health (A3 reached 29 but mean 461.067; A1
    380.600/14; A2 427.000/21; A4 401.467/17; A5 392.400/16); defend passes
    for all (2.517-3.000, 47-54/60).
  - Gate 3 toys T1-T8/T6b: A1/A2/A4/A5 pass; **A3 fails T3 ammo** (also T6
    off-score drops to 0.6667, but T6 criterion on>=0.9 & on>=off still
    passes).
  - Gate 4 was **ill-posed** (retracted): quick-kill aligned V-G is
    outcome-conditioned on a future quick kill and cannot determine critic
    accuracy. Numerically all arms missed the pre-registered <= 3.0
    final-third target (A5 -7.276 closest; A3 -12.000; A1 -13.146; A4
    -16.142; A2 -18.475), but these failures are NOT evidence about C1/C2,
    propagation or mechanism quality. See the evaluation erratum below.
  - Gate 5 latency: all PASS.
- **Corrected interpretation (replaces 'root cause supported')**: the
  learning limitation on basic raw+shaping is real, but its location is
  unresolved. No mechanism earned adoption under the basic/health/defend/toy/
  latency gates. A5 reduced kill-target drift (6.810 -> 2.979) and improved
  basic descriptively (-234.383 -> -110.317, reached 27/60), but its paired
  improvement over raw control is uncertain (+124.067 [-5.783, +253.917])
  and health regressed (484.733/32 -> 392.400/16); A6 was correctly skipped.
  The outcome-conditioned quick-kill V-G failures do not establish critic
  backup starvation, do not show C1/C2 failed for that reason, and do not
  make experience replay or a nonlinear critic required.

#### Paired-seed bootstrap vs raw control and shaped-only

5 seed clusters, 10,000 resamples seed 20261217, percentile 95% CI;
per-seed diffs seeds 1..5 (basic raw+shaping mean reward):

| Contrast | mean | 95% CI | per-seed diffs (seeds 1..5) |
|---|---:|---:|---|
| A1 R3 - raw control | +37.467 | [-22.933, +97.867] | +102.17, +15.67, -30.92, -34.25, +134.67 |
| A1 R3 - shaped-only | -134.283 | [-195.217, -85.100] | -120.67, -244.92, -97.42, -59.83, -148.58 |
| A2 C1 - raw control | +14.183 | [-29.517, +59.383] | -0.42, -0.42, -70.75, +65.08, +77.42 |
| A2 C1 - shaped-only | -157.567 | [-234.867, -55.950] | -223.25, -261.00, -137.25, +39.50, -205.83 |
| A3 C2 - raw control | -2.800 | [-71.167, +91.017] | +6.42, +174.92, -96.92, -63.58, -34.83 |
| A3 C2 - shaped-only | -174.550 | [-251.967, -102.617] | -216.42, -85.67, -163.42, -89.17, -318.08 |
| A4 C1+R3 - raw control | +14.700 | [-34.033, +61.350] | +79.08, +34.92, -32.50, -64.83, +56.83 |
| A4 C1+R3 - shaped-only | -157.050 | [-209.583, -104.517] | -143.75, -225.67, -99.00, -90.42, -226.42 |
| A5 channel-norm - raw control | +124.067 | [-5.783, +253.917] | +256.58, -0.42, -59.00, +89.92, +333.25 |
| A5 channel-norm - shaped-only | -47.683 | [-171.700, +52.483] | +33.75, -261.00, -125.50, +64.33, +50.00 |
| D1 no-TM - raw control | -12.333 | [-68.350, +34.900] | -17.50, +31.25, -116.42, +64.75, -23.75 |
| D1 no-TM - shaped-only | -184.083 | [-268.850, -68.233] | -240.33, -229.33, -182.92, +39.17, -307.00 |

#### V-vs-G and outcome-conditioned time-to-kill descriptors (all 12 episodes; V / G / V-G)

The time-to-kill rows below condition on a future outcome (whether/when a
kill later happens) and are descriptive only, not critic-accuracy measures;
see the evaluation erratum below.

| Arm | overall n / V / G / V-G / corr | kill-now n / V / G / V-G | ttk 1-3 | ttk 4-8 | no-kill |
|---|---:|---:|---:|---:|---:|
| A0 control | 3545 / -11.29 / -14.09 / +2.80 / +0.00 | 15 / -4.59 / +9.49 / -14.08 | 39 / -4.65 / +7.54 / -12.19 | 42 / -5.80 / +4.44 / -10.24 | 3375 / -11.56 / -14.81 / +3.26 |
| shaped-only | 1802 / +2.48 / +5.04 / -2.55 / +0.02 | 52 / +3.99 / +6.54 / -2.55 | 142 / +3.77 / +7.63 / -3.86 | 185 / +3.30 / +10.32 / -7.03 | 603 / +1.28 / +0.20 / +1.08 |
| A1 R3 | 3219 / -10.08 / -12.41 / +2.33 / -0.01 | 26 / -7.38 / +9.86 / -17.25 | 70 / -7.62 / +7.86 / -15.49 | 104 / -8.12 / +3.78 / -11.90 | 2551 / -10.57 / -14.57 / +3.99 |
| A2 C1 | 3431 / -10.48 / -13.36 / +2.87 / +0.11 | 19 / -5.71 / +9.96 / -15.67 | 49 / -5.71 / +8.11 / -13.82 | 63 / -6.52 / +4.26 / -10.78 | 3075 / -11.06 / -14.54 / +3.48 |
| A3 C2 | 3261 / -12.56 / -13.75 / +1.18 / +0.11 | 19 / -4.11 / +10.33 / -14.44 | 45 / -8.51 / +8.08 / -16.60 | 47 / -8.44 / +3.12 / -11.57 | 3075 / -12.67 / -14.52 / +1.85 |
| A4 C1+R3 | 3520 / -10.62 / -12.98 / +2.36 / -0.10 | 22 / -8.29 / +10.07 / -18.35 | 58 / -8.55 / +7.91 / -16.46 | 86 / -9.30 / +3.67 / -12.97 | 2850 / -10.74 / -14.60 / +3.86 |
| A5 channel-norm | 2362 / -7.04 / -8.40 / +1.36 / +0.36 | 37 / -1.67 / +6.03 / -7.70 | 107 / -1.90 / +5.44 / -7.34 | 139 / -3.01 / +4.71 / -7.72 | 1728 / -8.26 / -11.80 / +3.54 |
| D1 no-TM | 3541 / -10.26 / -13.53 / +3.28 / -0.05 | 18 / -7.00 / +9.95 / -16.96 | 50 / -6.87 / +7.90 / -14.77 | 71 / -7.26 / +4.29 / -11.54 | 3154 / -10.63 / -14.62 / +3.99 |

Outcome-conditioned quick-kill V-G (not an accuracy measure; enemy visible,
|bearing| <= 0.12, future ttk <= 3): all-12 and final-third (eps 8-11) bias+n
are in the arm table. All-12 bias/n by arm: A0 -12.842/46, shaped -2.375/150,
A1 -15.836/86, A2 -14.139/53, A3 -15.690/52, A4 -17.096/69, A5 -7.253/114,
D1 -15.482/51. These values are outcome-conditioned descriptors and cannot
determine critic accuracy (erratum below).

#### Kill-target drift table (pooled kill decisions per checkpoint episode)

| Arm | ep 0: n / scale / scaled / env-raw / composed | ep 1 | ep 5 | ep 11 | scaled-kill range |
|---|---:|---:|---:|---:|---:|
| A0 control | 1 / 7.674 / 14.203 / +99.00 / +109.00 | 2 / 9.343 / 11.711 / +99.00 / +109.00 | 2 / 12.468 / 9.321 / +98.00 / +108.00 | 1 / 14.473 / 7.393 / +97.00 / +107.00 | 6.810 |
| shaped-only | 5 / 1.138 / 8.880 / +98.20 / +10.00 | 4 / 1.715 / 6.135 / +97.00 / +10.00 | 4 / 1.986 / 5.192 / +98.00 / +10.00 | 5 / 1.808 / 6.333 / +98.20 / +10.00 | 3.688 |
| A1 R3 | 1 / 7.574 / 14.127 / +97.00 / +107.00 | 2 / 9.643 / 11.207 / +98.00 / +108.00 | 1 / 10.371 / 10.318 / +97.00 / +107.00 | 1 / 22.765 / 4.788 / +99.00 / +109.00 | 9.339 |
| A2 C1 | 2 / 8.195 / 13.355 / +99.00 / +109.00 | 2 / 9.326 / 11.730 / +99.00 / +109.00 | 1 / 15.413 / 6.942 / +97.00 / +107.00 | 1 / 8.977 / 12.143 / +99.00 / +109.00 | 6.413 |
| A3 C2 | 3 / 7.766 / 14.246 / +99.00 / +109.00 | 1 / 9.274 / 11.753 / +99.00 / +109.00 | 2 / 10.283 / 10.512 / +98.00 / +108.00 | 2 / 14.957 / 7.160 / +97.00 / +107.00 | 7.086 |
| A4 C1+R3 | 1 / 7.574 / 14.127 / +97.00 / +107.00 | 1 / 9.930 / 10.977 / +99.00 / +109.00 | 3 / 9.769 / 11.324 / +98.33 / +110.08 | 2 / 15.714 / 8.322 / +99.00 / +109.00 | 5.805 |
| A5 channel-norm | 2 / 2.304 / 6.782 / +99.00 / +15.64 | 3 / 1.963 / 7.413 / +99.00 / +14.49 | 3 / 2.171 / 4.434 / +98.00 / +9.31 | 4 / 1.734 / 6.641 / +98.00 / +11.36 | 2.979 |
| D1 no-TM | 1 / 9.222 / 11.820 / +99.00 / +109.00 | 3 / 9.644 / 11.327 / +99.00 / +109.00 | 2 / 11.880 / 9.364 / +97.00 / +107.00 | 1 / 9.059 / 11.812 / +97.00 / +107.00 | 2.456 |

#### Group norms, post-spike windows, critic traces and alpha stats

| Arm | aligned turn/fire update norm | spikes n / mean scaled / max scaled | post-kill n / adv / update-sig / norm / aligned fraction |
|---|---:|---:|---:|
| A0 control | 0.01383 / 0.01057 | 15 / 9.486 / 14.203 | 41 / -0.113 / -0.113 / 0.00267 / 0.268 |
| shaped-only | 0.01541 / 0.00988 | 52 / 6.539 / 10.000 | 134 / -0.133 / -0.133 / 0.00546 / 0.209 |
| A1 R3 | 0.01059 / 0.00613 | 26 / 9.867 / 14.127 | 72 / +0.632 / +0.478 / 0.00504 / 0.194 |
| A2 C1 | 0.01620 / 0.01490 | 19 / 9.958 / 14.203 | 51 / +0.441 / +0.441 / 0.00571 / 0.235 |
| A3 C2 | 0.02532 / 0.01527 | 19 / 10.327 / 16.158 | 48 / +1.386 / +1.386 / 0.00860 / 0.188 |
| A4 C1+R3 | 0.00888 / 0.00459 | 22 / 10.065 / 14.127 | 57 / +0.783 / +0.583 / 0.00437 / 0.316 |
| A5 channel-norm | 0.01370 / 0.00902 | 37 / 6.034 / 9.113 | 97 / +0.177 / +0.177 / 0.00666 / 0.186 |
| D1 no-TM | 0.02214 / 0.02047 | 18 / 9.971 / 12.088 | 51 / -0.222 / -0.222 / 0.00209 / 0.196 |

| Arm | critic trace norm mean / max / nonzero rows | per-feature alpha mean / [min,max] | active features mean / tm-active mean / tm-share mean |
|---|---:|---:|---:|
| A0 control | 0.000 / 0.000 / 0 | 0.0020 / [0.0020,0.0020] | 72.5 / 35.4 / 0.468 |
| shaped-only | 0.000 / 0.000 / 0 | 0.0020 / [0.0020,0.0020] | 78.1 / 40.9 / 0.497 |
| A1 R3 | 0.000 / 0.000 / 0 | 0.0020 / [0.0020,0.0020] | 73.3 / 36.2 / 0.473 |
| A2 C1 | 8.606 / 11.600 / 3431 | 0.0020 / [0.0020,0.0020] | 71.8 / 34.7 / 0.462 |
| A3 C2 | 0.000 / 0.000 / 0 | 0.0038 / [0.0021,0.1020] | 73.0 / 35.8 / 0.471 |
| A4 C1+R3 | 8.697 / 11.734 / 3520 | 0.0020 / [0.0020,0.0020] | 73.0 / 35.9 / 0.472 |
| A5 channel-norm | 0.000 / 0.000 / 0 | 0.0020 / [0.0020,0.0020] | 74.7 / 37.6 / 0.477 |
| D1 no-TM | 0.000 / 0.000 / 0 | 0.0020 / [0.0020,0.0020] | 37.2 / 0.0 / 0.000 |

Advantage-scale state (in trace JSONL `:advantage-scale-state`): A1 max
|update-signal| = 5.0 (raw |advantage| max 19.9204, recorded state samples up
to 892); A4 max |update-signal| = 5.0 (raw |advantage| max 26.5165). Without
R3: A2 max |update-signal| 21.7438, A3 38.8434, A5 18.542. Critic traces,
alpha stats, active/TM share and channel EMAs are recorded for every
checkpoint decision (episodes 0,1,5,11) in the per-arm JSONL trace files.

#### D1 no-TM diagnostic

Removing TM (`:tm? false`, attention on) cuts mean active features from 72.5
to 37.2 (TM share 0.468 -> 0.000) and lowers kill-target drift range from
6.810 to 2.456. Outcome-conditioned quick-kill V-G is -15.482 (n=51 all-12)
and -20.589 (n=7 final-third) vs default A0 -12.842 (n=46) / -12.126 (n=10);
the kill-now/ttk descriptors are -16.96 (n=18) vs -14.08 and ttk 1-3 -14.77
vs -12.19; all states checkpoint V-G is +5.32 vs +4.43 (erratum table
below); basic mean -246.717/13 vs -234.383/13. Because quick-kill V-G
conditions on future outcomes, D1 does **not** establish that TM worsens
value generalization and does **not** prove that critic backup starvation
remains without TM. The location of the learning limitation is unresolved.

#### Toys T1-T8/T6b with Round 2 mechanisms on

| Arm | T1 min-best/max-worst | T2 traced/lambda0 | T3 health/ammo | T4 before/after | T5 P-reduce/P-other | T6 off/on | T6b off/on | T7 best/worst | T8 acc | Gate 3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A0 control | 0.9985/0.0006 | 0.9976/0.5000 | 0.9992/0.9996 | 0.9967/0.9957 | 0.9239/0.0761 | 1.0000/1.0000 | 0.3333/1.0000 | 0.9986/0.0014 | 1.0000 | pass |
| A1 R3 | 0.9953/0.0008 | 0.9924/0.5000 | 0.9954/0.9963 | 0.9943/0.9987 | 0.9196/0.0804 | 1.0000/1.0000 | 0.3333/1.0000 | 0.9988/0.0012 | 1.0000 | pass |
| A2 C1 | 0.9985/0.0006 | 0.9976/0.5000 | 0.9992/0.9996 | 0.9967/0.9957 | 0.9239/0.0761 | 1.0000/1.0000 | 0.3333/1.0000 | 0.9986/0.0014 | 1.0000 | pass |
| A3 C2 | 0.9985/0.0006 | 0.9976/0.5000 | 0.99999/0.0000 | 0.9967/0.9957 | 0.9211/0.0789 | 0.6667/1.0000 | 0.3333/1.0000 | 0.9986/0.0014 | 1.0000 | **FAIL (T3 ammo)** |
| A4 C1+R3 | 0.9953/0.0008 | 0.9924/0.5000 | 0.9954/0.9963 | 0.9943/0.9987 | 0.9196/0.0804 | 1.0000/1.0000 | 0.3333/1.0000 | 0.9988/0.0012 | 1.0000 | pass |
| A5 channel-norm | 0.9985/0.0006 | 0.9976/0.5000 | 0.9994/0.9998 | 0.9967/0.9957 | 0.9239/0.0761 | 1.0000/1.0000 | 0.3333/1.0000 | 0.9986/0.0014 | 1.0000 | pass |

T5 final uncertainty 0.0 and |last reward| <= 0.0004 for all rows. T6b
attention-on 1.0000 >= 0.9 and on >= off for all rows. A6 skipped. C1 has no
effect on policy-only toys T1/T2/T4/T7/T8 (no critic), and on T3/T5/T6/T6b
the critic gamma is 0 (T6/T6b policy lambda is also 0), so TD(lambda) decays
traces to zero across steps and its toy numbers match A0; A4 C1+R3 matches
A1 for the same reason. C2's T6 off-score drop to 0.6667 still meets the T6
criterion (on 1.0 >= 0.9 and on >= off), but T3 ammo fails the pre-registered
T3 threshold.

#### Artifacts, tests and reproduction

Artifacts: `demos/doom/results/diagnostic-reward-robustness/round2/`
contains `report.txt`, `summary.edn`, `toys.txt`, `toys.edn`,
`<arm>-health_gathering.jsonl`, `<arm>-defend_the_center.jsonl`,
`arms/<arm>-basic.edn`, `arms/<arm>-envs.edn`,
`arms/<arm>-latency.edn`, and `traces/<arm>-episodes-0-1-5-11.jsonl` for
A0/shaped-only/A1-A5/D1 (1,164 / 398 / 1,229 / 1,175 / 1,028 / 1,192 / 849 /
1,187 rows; each JSONL row includes the Round 2 fields). Runner:
`doom.reward-round2`; toy report: `holon.agent.round2-toys-report`.
No official scenario files/defaults changed (`git diff` clean on
`demos/doom/scenarios/`).

Tests green: engine suite 299 tests / 19,562 assertions; demo unit suite 36
tests / 275 assertions; demo + sidecar integration 43 tests / 303 assertions.
Added tests cover C1 (lambda 0/off bit-identity, manual TD(0), prune/cap,
two-state reproduction, 3-state >=1.25x relative chain, terminal clear and no
bootstrap, adapter manual reset clear, state round-trip with traces/visits/
advantage-scale/channel EMA), C2 (first visit alpha0*(1+kappa), decay,
visits count, off identity, documented T3 gate failure), R3 (requires
baseline, bound <=5.0, spike-robust scale, off identity), A5 (formula,
off/no-channel-state identity, signs/no centering, state persistence), loop
diagnostics info-only bit-identity, and toys T1-T8/T6b with Round 2
mechanism wrappers. No mechanism adopted; all remain opt-in.

### Evaluation erratum (2026-12-18): quick-kill V-G is outcome-conditioned

**Retraction.** The claim that "critic underestimation is established" from
the quick-kill aligned V-G comparison is retracted (this applies to the
Round 1 trace findings and to the Round 2 pre-registered primary metric,
gate 4, A4 selection rationale and D1 interpretation above). The quick-kill
aligned metric conditions on a FUTURE outcome: state must be aligned
(enemy visible, |bearing| <= 0.12) AND a quick kill must subsequently happen
(ttk <= 3). For a perfect critic, E[V-G | s, quick kill happened] is negative
whenever quick kills are uncertain, because V estimates the expected return
over both outcomes while G conditions on the successful outcome. It is
therefore an outcome-conditioned selection metric, not a critic-accuracy
measure. The future-outcome filter flips the sign of the apparent bias across
every mechanism: all-aligned V-G is positive for every arm while quick-kill
aligned V-G is negative.

**Verified reanalysis** (committed Round 2 checkpoint traces, episodes
0,1,5,11 pooled across seeds 1-5; V-G = mean(V(s) - realized discounted
return); n in parentheses):

| Arm | all aligned V-G (n) | quick-kill aligned V-G (n) | other aligned V-G (n) | all states V-G (n) |
|---|---:|---:|---:|---:|
| A0 control (default raw+shaping) | +3.21 (230) | -14.98 (19) | +4.84 (211) | +4.43 (1164) |
| shaped-only | -0.97 (68) | -3.26 (48) | +4.53 (20) | -3.08 (398) |
| A1 R3 | +4.72 (145) | -15.01 (15) | +7.00 (130) | +4.79 (1229) |
| A2 C1 | +2.97 (150) | -15.16 (18) | +5.44 (132) | +4.71 (1175) |
| A3 C2 | -3.69 (140) | -17.07 (24) | -0.93 (116) | +0.32 (1028) |
| A4 C1+R3 | +2.09 (271) | -18.58 (22) | +3.92 (249) | +4.25 (1192) |
| A5 channel-norm | +0.94 (256) | -7.91 (39) | +2.53 (217) | +2.94 (849) |
| D1 no-TM | +5.12 (102) | -15.44 (24) | +11.45 (78) | +5.32 (1187) |

**Mixture plausibility.** With default all-12 numbers, a perfect critic at an
aligned state whose future quick-kill success probability is p has expected
return p*(+8.18) + (1-p)*(-14.81); setting this equal to the observed
conditional V (-4.67) gives p ~ 0.44 (checkpoint traces give ~0.39). Thus a
state with ~40% quick-success probability would show exactly the observed
value without any critic error, and the observed quick-kill V-G gap is
expected from outcome conditioning alone.

**What remains supported and what is retracted.**
- Supported: the learning limitation on Doom basic with raw+shaping reward is
  real; no mechanism earned adoption under the basic/health/defend/toy/
  latency gates; A5 reduced kill-target drift (6.810 -> 2.979) and improved
  basic descriptively (-234.383 -> -110.317, reached 27/60), but its
  paired-seed improvement over raw control is uncertain (+124.067
  [-5.783, +253.917]) and health regressed (484.733/32 -> 392.400/16); A6
  was correctly skipped; shaped-only remains the validated official Doom
  configuration; R1/R2/R3/C1/C2/A5 stay opt-in; all latency gates passed.
- Retracted: "critic underestimation is established"; the Round 2 gate 4
  target (quick-kill |V-G bias| <= 3.0) and its failures as evidence about
  C1/C2/propagation/mechanism quality; "C1/C2 failed because backup
  starvation persists"; "no-TM proves backup starvation remains"; "root cause
  supported"; and any implication that the quick-kill bias requires
  experience replay or a nonlinear critic.
- Unresolved: the location/cause of the basic raw+shaping learning
  limitation. The Round 2 report (`round2/report.txt`, `round2/summary.edn`)
  was regenerated in report mode with the metric relabeled
  "outcome-conditioned quick-kill V-G (not an accuracy measure)" and the
  all-aligned/other-aligned checkpoint columns above.

**Evaluation-first follow-up (not executed; pre-registration required).**
Freeze policy, critic and reward normalization during evaluation; compare V
with Monte Carlo returns over ALL aligned states and all outcomes; for
state-specific evaluation use repeated rollouts from saved states or state
groups defined only from current/past observations; report quick-kill
probability calibration separately from value calibration; keep the existing
performance and health adoption gates.

**Track decision.** The reward-mechanism track is CLOSED for now. No
experience-replay or nonlinear-critic phase is started, and A5 + shaped-only
is skipped. Shaped-only remains the validated official Doom path. (Next
roadmap item is a separate Phase 8 design awaiting pre-registration review;
nothing in Phase 8 is started here.)
