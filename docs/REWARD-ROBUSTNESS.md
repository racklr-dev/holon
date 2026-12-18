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
