# Short-term skill learner

`holon.agent.skill` is an opt-in, domain-generic table learner for short-term
action outcomes over sparse discrete cues. One learner tracks one measurable
outcome. It complements (rather than replaces) temporal memory, EFE planning,
the normalized habitual actor-critic and the priority agenda: it provides a
fast cue-action-outcome association memory for contexts with delayed or
changing feedback.

This module is extracted from [PR #1](https://github.com/yogthos/holon/pull/1)
by isaksky. The PR's Doom/agent experiment wrappers, Python scripts, raw CSV
results and historical study documents stay in that research branch; its
numbers were produced at commit `6ca3c0a` before the current engine changes
and are not current benchmarks. The engine module is generic, default-off,
and makes no changes to existing learning paths.

## API

```clojure
(require '[holon.agent.skill :as skill])

(def skill-a (skill/make-skill 3 2 {:mode :event :horizon 1}))
(def skill-b (skill/make-skill 3 2 {:mode :event :horizon 1}))

;; One cue, two observed actions, separate outcome measurements.
;; observe! is pure: it returns the updated learner (caller rebinds).
(def skill-a (skill/observe! skill-a [0] 0 1))
(def skill-b (skill/observe! skill-b [0] 0 0))
(def skill-a (skill/observe! skill-a [0] 1 0))
(def skill-b (skill/observe! skill-b [0] 1 1))

;; Changing priorities reweight existing tables without retraining.
(skill/arbitrate [[skill-a 10.0] [skill-b 0.1]] [0] 0.0) ; [1.0 0.0]
(skill/arbitrate [[skill-a 0.1] [skill-b 10.0]] [0] 0.0) ; [0.0 1.0]
```

- `(make-skill width actions opts)` builds a table for integer cue IDs in
  `[0,width)` and actions in `[0,actions)`. Options:
  - `:mode :event` (default): after a complete `:horizon`-step window, records
    whether any observed signal in the window was positive. Missing steps use
    signal `0`; `end-episode!` flushes each remaining pending step with a
    truncated suffix window (positive if any signal in its remaining suffix is
    positive) and clears pending.
  - `:mode :lags`: records the signed signal at each delay `0..horizon-1`
    against the cue/action that occurred at that delay (moving window).
  - `:memory` caps effective sample count for a moving average (forgetting).
  - `:prior` shrinks low-count action means toward zero (`n/(n+prior)`).
  - `:minimum` requires this many samples for every action before a cue
    contributes a prediction.
  - `:horizon` positive integer; `:delay` optional fixed delay (0..lags-1).
- `(observe! skill cues action signal)` advances one step and returns the
  updated learner; `cues` is a sequence/long-array of active cue bits (sparse
  SDR or feature indices), empty cues advance time. Persistent EDN-safe maps
  and vectors only: the caller owns the returned state (rebind it).
- `(end-episode! skill)` returns the learner with pending event windows
  flushed at a terminal boundary (positive if any signal in each suffix is
  positive) and pending cleared; in `:lags` mode pending is simply cleared
  because there are no future outcomes to attribute.
- `(predict skill cues)` averages eligible cue tables and returns the delay
  with the largest action contrast (`{:lag :scores :spread}`), or `nil` when
  no cue has enough examples for every action.
- `(recommend skill cues)` returns the lowest-index best action, or `nil` for
  unseen/flat evidence.
- `(calibrate skill)` (for `:lags`) picks a delay after exploratory play by
  pooling squared action contrasts weighted by least-sampled action; prefers
  earliest delay at half peak evidence; no evidence falls back to immediate
  feedback. Returns a skill sharing the training arrays with fixed `:delay`.
- `(probabilities skill cues epsilon)` returns the action distribution with
  uniform fallback for unseen/flat cues and epsilon exploration.
- `(arbitrate [[skill weight] ...] cues epsilon)` combines compatible outcome
  tables by nonnegative priority weights. Changing need priorities reweights
  predictions immediately without retraining. Unavailable predictions
  contribute no preference.
- `(sample probs rng)` draws one action using the supplied holon RNG.
- `(snapshot skill)` returns a validated EDN-safe deep copy of counts, means,
  pending windows and delay; `(restore snap)` validates schema/tables/windows
  and rebuilds persistent vectors for checkpointing/replay.

## Properties and limits

- Deterministic for fixed seeds/inputs; EDN-safe snapshots; no external
  dependencies; no Doom/scenario tokens.
- `predict` uses one calibrated/common delay per table; it measures
  associations (not causal attributions) and assumes caller-supplied signals
  are meaningful outcome measurements.
- Storage grows as `width * actions * lags` plus pending horizon; sparse cues
  are averaged within the table.
- Default-off: inert unless a runtime/config `:skill` block is supplied.
  When enabled, `holon.sensorimotor.runtime` maps shared feature indices to
  bounded cue ids, observes each table with the shared discrete action index
  and grounded drive-reduction/`outcome-signals` or env reward, weights
  outcome tables by drive/agenda/curiosity priorities, and passes a skill
  proposal into `holon.agent.decision` alongside EFE/habitual/arbiter over the
  shared action space. Skill proposals carry raw spread-scaled continuous
  weighted scores (`w * spread / sum(weights)` times each table's predicted
  action means) instead of `arbitrate`'s hard argmax log-probabilities.
  Tables below `:minimum` samples or with zero/tiny spread contribute no
  sharp preference, and `:epsilon` scales the spread toward a uniform
  proposal, so a low skill weight cannot one-hot hijack EFE; the same raw
  proposal is converted to `:probs` by softmax for telemetry. Combined
  decisions use the unified log-linear posterior (`:log-skill-weight`,
  default 1.0, centers and scales the spread-scaled skill proposal; the old
  confidence-gated `:weights-high`/`:weights-low` path was removed in Stage
  5b). Combined selection defaults to deterministic argmax with optional
  `:selection-mode :sample`; habitual exploration runs when its `:epsilon` is
  positive and its RNG state is persisted through runtime snapshots. When
  configured, terminal env steps call `end-episode!` on every table; default
  `:reward` outcome weight is `1.0` (`:default-reward-weight`, with other
  outcome ids falling back to `:default-outcome-weight` 0.0) alongside drive,
  curiosity and agenda score contributions. Tables live in the runtime state
  schema and participate in snapshot/restore/reset and telemetry
  (`:skill-proposal`).


## Review-4 runtime alignment notes

- Terminal env steps still flush skill event windows via `end-episode!`; the
  runtime terminal soft reset now clears `:prev-need-values` to `{}` so the
  episode-start frame has zero urgency instead of comparing episode-start and
  terminal-frame values, while later non-terminal steps compute urgency
  normally.
- Agenda/curiosity lifecycle fixes (`holon-sf8.3`) apply when skill proposals
  share the runtime agenda/decision loop: active below-floor concerns expire
  promptly with `:below-floor`, survival-gated curiosity is resolved with
  cooldown, and challengers can promote without waiting for TTL.
- EFE continuation steps strip the root `:intrinsic-bonus`, so skill
  arbitration alongside EFE/habitual sees depth-zero curiosity preference
  only; deeper planning uses model info-gain/parameter novelty.
- Habitual sparse weights update incrementally at trace cost with validation
  at `habitual/validate`/`snapshot`/`restore` boundaries; skill tables remain
  unchanged EDN-safe snapshots.
- Semi-Markov foundation fixes (`observe-option` decaying failure/damage rows
  and deterministic capped/reindexed `merge-models`) are recorded in
  `HIERARCHICAL-PLANNING.md` for the hierarchy consumer.
