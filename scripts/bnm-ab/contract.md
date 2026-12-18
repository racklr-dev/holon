# bnm A/B contract note

Scope: comparison of `bnm.model` (bayesian-news-model) and
`holon.lattice.model` on identical structures/observations for Stage 0,
Stage 1a multi-world and Stage 1b bounded GDELT early subset. `bnm.model`, not
`bnm.lattice`, is the target. No files under
`/Users/yogthos/src/bayesian-news-model` were modified (checkout HEAD
`830dcd2dba67add332a7e093e84d22f1fabce5fc`). Scratch work was under
`/private/var/folders/4k/wgb_1w3d2_33wp4fq1j1my580000gn/T/opencode/bnm_ab/`;
the committed copy is `scripts/bnm-ab/`.

## Structure and configs

Same shape for both models:

```clojure
{:nodes [{:id :level :parents :neighbors :children} ...]}
```

`bnm.model/create` and `holon.lattice.model/create` get the exact same map.
For synthetic Stage 1a node ids start with `r/` so `bnm.geo/kind` classifies
them as `:region` and bnm's default `:bottom-up #{:country}` does not
special-case synthetic parents. For Stage 1b the ids are real
`bnm.structure/build` nodes.

Configs verbatim (each model's defaults; no per-dataset tuning):

holon `holon.lattice.model/create` core defaults with `{:channels 6}`
(merged config after the Stage 3 parity fixes):

```clojure
{:channels 6 :decays [0.5 0.93] :forget 0.98 :level-discount 0.96
 :prior-weight 0.5 :pooling true
 :share {:mu 0.8 :self-same 0.6 :self-cross 0.01
         :parent-same 0.05 :parent-cross 0.002
         :neighbor-same 0.03 :neighbor-cross 0.001}
 :scale-split [0.85 0.15] :max-growth 20.0 :max-branching 0.95
 :blend-forget 0.95 :alpha-l1 0.0
 :cusum-enabled true :cusum-warmup 10 :cusum-k 0.5 :cusum-h 4.5
 :cusum-forget 0.98 :cusum-level-discount 0.3 :cusum-decay 0.85
 :cusum-disp-power 1.0
 :disp-rate 0.02 :disp-rate-min 0.005 :disp-update :constant-rate
 :disp-min 0.05 :disp-max 100.0
 :calib? true
 :calib-edges [0.02 0.05 0.1 0.15 0.2 0.3 0.4 0.5 0.65 0.8 0.92 1.0]
 :calib-shrink 1.0 :calib-forget 0.999
 :coverage? true :cov-bins 256 :cov-lo -12.0 :cov-hi 4.0
 :cov-forget 0.995 :cov-qlo 0.1 :cov-qhi 0.9 :cov-min 10.0
 :prior-normalize :total :forecast-mode :posterior-nb
 :param-uncertainty false :bottom-up #{}
 :shock {:sd 0.0 :volume 20.0} :level-noise 0.0}
```

The core defaults are reference-equivalent for learning and forecasting:
no L1 excitation penalty, total prior normalization, the reference
dispersion update (`:disp-update :constant-rate`, `:disp-rate 0.02`), and the
reference forecast sampler (`:forecast-mode :posterior-nb`). The older Holon
behaviours stay opt-in: `:alpha-l1` > 0 for Laplace sparsity,
`:prior-normalize :kind`, `:disp-update :adaptive-rate` with `:disp-rate 0.2`,
and `:forecast-mode :per-channel` (the per-bin sampler with outcome-driven
calibration/coverage intervals). The Stage 1/2d harness adapter
`bnm-ab.lattice-adapter/default-config` pins those pre-parity Holon options
for every `la/create-holon` caller, so the pinned Stage 1a/1b/2d artifacts
below reproduce unchanged; the Stage 3 driver passes the reference config
and maps its overlapping keys explicitly.

bnm `bnm.model/create` with `{}` (merged config):

```clojure
{:bin-days 7 :decays [0.6 0.97] :forget 0.99 :level-discount 0.95
 :prior-weight 8.0
 :share {:mu 0.8 :self-same 0.6 :self-cross 0.01
         :parent-same 0.05 :parent-cross 0.002
         :neighbor-same 0.03 :neighbor-cross 0.001}
 :scale-split [0.4 0.6] :blend-forget 0.95 :disp-rate 0.02
 :max-growth 20.0 :max-branching 0.95 :param-uncertainty true :pooling true
 :shock {:sd 0.4 :volume 20.0} :level-noise 0.0 :bottom-up #{:country}
 :spread-mode :coverage :scale 1000.0}
```

Stage 2 A aligned the Holon share map with bnm's sparse hierarchy and
`:prior-weight 0.5`. Stage 2 C sets `:level-discount 0.96` and enables a
dispersion-standardized CUSUM by default (`:cusum-enabled true`,
`:cusum-h 4.5`, `:cusum-disp-power 1.0`, `:cusum-forget 0.98` so an alarm
adapts the baseline level via `:cusum-level-discount 0.3` without discarding
excitation statistics). The labelled legacy-default ablation restores the old
holon share map (`:mu 0.5 :self-same 0.1 :parent-same 0.2 :neighbor-same 0.4`
with cross shares) and `:prior-weight 0.02`; the labelled
`changepoint-nocusum-holon` ablation disables CUSUM (`:cusum-enabled false`)
on the changepoint stream. Ablations are reported separately from base
configs.

## Units, observations and forecast timing

Both models receive the identical observation tensor per bin:

```clojure
{node-id (double-array C)} ; C = 6
```

Stage 0/1a use raw weekly Poisson counts. Stage 1b uses raw GDELT weekly event
counts per node/channel (no exposure normalization applied; see Stage 1b
section). `bnm.model/observe!` is called directly with empty `:exposure`, so
`bnm.model/unit = 1.0` and bnm `:scale` does not rescale observations or
forecast draws. Both models and all baselines are therefore in the same raw
count units (verified on Stage 0 stationary rates; see
`results/stage0.txt`).

`holon.lattice.model/observe!` accepts `{:unit u}` (default 1.0), storing the
raw count unit; the reference dispersion update uses it as its floor and
scales the kappa prior weight (`w * unit`). The Stage 3 live driver computes
`unit = scale / sum(exposure)` exactly like `bnm.model/unit` and passes it
into `observe!`; restructure and `holon.lattice.store` preserve it. The
Stage 1b pinned contract still observes directly without `:unit` (unit 1.0)
so its original cross-model artifacts are unchanged; Stage 3 uses the
unit-aware path.

Forecasts/predictions for bin `t` are issued before `observe!` sees bin `t`:
holon point mean from `predict-rates` pre-observe; holon samples from
`lat/forecast {:sims S :seed seed :samples? true}` pre-observe; bnm samples
from `bnm.model/forecast {:horizon 1 :sims S :seed seed}` pre-observe; bnm
point mean is the node `:lam` array filled by `predict!` at the start of
`observe!` before learning, read immediately after observe (verified code
order and deterministic behavior). Shared `sims = 64`. bnm empirical horizon-1
totals and holon `:samples` are reduced identically: sample mean, fraction
`> 0`, sorted indices `(quot n 10)` / `(quot (* 9 n) 10)` for 10/90 bounds.

Stage 2 B holon forecast calibration is outcome-driven only and centered on
the projected pre-update one-step rate from `predict-rates` (the issued
forecast/scoring rate, recorded in node `:calib-pred`): per-node/channel
adaptive quasi-Poisson dispersion from squared pre-update residuals (integer
channels draw negative binomial for dispersion > 1 and dispersion-scaled
Poisson with stochastic rounding otherwise; channels that have observed
fractional values draw zero-inflated Gamma with an online isotonic exceedance
table over `:calib-edges`), and coverage bounds from a node/channel histogram
of outcome log1p-residuals around the pre-update point prediction
(`:cov-qlo 0.1`, `:cov-qhi 0.9`, applied once `:cov-min` effective bins are
observed). Only realized outcomes and the pre-update point prediction enter
calibration; forecast samples/intervals never feed back into learning or
calibration (`forecast` is read-only for model state; tested). `:coverage?
false` restores sample 10/90 quantiles and `:calib? false` disables the
exceedance table. holon `forecast` has an opt-in `:samples? true` returning
`:samples` (vector of C double arrays of the exact draws in draw order)
alongside the existing summary; default false leaves the output unchanged
(tested in `test/holon/lattice/model_test.clj`). Stage 2 D1 adds `:horizon`
(default 1; horizon 1 with no paths/shock/level-noise is byte-identical to
the one-step forecast), `:paths? true` per-bin sampled paths per simulation
(C arrays of sims*horizon indexed `(+ (* s horizon) t)`), and optional
`:shock {:sd :volume}` / `:level-noise` (defaults off) propagated through
simulated histories and bottom-up blends; `:samples? true` for horizon > 1
returns period-total samples (C arrays of length sims) whose values equal
each path's sum across bins. D1 follow-up fix: multi-step subset forecasts
build the needed set as the transitive closure over both `:child-idx`
descendants and `:src` sources (self, parents, neighbours), so subsetting a
node whose parent/neighbour source is outside its descendant closure no
longer drops source histories; shock/level-noise option validation happens
before merging defaults (non-map shock raises ex-info). Subset forecasts
simulate the same nodes but RNG draw order depends on the simulated set, so
values are deterministic for a given subset and not subset-invariant.

Stage 2 D2 adds pooling by node kind and structure restructuring:

- `holon.lattice.model/learn-pool` ports bnm's empirical-Bayes pooling:
  per-kind/channel baseline share (`:mu {kind [C shares]}`) and
  per-[kind source-kind] source share arrays (`:shares {[kind src-kind]
  double[C*S*C]}`), weighted by data over prior with hand-set shares as one
  node of evidence (`pool-prior-weight 1.0`), clamped mu shares to
  [0.02, 0.8]. Core kind resolution is generic with no bnm imports or id
  regexes: explicit node `:kind`, else optional config `:kind-fn` (IFn
  id->kind, validated), else `:default`. Callers wanting pooling by kind
  annotate structures with `:kind` or supply `:kind-fn`. `pool->data`/
  `data->pool` convert arrays for EDN storage. Quiet nodes (no typical rate)
  contribute nothing; missing kind/source-kind entries fall back to hand-set
  shares. bnm's concrete classification lives in the harness adapter
  `scripts/bnm-ab/src/bnm_ab/lattice_adapter.clj`: `bnm-ab.lattice-adapter`
  owns `geo/kind` (world/r/s/dyad/pair/rest/actor/province/country),
  `annotate-structure` (explicit `:kind` on every node before create or
  restructure), `create-holon`/`restructure-holon`/`learn-pool` wrappers and
  the bnm share/config defaults. Every harness path (stage0, Stage 1a/1b,
  Stage 2d horizon/live, scale) constructs/restructures through the adapter,
  and `scripts/bnm-ab/run.sh stage2d-adapter` runs its tests.
- `restructure` creates a model over a new structure with a fresh learned
  pool (unless `:pooling` false, then reuses the old pool), copies all
  learned node arrays (`:h :ybar :mu :smu :tmu :kappa :sk :tk :loss-own
  :loss-ch :disp :obs :cal-pred :cal-n :cal-pos :cal-scale :frac :res-hist
  :res-scale :res-total :cusum-pos :cusum-neg :regime-strength`,
  `:regime-flag :regime-last`), refreshes mu/alpha from sufficient
  statistics and carries per-source blocks (`:alpha :sa :ta`) by source id
  when a source link survives; existing node links are rebuilt from the new
  structure (`:parents :neighbors :children :sources :kinds`) so links are
  retained/added/dropped as the structure changes, new nodes/sources start
  fresh at prior (no stats leakage, no resurrection after drop/readd), and
  old arrays are not mutated; top-level `:unit` is carried. `:pooling` must
  be boolean. Core carries only generic node arrays and
  `:bin`/`:stats`/`:unit` top-level state; bnm-specific
  exposure/volumes live in the live routing state, and calibration/spread
  evaluation state stays in the adapter/evaluation workflow, not in
  holon.lattice.model.

Stage 2 D2 live ingestion (`scripts/bnm-ab/src/bnm_ab/live.clj`): reads
binned TSV source records with bnm.train's `bin-records`/`merged`/`bin-year`
semantics (empty bins included), tallies first-year volumes for the initial
`bnm.structure/build`, rebuilds the structure with the same `structure-opts`
at the same period boundaries (year change at a period boundary; every
period when `:every` is nil), reuses `bnm.series/observations` for
multi-source exposure EMA normalization (rate 0.08, scale 1000, active
sources averaged) with a lightweight routing/exposure/volume state kept in
sync across rebuilds, and creates the same origins/labels/horizons/seeds as
`bnm.train --every N` (period bins `(quot bin N)`, label
`t/date-str (* bin bin-days)`, horizon count of bins in the period,
`live?` eval-from/eval-to year check, model forecast `:seed p`). Dense zero
observation updates are the default, matching bnm.model's "every node learns
from every bin"; `:sparse? true` opts into `observe! :active` updates for
quiet-node skipping (documented semantic difference; no zero update and no
decay for inactive nodes). `run-train-stream` returns the model, routing
state, restructures, origins and optional forecast summaries.

Stage 2 D3 adds evaluation workflow parity:

- `holon.lattice.calibrate` gains bnm.calibrate-compatible period spread
  calibration alongside its existing online binary logistic calibrator:
  `probability`/`forget` options, `spread-factor`/`spread-factors`/
  `learn-spread`, `widen`/`widen-skewed`/`widen-sides`, `coverage-factor`/
  `learn-coverage`/`side-factors`/`learn-coverage-sides`, `shock-scale`/
  `shock-learning`/`learn-shock`, `widen-by`, `learn-by`. Spread is learned
  from resolved period forecast rows (`:level :channel :stratum :q10 :q50
  :q90 :actual`) and applied to sorted sampled period totals before scoring.
- `holon.lattice.eval` is bnm.eval-compatible scoring: escalation threshold
  (`escalated?` 1.5x last period and 0.04/horizon floor), log-normal tail
  `escalation-p`, peak-rate `stratum` (`:quiet`/`:low`/`:active`),
  `climate-rate`/`learn-climate`, `history-rate` (two pseudo-periods at
  prior), `add-history` (last 6 periods), `prepare-forecast` (wraps a holon
  `lat/forecast` with `:samples? true` plus explicit `:period :horizon :sims
  :ids :samples :kinds :channels :calibration :spread :spread-mode`;
  calibration/spread are supplied by the caller/state, not read from the
  core model), `rows` (history/stratum, persistence last period, mean of
  last 3 periods, sample CRPS of forecast and history, log-space CRPS/PIT,
  80% coverage, p-escalate/p-cal/p-clim/p-hist, escalated), `score`
  (`:rows :outcomes :scored :totals`), `outcomes`, `escalation-scores`
  (Brier raw/calibrated/history/climatology, ROC AUC, average precision,
  top-10 precision/recall per period, Monte Carlo standard error), `total-scores`,
  `aggregate`, `slim`, and scored-row disk I/O. Node kinds come from the
  prepared forecast's `:kinds` map (explicit `:kind`/`:kind-fn`/`:default`
  from core, annotated by the bnm adapter); no bnm ids or imports in core.
- learn-spread keeps q10/q90 log bounds (`lo`/`hi`) distinct from the
  spread factors (`klo`/`khi`) after a shadowing bug fix; a numeric formula
  test pins the sd/e2/v/decayed-prior values and spread-factor clamp, and
  parity exercises all spread modes. Full suite after D3 fix + D4: 204
  tests/13246 assertions (eval tests 6/79).

- `holon.lattice.track` implements bnm.track-compatible live scoring on a
  generic evaluation state map `{:model :calibration :spread :spread-mode
  :track}`: `baseline`, `outlook` (forecast rows with recent/expected/low/
  median/high/stratum/p-escalate/p-cal/p-clim/p-hist/bin/horizon),
  `register`/`registered?`/`period-eve?`, `observe` (accumulates period
  actuals, closes and scores the prior period at a new period's start,
  updates calibration/spread/climate/history/record; does not learn the
  model itself), `record`, `->part`/`<-part`. `bnm-ab.lattice-adapter` owns
  the concrete evaluation/calibration state: `eval-state` (model +
  calibration/spread/spread-mode/track), `prepare-forecast`, `learn-period`
  (augur probability calibration + period spread learning using bnm
  calibration options). `holon.lattice.model` remains generic and carries
  none of calibration/spread/track/exposure.
- Period workflow (`scripts/bnm-ab/src/bnm_ab/stage2d_eval.clj`,
  `run.sh stage2d-eval`): parity check against bnm.eval/calibrate/track on
  identical deterministic samples/context (480 rows across 5 periods and
  all four spread modes `:coverage :coverage-sides :sides :symmetric`;
  all fields/score/totals/outcomes/escalation scores, sequential spread/
  calibration/history/climate updates and direct `widen-by` arrays match;
  track register/observe/close record/calibration/spread/history/climate
  match bnm.track exactly), plus
  paired multi-step period runs with the bnm.train issued-before-outcome
  timing: 13-bin periods, horizon 13, sims 64, seed p, history accumulated
  from every pre-eval period (zeros for absent nodes), at each period
  boundary score the pending forecast with its origin calibration/spread/
  climate, update augur probability calibration + spread (`:coverage`) +
  climatology + history, then issue the next period's forecast. Stage 1b
  raw/normalized use bins 0..299 with eval origins at bin 208..286 (7
  periods; normalized bnm `:exposure` set to the current bin's e_t after
  forecast/around observe like bnm.series); synthetic uses a 25-node
  bnm.geo-kind hierarchy (countries/subregions/regions/world, dyads, actors)
  with scheduled per-period surges, 700 bins, eval origins 507..676 (14
  periods), worlds 1..12.

Stage 2 D4 adds lattice ModelStore serialization and driver cleanup:

- `holon.lattice.store` stores a holon lattice model through any
  holon.store/ModelStore (memory/file/sqlite): header part `{:format 1
  :config (dissoc config :kind-fn) :bin :stats :unit :pool (pool->data pool)}` and
  one row per node `{:id :level :links :data}`. `:links` is EDN
  `{:kind :parents :neighbors :children :sources :order}` (the resolved node
  :kind is stored so a runtime :kind-fn is not needed on load); `:data` is
  `store/encode-arrays-mixed` of all learned/state arrays: sufficient
  statistics and running means (`:h :obs :ybar :smu :tmu :sa :ta :kappa :sk
  :tk :loss-own :loss-ch`), derived/source parameters (`:prior :mu-share :mu
  :alpha :r :lam-own :lam :calib-pred :lam-ch :chsum`), dispersion `:disp`,
  exceedance/coverage calibration (`:cal-n :cal-pos :cal-scale :frac
  :res-hist :res-scale :res-total`) and CUSUM/regime state (`:cusum-pos
  :cusum-neg :regime-strength`, long arrays `:regime-flag :regime-last`
  decoded through store/decode-arrays-typed). `load-model` rejects unknown
  format, missing/extra array keys, shape mismatches, corrupt blobs and
  source-link mismatches, then refreshes mu/alpha from the restored
  statistics. `save-model!` writes header + all rows + deletes ids dropped
  from the structure (optional extra parts in the same transaction).
  Config :kind-fn is runtime-only and not serialized; node kinds are
  preserved explicitly. Calibration/spread/track evaluation state stays
  adapter-owned: `bnm-ab.lattice-adapter/save-state!` and `load-state` write
  and restore the `:eval-state` part `{:calibration :spread :spread-mode
  :track (track/->part track)}` alongside the model via the same store.
- Round-trip/continue tests in `test/holon/lattice/store_test.clj` (3 tests/
  39 assertions): bit-exact learned arrays including nonzero calibration,
  dispersion and CUSUM/regime state; identical forecasts; bit-exact
  continuation across further observations and restructure; file-store
  round-trip; dropped-node deletion; kind-fn model preserving resolved kinds;
  malformed format/blob/shape rejection. Adapter test 5/65 assertions covers
  `save-state!`/`load-state` round-trip of model + calibration/spread/track in
  memory and file stores and continuation. Driver cleanup removes dead
  workflow helpers and unused bindings while keeping the driver on adapter
  `eval-state`/`prepare-forecast`/`learn-period`.

## Shared frozen metrics (`src/bnm_ab/metrics.clj`)

Self-test throws on mismatch and passes:

- Poisson log score: `-log pmf(y; max(1e-12, mean))` via
  `augur.math/log-gamma`; checked y=0/1 lam=2 and pmf sum 1 over y=0..80.
- Exceedance Brier: `(p - 1[y>0])^2`.
- 80% coverage: `lo <= y <= hi` with the same 10/90 nearest-rank convention
  for empirical samples; holon uses its `:lo/:hi` arrays, bnm uses empirical
  samples with the same indices, baselines use the same sample convention.
- Empirical CRPS (sorted formula):
  `mean_i |x_i - y| - (1/n^2) sum_i (2i - n + 1) x_(i)` (0-based sorted
  samples); self-tested on degenerate, two-point and symmetric cases.
- Reliability/ECE: pooled 10 equal-width bins over exceedance probabilities,
  `ECE = sum_b (n_b/N) |mean-p_b - empirical_b|`.
- AUROC (ties 0.5), tie-aware AUPRC, precision/recall at 0.05, top-K
  precision/recall (K = true link count), decoy zeroed fraction (< 0.02).
- Link strength: maximum over target channels c of
  `sum_{scales s, source channels c'} alpha[c, j_src, s, c'] * sybar[c'] /
  max(1e-9, tybar[c])`, same array layout for both models.

## Stage 1a protocol (multi-world primary)

Primary result: 12 independent data world seeds `1..12`, fixed structure and
observation generator, base and changepoint streams regenerated per world
seed. One fixed forecast MC seed `[1]` per world, paired between holon and
bnm, sims 64. Eval window bins 500..699 after 500 burn-in bins; online
observations continue during eval after scoring. Ten online runs per world:
base-full holon/bnm, base-flat holon/bnm, base-clean holon/bnm, changepoint
holon/bnm, changepoint holon with CUSUM disabled (labelled), holon legacy-default
ablation (labelled; old share map + `:prior-weight 0.02`). `:reference` in `results/stage1a-multiworld.edn` is the same
protocol at world seed 12345. The earlier `results/stage1a.edn` (single world
seed 12345, forecast seeds 1..12, no CRPS) is retained as the pinned
seed-12345 reference from the previous harness commit.

Stage 1a world: 14 nodes (8 leaves, 4 mids, 2 regions), 6 channels; baseline
rates `[2.0 1.5 1.7 1.2 1.4 1.1]` scaled leaves 0.9 / mids 1.0 / regions 1.1.
Sequential lag-1 Poisson rates
`rate_t(n,c) = base(n,c) + sum_{l to (n,c)} w_l * y_src(t-1)` with 12
parent->child links (w 0.7), 5 sibling lateral links (w 0.5), self channel-0
link on every node (w 0.2). Full structure has 42 candidate directed links =
17 true + 25 decoy neighbour candidates; clean keeps only 17 true; flat
removes parents/children but keeps neighbours. Changepoint multiplies
`r/leaf3` channel 1 baseline by 3.0 from bin 500 (true post-shift mean 4.05).

## Stage 1b protocol (GDELT early subset, raw and normalized contracts)

Source: `/Users/yogthos/src/bayesian-news-model/data/bins/gdelt.tsv` (4.35 GB,
152.5M weekly records). Selection: bins `469..768` (300 bins, 1978-12-28 to
1984-09-23), extracted once with `run.sh stage1b-filter`: 1,739,437 records,
44 MB. Structure built once from first-52-bin volumes (bins 469..520) with
`bnm.structure/build` opts `{:max-dyads 80 :min-dyad-volume 500.0
:max-actors 20 :min-actor-volume 500.0 :max-pairs 10 :min-pair-volume 500.0
:max-provinces 0 :min-province-volume 1e9 :min-country-volume 1000.0
:neighbors 3}` -> 265 nodes (46 dyads, 1 pair, 87 rest, 20 actors, 87
countries, 18 subregions, 5 regions, 1 world; structure in
`results/gdelt-subset-structure.edn` and embedded with per-bin exposures in
`results/gdelt-subset-manifest.edn`). Channels 0..5 are bnm ontology
`[:verbal-coop :material-coop :verbal-conflict :protest :coercion :violence]`.

`stage1b-prep` produces two tensors for the same 265 nodes/channels over the
300 bins using `bnm.events/nodes` (337,764 nonzero entries each):
- `subset.raw.tsv`: raw weekly event counts. Both models get this identical
  tensor; bnm `:exposure` empty (`unit=1.0`), same direct-observe contract as
  Stage 0/1a; scored raw events per weekly bin.
- `subset.norm.tsv`: bnm.series normalization — per-bin source exposure EMA
  (`series/update-exposure`, rate 0.08) over the full GDELT early source,
  `e_t`; factor `1000/e_t`; normalized counts `y_t = raw_t * 1000/e_t`. Both
  models get the identical normalized tensors and score normalized y. For
  bnm, before observing bin t its `:exposure` is set to `{"gdelt" e_t}`, so
  `unit = 1000/e_t` matches production bnm.series during learning; forecasts
  for bin t are issued before observe with the previous bin's exposure
  `e_{t-1}` state (production ordering). holon receives the same normalized
  tensor (it has no exposure mechanism, so its Gamma*Poisson draws operate on
  normalized units as given); this contract tests the normalized target and
  bnm's production unit handling. No raw/normalized mixing occurs inside a
  contract.

Burn-in bins 469..668 (200), held-out eval bins 669..768 (100), 159,000
evaluation rows (265 x 6 x 100). Both contracts use two nested forecast MC
seeds `[1 2]` (paired between models and paired within baselines), sims 64;
distributional metrics aggregate 318,000 row-seeds, point log score over
159,000 rows (identical across MC seeds). Baselines on the same rows: persistence (last bin's count), 3-bin
mean, running climatology (expanding mean of all previous bins including
burn-in); their exceedance Brier, CRPS and 80% coverage use 64 Poisson draws
at the point mean with a deterministic RNG per MC seed, and their log score
is exact Poisson at the point mean. Metrics are reported micro, macro-log
(equal-weight per-series mean; identical numerically here because every
series is observed every bin and has the same row count), and by burn-in
volume terciles (low/mid/high,
530 series each; cutoffs recorded in the result EDN). High-volume series
dominate the absolute raw/normalized log score and CRPS means; strata tables
show this explicitly. Stage 1b is a single early window with a static
structure (no yearly restructure); full bnm.train --every 13 backtesting
remains Stage 3.

Caveat: raw contract bypasses bnm.series exposure normalization entirely;
normalized contract also feeds normalized fractional counts to holon's
Poisson forecast draws. Both are labelled side by side; neither is a claim
about full workflow parity.

## Reproduce

```bash
export BNM_DIR=/Users/yogthos/src/bayesian-news-model
scripts/bnm-ab/run.sh stage0
scripts/bnm-ab/run.sh stage1a-mw > /tmp/stage1a-mw.out
scripts/bnm-ab/run.sh report-mw scripts/bnm-ab/results/stage1a-multiworld.edn
scripts/bnm-ab/run.sh stage1b-filter
scripts/bnm-ab/run.sh stage1b-prep
BNM_AB_UNITS=raw BNM_AB_MC_SEEDS=1,2 scripts/bnm-ab/run.sh stage1b > /tmp/stage1b-raw.out
BNM_AB_UNITS=normalized BNM_AB_MC_SEEDS=1,2 scripts/bnm-ab/run.sh stage1b > /tmp/stage1b-norm.out
scripts/bnm-ab/run.sh report-1b scripts/bnm-ab/results/stage1b.edn
scripts/bnm-ab/run.sh report-1b scripts/bnm-ab/results/stage1b-normalized.edn
BNM_AB_HORIZON_MODE=synthetic scripts/bnm-ab/run.sh stage2d-horizon > /tmp/stage2d-syn.out
BNM_AB_HORIZON_MODE=raw scripts/bnm-ab/run.sh stage2d-horizon > /tmp/stage2d-raw.out
BNM_AB_HORIZON_MODE=normalized scripts/bnm-ab/run.sh stage2d-horizon > /tmp/stage2d-norm.out
scripts/bnm-ab/run.sh stage2d-live > /tmp/stage2d-live.out
scripts/bnm-ab/run.sh stage2d-adapter
BNM_AB_EVAL_MODE=parity scripts/bnm-ab/run.sh stage2d-eval > /tmp/stage2d-eval-parity.out
BNM_AB_EVAL_MODE=raw scripts/bnm-ab/run.sh stage2d-eval > /tmp/stage2d-eval-raw.out
BNM_AB_EVAL_MODE=normalized scripts/bnm-ab/run.sh stage2d-eval > /tmp/stage2d-eval-normalized.out
BNM_AB_EVAL_MODE=synthetic scripts/bnm-ab/run.sh stage2d-eval > /tmp/stage2d-eval-synthetic.out
scripts/bnm-ab/run.sh stage3-parity
BNM_AB_PARITY_MODE=slice BNM_AB_PARITY_BINS=52 BNM_AB_PARITY_FORECAST=1 BNM_AB_PARITY_SIMS=5 BNM_AB_DATA_DIR=/tmp/stage3-subset/bins scripts/bnm-ab/run.sh stage3-parity
BNM_AB_STAGE3_FROM=2023 BNM_AB_STAGE3_EVAL_FROM=2024 BNM_AB_STAGE3_EVAL_TO=2026 BNM_AB_STAGE3_SIMS=100 BNM_AB_STAGE3_HOLD_SCORED=0 BNM_AB_DATA_DIR=/tmp/stage3-subset/bins BNM_AB_STAGE3_TAG=q-subset-parity BNM_AB_STAGE3_OUT=/tmp/stage3-holon-subset-parity.edn scripts/bnm-ab/run.sh stage3-real
BNM_AB_STAGE3_SUMMARY=/tmp/stage3-holon-subset-parity.edn BNM_AB_STAGE3_BNM_RUN=/tmp/stage3-bnm-run/data/runs/q-subset scripts/bnm-ab/run.sh stage3-report
scripts/bnm-ab/run.sh stage3-real-test
```

`BNM_AB_WORK` defaults to `scripts/bnm-ab/stage1b-work`; `BNM_AB_WORLDS` and
`BNM_AB_REFERENCE=1` control the Stage 1a multi-world runner (`stage1a-mw`
runs worlds 1..12; reference included in pinned run).

## Perf Round 2

Perf Round 2 keeps model semantics bit-identical while moving the lattice hot
loops into native regions (`holon.lattice.kernels`, pure references and
bit-exact tests in `kernels_test.clj`) and removing allocation/order
bottlenecks: sparse predict-issued fusion, calibration/dispersion kernel,
precomputed multi-step rate steps with batched history/totals, native
histogram/calibrated-p forecast paths, min-heap topological order, branch-light
prior fill, and single-refresh restructure. Scale bench lives in
`holon.bench.lattice`; results/targets are in `docs/PERF.md`. Also fixes two
adapter bugs found in verification: `live.clj` `run-train-stream` used an
unbound `y0` (now binds it), and core `restructure` carried `:cal-pred`
instead of `:calib-pred` (now preserved and tested). Stage 2 D2 live parity,
D3 eval parity (480 rows/all four spread modes/track), adapter tests,
Stage 1a multiworld hash, and Stage 1b raw/normalized hashes are unchanged.
Perf Round 2b adds cached closure/flat packing for sparse observe (with a pure
Jolt fallback for small active closures) and `bench/scripts/compare-trees.sh`
for reproducible interleaved old-vs-new comparisons from clean git archives;
details and measurements are in docs/PERF.md.

Follow-up fixes from reviewer verification: `live.clj` `run-train-stream` is
now covered by an adapter test that asserts `:initial-year` / `:initial-nodes`
and a non-empty trained model. TM handles now carry a shared generation cell
(marked stale on compute/compute-pair/kill-cells!, fresh on checkpoint load)
so reusing a stale TM after a mutating call throws ex-info immediately instead
of walking cyclic connection links; reset keeps the shared cell for inference
copies and a learning reset invalidates both handles. Connection maps carry
the same guard in `holon.columns.connections`: every mutating entry point
checks the cell, paths returning a new map (capacity growth, segment/synapse
creation and destruction) invalidate the old cell and hand back a fresh one,
in-place updates keep it, readers do not check, and checkpoint decode gives
fresh cells to both TM connections and the spatial pooler. The spatial pooler
stale-handle repro now throws instead of hanging, the returned handle keeps
learning, and inference reads through the old handle remain allowed. Tests
cover stale TM/SP learning rejection and fresh-handle continuation.

## Stage 3 real-data driver

`run.sh stage3-real` runs `bnm-ab.stage3-real` over a GDELT weekly slice or
the full stream with the `bnm.train --every 13` protocol: first-year volumes
structure, normalized bnm.series observations, yearly restructure at period
boundaries, issued-before-outcome forecasts, online spread/calibration and
climate/history updates, split by dev (<=2024) / confirm (>=2025). Period
history accumulates every period including pre-eval warmup like bnm.train
(fixed after the first subset run dropped 20240125); writes period-scored
files and an EDN summary. `run.sh stage3-report` compares the holon
summary/scored rows against a bnm.train run directory over the same period
labels with per-period row counts (all and scored rows, holon alongside bnm),
pooled escalation scores, paired period bootstrap for Brier skill/top-k and
pooled totals from the bnm report vs holon totals-map (bnm's tenths-scaled
PIT values are normalized to proportions). A bounded pre-registered subset
(2023-2026 slice hash 26093e77b65f7ae0e187db5d0d2da469650ca4729bbfd0f9c9a195eddc6e6499,
2024 dev / 2025-26 confirm, 100 sims, 11 scored periods) was used for the
historical pre-parity baseline (`results/stage3-bounded-report.txt`,
`results/stage3-bounded-bnm-report.txt`) and the corrected reference-equivalent
run (`results/stage3-bounded-parity-report.txt`,
`results/stage3-bounded-parity-diag.txt`). Root-cause parity fixes and the
verdict are documented in docs/BNM-AB-RESULTS.md; full 2000-2024 dev remains
unrun because of the measured ~2h+/model ceiling. The bnm baseline lane is
reproducible without touching the bnm checkout via
`run-bnm-baseline.sh` and `stage3_bnm_baseline.clj` (same v4-q config; run
dir under BNM_AB_BNM_WORK/data/runs/<name>). Paired bootstrap win fractions
use P(holon better) with metric direction applied. `run.sh stage3-diag`
reads the `:diagnostics` section of holon summaries (q50=0 fraction and
forecast mean/q50/q90 vs actual by kind and volume stratum) and the bnm
rows/*.tsv files. `BNM_AB_STAGE3_HOLON_EXTRA` is an EDN map merged into the
holon config and recorded in the summary contract (used for the historical
matched `:shock {:sd 0.4 :volume 20.0}` arm).

`run.sh stage3-parity` runs `bnm-ab.stage3-parity`: it builds
`holon.lattice.model` and `bnm.model` from one structure and the shared
reference config, feeds identical observation maps bin by bin (synthetic
mode: fixed small hierarchy and seeded random counts; slice mode: real GDELT
first-year structure, first N bins, unit = scale/sum(exposure), yearly
restructure), and compares per-node/channel `mu alpha ybar lam disp kappa
mu-share prior h lam-own lam-ch loss-own loss-ch chsum` at rel 1e-6 /
abs 1e-9. With `BNM_AB_PARITY_FORECAST=1` it also compares horizon-13
forecast samples/moments (mean/sd/q10/q50/q90/p-any). Committed output:
`results/stage3-core-parity.txt`.

Parity fixes and defaults: structure normalization preserves explicit
`:parents`/`:children` order (bnm structures are asymmetric and source order
determines forecast RNG draws) and infers only a missing side; core defaults
are reference-equivalent (`:alpha-l1 0.0`, `:prior-normalize :total`,
`:disp-update :constant-rate`, `:disp-rate 0.02`, `:forecast-mode :posterior-nb`)
with the old behaviours opt-in (`:alpha-l1 > 0`, `:prior-normalize :kind`,
`:disp-update :adaptive-rate`, `:forecast-mode :per-channel`). `observe!` accepts
`{:unit u}` (positive finite, default 1.0) used by the reference dispersion
floor/update and kappa prior weight; `restructure` and `holon.lattice.store`
preserve `:unit`. `live/observe-bin` passes
`unit = scale / sum(exposure)` exactly like `bnm.model/unit`.
`bnm-ab.lattice-adapter/default-config` explicitly pins the historical
pre-parity Holon options for Stage 1/2d callers so those pinned artifacts
reproduce unchanged. The Stage 3 driver's `holon-config` maps the full
reference config (no L1, total prior normalization, reference dispersion and
forecast sampler, cusum off, shock/param-uncertainty/bottom-up from the
reference config) and records `:reference-config` in the summary. Two driver
bugs were found and fixed while closing parity: period history now
accumulates every period including pre-eval warmup, and the boundary branch
no longer skips the first bin of each period (it keeps the current stream bin
so the observation branch still sees it, matching bnm.train's re-cons).
Earlier pre-parity artifacts predate these driver fixes.

Generality and defect fixes folded into the same commit: engine keywords are
semantic (`:disp-update :constant-rate|:adaptive-rate`,
`:forecast-mode :posterior-nb|:per-channel`); model `:channel-names` is
optional config (omitted channels fall back to generated `:chN` names) and
the adapter supplies the ontology channel names. `holon.lattice.eval` and
`holon.lattice.track` take channels, escalation channels, scored kinds, kind
order, outcome-excluded levels, thresholds, history length, top-k, level
names and levels as options with generic defaults (generated `:chN` channels,
all kinds/channels, first-seen kind order, level names derived from model
nodes, non-leaf levels); `bnm-ab.lattice-adapter/eval-options` supplies the
ontology values for parity. `holon.lattice.model` forecasts in
child-before-parent `:order` for simulation and multi-level bottom-up;
`observe!` validates `:unit`. `holon.store` mixed-array encoding writes
non-empty long arrays as type-tagged int64 payloads (negative length marker)
so all int64 values round-trip bit-exact while legacy double-encoded blobs
still decode. Agent fixes: attention new-item LTI above the forget floor and
empty-focus feature fallback, Hebbian updates each unordered pair once,
unified reset clears pending forecasts, and the agent loop steps modulators
from drives/reward/competence and applies resolution/competence/
selection-threshold/activation to policy temperature, learning rate and
attention budget when `:modulators` is supplied. Stage 3 closes the pending
period at end-of-stream through `close-period` (complete final periods are
scored, partial periods are flagged in `:incomplete-periods` without
scoring) and `pooled-totals` weights per-period metrics by row count
(sum(n*metric)/sum(n)) with PIT counts. `holon.layout-test` now also forbids
hard-coded domain ontology literals in `src/holon`.

## Repository layout

`src/holon` is engine-only: benchmarks moved to `bench/src/holon/bench`
(namespaces unchanged, `-A:bench` / `-A:bench-test` aliases) and their scripts
to `bench/scripts/`; `holon.layout-test` enforces that src files require only
src namespaces and do not mention benchmark/project namespaces. Docstrings that
named the reference news model were made generic; the pinned hashes below
reflect those byte changes. scripts/bnm-ab stays in place until Stage 3 is
complete.

## Pinned sha256 hashes (current)

Stage 1a multiworld result has `:ms` timing keys stripped so it is
reproducible (timings still print to stdout during a run). Stage 2 D2/D3
live and eval results contain machine-dependent timings only in
stage2d-live.txt.

```
3d9d4a9b74b5fcec413a336dc3c03f2a6718c3783da0e10b64c322e2e527e8da  src/bnm_ab/stage2d_horizon.clj
c57050e62517ed2a30f0a7baef64850438b00c6b8891cdf10df6521c882fb4f6  results/stage2d-horizon-normalized.txt
2c660da75152ef3ff75e0fa4ccf270d96471e08018f9cf5119ac030b7b0a93e8  results/stage2d-horizon-raw.txt
0d90c7f2fec845344f1847d0f7766f2d570177665db0acc6beaed796cd16b8ae  results/stage2d-horizon-synthetic.txt
d8268714d10d3f02dedfc9ee20bbf0f3f10dfc503b76c5d822f64cb4c645e890  holon/src/holon/lattice/model.clj
3851445abf8deeab3d2d15fbdc97398f5c861d116d190fd4b5152158d13e9392  holon/src/holon/lattice/kernels.clj
d84ca6cf21399583439b70c3a7c9e3d7743bdd2b589e25ff2996ffc38939b021  holon/bench/src/holon/bench/lattice.clj
d6a9969b2af78410abef7a55da7bfb34f15a0e5b4c67e1e5bc996cd17c94ed2c  holon/test/holon/lattice/kernels_test.clj
4158ad202f28d0fce21820f6e7c790b79fd31763e59f9270b9dfbe08ab2ff35c  holon/test/holon/lattice/model_test.clj
4b52007195d2cdefc02c5bd7fb1fdebeffbf46060b4c5885486ab8d9f54c2427  holon/src/holon/lattice/calibrate.clj
ee119511f16887741c707f87cae56847846c979a53f7615077a60def5d0c3b6d  holon/src/holon/lattice/eval.clj
c56e5692c155b34f34668bcb279a287fe83b3d0cf5c1270abd6a70fd1e754189  holon/src/holon/lattice/track.clj
37bdf18824c14081a71e61e7a738d82d6e4c37b7e7a1b08ad820ca8a8ecded1e  holon/src/holon/lattice/store.clj
484b19b6732d66282b12a7d46e6535491c95ff90b53b4b379722831c2c820528  holon/test/holon/lattice/eval_test.clj
9145af6b3bcb4dc2ef281a3514270882dc4ce4c20c6b4e340b84c4db9301ab69  holon/test/holon/lattice/store_test.clj
a999d4e11fc54e9322480b63d14d0393b268e0612334545b26155b5c2e8e996d  src/bnm_ab/lattice_adapter.clj
8466ccffff82c318b4e7e41d16cb7604ff6fe29f1c22bcd92df7165b76a38faa  src/bnm_ab/lattice_adapter_test.clj
5fc581ac773ec326389bc3c9050e2803782bd718c29e81bff7c983e4300c20e4  src/bnm_ab/live.clj
886e4640ac33ff8bf08ef48d713cbec3a30fbf3f08337b0fd0857acdfdfd96a5  src/bnm_ab/stage2d_live.clj
3285bc73686641a52e1287b510922d7baec1914a597681dfe5ebc0031b318d80  src/bnm_ab/stage2d_eval.clj
91cf363fb33e9e62afb9eeff6b5a3ec234fe4e4ccd84d14a2e1094c56aa906dc  results/stage2d-live.txt (timings machine-dependent)
4c8c9316642122ef499b0cb42ba3b6eefa68c61fa42e89746a23aa1f5ed8084d  results/stage2d-eval-parity.txt
b401671be53aff257b81ae1e30afd22baf339a54fd9afcbc8ef282206860f553  results/stage2d-eval-raw.txt
ae93fc2d2883754818a744297a0053edccd8bee35aa3da139bdbfd4f950b58b1  results/stage2d-eval-normalized.txt
c82e6825e48ddf0cee7b8f2f93b98969756761875d4ac2c9f3122a781e9e04bd  results/stage2d-eval-synthetic.txt
0b2a8409ec6d761b62267aac0f46f14dda0951492be7ae2a1df566b5267fb36e  run.sh
62524e828a34698301dbddb4e3c3c03a310392d3b3d1916566835d1853155c31  src/bnm_ab/stage3_real.clj
a7d4b7be5c80422bbbb2e666e21333ca271b0fc6d892e177193319e84a8a1001  src/bnm_ab/stage3_report.clj
76264fd2924d739bc0e3bbeee0fd3d0d3c19c793685769c2690598493f546063  src/bnm_ab/stage3_diag.clj
dad68ef9f6e0f8a5c210d62f34f944e5ddceb7af74f43125edcde2616d3c2d4e  src/bnm_ab/stage3_parity.clj
5ecca6a3f581e69fec41214b58e8eaf0b4b8ee117245bb94ab95f748896b3ae5  results/stage3-bounded-bnm-report.txt
11a00619fa9aa019a88376031d3bdbc582f7c2ade743821b9f0f0d1923467702  run-bnm-baseline.sh
234a28ba04eb6f124117c6cc364b613df0a9424c64e9a4a23b7934334915d80c  stage3_bnm_baseline.clj
6ce570a90f9a817f5cd4e7941508af32cd2a720acf3bfa688b8cbbbbac9a6464  results/stage3-bounded-report.txt
d2a69d2e2d706592857bf44494b4c27de53928b953bd885b9b99f0119c5184bb  src/bnm_ab/adapter.clj
eb27ff0c96d8a92fe83d99be9d46631b62ed4a2865a08b835d1a9c85027e89b7  src/bnm_ab/metrics.clj
0f20becfd4038e968ff0eccdd21d9b4593269ab4106c1cc5df2b98c5cd9834ad  src/bnm_ab/report_1b.clj
7d7678faaaeebc612b0a1193414f580cf4ecb2b35165e0590ecb3bc7430b8963  src/bnm_ab/report_mw.clj
435e307759294db04c4778489b98054430552c2d2bd611fe6b5923a2dfb9cf20  src/bnm_ab/report.clj
e73bc97ee46a11c1c23a38db9187bc205833546b7eb8987d42db5a43d133a98d  src/bnm_ab/stage0.clj
2a8816607e68bfdaae908ddd49cdb3d6e198602e910962e6dc94b7524c9997dc  src/bnm_ab/stage1a_mw.clj
57931b125a2606dc13d190d4890b71a42f5f85403dcc3bae8c2ace473b9a3651  src/bnm_ab/stage1a.clj
5c89f6938c26f911075f33e9a13d9dac85b5b524f3a313a9671a2a7e4b07012f  src/bnm_ab/stage1b_prep.clj
ba6c65696d862c3163af1cd6d35dd17aa226a36ac8c5ceaf4418840f7b8cea18  src/bnm_ab/stage1b.clj
62e18e0e80d9142f0f34b00b8834995516633f30b91844ab72bc9a2f6594a114  src/bnm_ab/world.clj
ec556004f46d1a5229f9ab1cee80f067cbf439d9f7a98df623bd8d51a47b751d  results/stage0.txt
b13af5815e6476be1bc55e52c8252cfc0e8d31cd87ddbc13dd5d253e9bd29485  results/stage1a.edn (pinned seed-12345 legacy reference)
38b4eb62cd3c1e9ea303405e865eda53874138a629a388842caf547ff8a98cc2  results/stage1a-multiworld.edn
c23501823cf5942fcb13b62dc90238fcb79acdf9d238827846354e88bac491e5  results/stage1b.edn (raw, 2 MC seeds)
1aefe3df6eccb3c709944c4f00d3c286257c011a66fa4700b92ed11a7c25d17e  results/stage1b-normalized.edn
e43a090111426bc3e2f4728d4d9be46e50c8549cd5cbd499b27babd7afdce00c  results/gdelt-subset-manifest.edn
84221aaf075e004c08b5032879acbef4ced42fd65673fdd417dab8ca420d698d  results/gdelt-subset-structure.edn
186bf4ee3253e7a346a114b1db5667f9229e7977a4ebd8a94d77933a1927c17b  early GDELT extract bins 469..768
ccebca840c3dd538941608f117b66097099c59421a762f4b7bbaf93691672f73  subset.raw.tsv
b9c007fb46812202151ab2be40f78e01e997c95295c037073ae3c7af345e9937  subset.norm.tsv
7558571a2ee62b8e959f5348dc516681d58afeb1680410c6a407b2fc5cfe8980  src/bnm_ab/stage3_real_test.clj
35bc98437f778ff0661a7fe44f1638ae41a423bc645203cd7a6f58bf81db8139  results/stage3-core-parity.txt
5687ebe7f3812a8e54e572862930e52d47ec680f5ba7b6ce79d430a524174390  results/stage3-bounded-shock-report.txt
acd6a8e55370dfe6c222f290c4d90ce2d27f5fa5d97d78514112a15d4890828a  results/stage3-bounded-parity-report.txt
49f399e09084f028f32cfdbea644b43d3a41d2eef5e4858f6aa4a80d10543bf1  results/stage3-bounded-parity-diag.txt
9c402534cfa9dba6e47b339e61a16fa656869c2f72393354954303ccf42fb57e  holon/test/holon/layout_test.clj
035715c7c0383db653bd12096bb6c7e534d0d34088ca2352922507d5bafb44b3  holon/src/holon/store.clj
36e1ae8f50ac9968c4f754dceb3793ddbe12c9615eaabb69e08d8181ead379bd  holon/src/holon/store/sqlite.clj
```
