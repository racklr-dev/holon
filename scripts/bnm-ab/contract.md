# bnm A/B Stage 0 contract note

Scope: memoryless comparison of `bnm.model` (bayesian-news-model) and
`holon.lattice.model` on identical structures/observations. `bnm.model`, not
`bnm.lattice`, is the target. No files under `/Users/yogthos/src/bayesian-news-model`
were modified (checkout HEAD `830dcd2dba67add332a7e093e84d22f1fabce5fc`).
The scratch work directory was
`/private/var/folders/4k/wgb_1w3d2_33wp4fq1j1my580000gn/T/opencode/bnm_ab/`;
the committed copy lives under `scripts/bnm-ab/`.

## Structure

Same shape for both models:

```clojure
{:nodes [{:id :level :parents :neighbors :children} ...]}
```

The 14-node synthetic hierarchy (8 leaves, 4 mids, 2 regions) is passed as the
same structure to `bnm.model/create` and `holon.lattice.model/create`. Node ids
begin with `r/`; `bnm.geo/kind` classifies them as `:region`, so bnm's default
`:bottom-up #{:country}` does not special-case the synthetic parents (parent
forecasts use each model's learned blend). All candidate links (parents and
neighbours) are explicit in `:parents`/`:neighbors`; the structure is ordered
bottom-up (leaves, mids, regions).

### Configs verbatim (defaults, no per-dataset tuning)

holon `holon.lattice.model/create` with `{:channels 6}` (merged config):

```clojure
{:channels 6 :decays [0.5 0.93] :forget 0.98 :level-discount 0.95
 :prior-weight 0.02
 :share {:mu 0.5 :self-same 0.1 :self-cross 0.01
         :parent-same 0.2 :parent-cross 0.002
         :neighbor-same 0.4 :neighbor-cross 0.001}
 :scale-split [0.85 0.15] :max-growth 20.0 :max-branching 0.95
 :blend-forget 0.95 :alpha-l1 1.0
 :cusum-enabled false :cusum-warmup 10 :cusum-k 0.5 :cusum-h 8.0
 :cusum-forget 0.85 :cusum-level-discount 0.3 :cusum-decay 0.85}
```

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

The one labelled parameter ablation in Stage 1a replaces only holon's
`:share` map with bnm's share map; it is reported separately from the base
config.

## Observations and units

Both models receive the identical observation tensor per bin:

```clojure
{node-id (double-array C)} ; C = 6, raw weekly Poisson counts
```

The same `double-array` values are passed to both `observe!` calls, same bin
number and order. holon takes raw counts natively. bnm's `bnm.series`
normalization (`:scale`/`:exposure`) is bypassed by calling
`bnm.model/observe!` directly with an empty `:exposure` map; therefore
`bnm.model/unit` is 1.0 and `:scale` does not rescale observations or forecast
draws. Both models' predicted means, exceedance probabilities, intervals and
scored `y` are in raw counts per bin. Verified on the Stage 0 stationary
one-node stream (see `results/stage0.txt`): bnm unit 1.0, holon raw counts;
predicted means track channel rates for both models.

## Forecast timing and metrics

All forecasts/predictions for bin `t` are issued from state before bin `t`'s
outcome enters either model:

- holon point mean: `predict-rates` before `observe!`; forecast summaries:
  `lat/forecast {:sims S :seed seed}` before `observe!`.
- bnm forecast summaries: `bnm.model/forecast {:horizon 1 :sims S :seed seed}`
  before `observe!`; bnm point mean is the node `:lam` array, which
  `bnm.model/observe!` fills from the pre-update state at the start of the
  call, read immediately after `observe!` and before learning changes any
  prediction (verified by code read and deterministic behavior).
- Shared `sims = 64` for both models. holon's internal `:mean`, `:p-any`,
  `:lo`, `:hi` are used; bnm's empirical samples (horizon 1 totals) are
  reduced with the same definitions: sample mean, fraction `> 0`, sorted
  indices `(quot n 10)` and `(quot (* 9 n) 10)` for 10/90 quantiles.

Frozen metric functions in `src/bnm_ab/metrics.clj` (self-test throws on
mismatch; passes):

- one-step Poisson log score: `-log pmf(y; max(1e-12, mean))` using
  `augur.math/log-gamma`; verified against `y=0,lam=2 -> 2`,
  `y=1,lam=2 -> 2-log 2`, and pmf sum `1` over `y=0..80` at `lam=3`.
- exceedance Brier: `(p - 1[y > 0])^2`; checked on known `p/y`.
- 80% interval coverage: `1` when `lo <= y <= hi`; bounds on known array and
  coverage checked; `p-any`/sample mean checked.
- reliability/ECE: pooled 10 equal-width bins over exceedance probabilities,
  `ECE = sum (n_b / N) * |mean-p_b - empirical_b|`; checked on a known case.
- AUROC (ties 0.5), tie-aware average precision (AUPRC), precision/recall at a
  fixed score threshold, top-K precision/recall (K = number of true links),
  decoy zeroed fraction (fraction of decoy links below a threshold);
  self-tested on perfect/tied ranked lists.
- link strength (same formula for both models): for directed candidate
  `src -> target`, take the maximum over target channels `c` of
  `share_c = sum_{scales s, source channels c'} alpha[c, j_src, s, c'] *
  sybar[c'] / max(1e-9, tybar[c])` from the final model's `:alpha`, `:ybar`
  (same array layout in both models). Frozen before the Stage 1a run; no
  per-model scaling or sign changes.

## Seeds and evaluation window

The synthetic structure and observation stream are deterministic (data RNG
seed 12345). Eval seeds `1..12` are paired between models and vary only the
Monte Carlo forecast seed (`lat/forecast`/`bnm.model/forecast`), matching the
protocol's deterministic structure/obs rule. Learning/link metrics are
therefore identical across eval seeds (spread 0); forecast summaries and
paired Brier/coverage vary across eval seeds. Online burn-in is 500 bins;
held-out eval window is bins `500..699` (200 bins), scoring one-step forecasts
before each outcome while the online models continue observing outcomes after
scoring.

## Stage 0 stationary sanity

One self-only node (`r/solo`), 6 channels, stationary Poisson rates
`[2.0 5.0 10.0 1.0 0.5 20.0]`, 300 burn-in / 200 eval bins, data seed 42,
`sims=64`. Both models see identical data; full output is in
`results/stage0.txt`. Summary:

| channel | y mean | holon point | holon fc mean | bnm point | bnm fc mean |
|---:|---:|---:|---:|---:|---:|
| 0 | 1.880 | 1.890 | 1.900 | 1.927 | 1.935 |
| 1 | 5.135 | 5.131 | 5.104 | 5.274 | 5.241 |
| 2 | 10.290 | 10.245 | 10.263 | 10.460 | 10.437 |
| 3 | 1.000 | 1.004 | 0.992 | 1.020 | 1.021 |
| 4 | 0.455 | 0.468 | 0.467 | 0.472 | 0.481 |
| 5 | 19.825 | 19.882 | 19.888 | 20.400 | 20.359 |

holon log score/Brier/coverage `1.9365 / 0.1046 / 0.888`; bnm
`1.9508 / 0.1074 / 0.948`. Both predicted means track the rates in the same
units.

## Stage 1a synthetic world

14 nodes: 2 regions (`r/reg0-1`), 4 mids (`r/mid0-3`), 8 leaves (`r/leaf0-7`),
6 channels. Baseline rates `[2.0 1.5 1.7 1.2 1.4 1.1]` scaled by node level
(leaves 0.9, mids 1.0, regions 1.1). Bins generated sequentially from

```
rate_t(n,c) = base(n,c) + sum_{l: target=(n,c)} w_l * y_source(t-1)
```

with 17 planted cross-node links: 12 parent->child links (weight 0.7, one per
node's hierarchy edge), 5 sibling lateral links (weight 0.5), plus self
excitation on channel 0 of every node (weight 0.2). Candidate structure has 42
directed links: those 17 true links plus 25 decoy neighbour candidates (reverse
sibling directions and cross-branch/cross-level pairs); clean structure has
only the 17 true links; flat structure removes `:parents`/`:children` but keeps
neighbour candidates. Changepoint variant multiplies `r/leaf3` channel 1
baseline by 3.0 from bin 500 (true post-shift mean 4.05); structure is the full
structure. Base and changepoint streams share data seed 12345; bins before 500
are identical.

## Reproduce

```bash
BNM_DIR=/Users/yogthos/src/bayesian-news-model scripts/bnm-ab/run.sh stage0
BNM_DIR=/Users/yogthos/src/bayesian-news-model scripts/bnm-ab/run.sh stage1a > /tmp/stage1a.out
# extract the line after ===RESULT=== to stage1a.edn, then:
scripts/bnm-ab/run.sh report scripts/bnm-ab/results/stage1a.edn
```

Pinned hashes (sha256):

```
488f2592f4279d248369d0b274b69cb47e53552859920a67f97ad097f3be82be  adapter.clj
1467379e934bb03042f42c27060f4fb40cab81a128750e6271b541e4584647a2  metrics.clj
b168aa4a02f954170097756a4e475c7e55f494979f2dfa1f30f1657b9e509082  report.clj
6f09b0299fdf928d040c8c892d6f98452e0cea2fa15c26d63d29f5ae82396d79  stage0.clj
57931b125a2606dc13d190d4890b71a42f5f85403dcc3bae8c2ace473b9a3651  stage1a.clj
62e18e0e80d9142f0f34b00b8834995516633f30b91844ab72bc9a2f6594a114  world.clj
b13af5815e6476be1bc55e52c8252cfc0e8d31cd87ddbc13dd5d253e9bd29485  results/stage1a.edn
ec556004f46d1a5229f9ab1cee80f067cbf439d9f7a98df623bd8d51a47b751d  results/stage0.txt
```
