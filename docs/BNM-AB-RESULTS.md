# bnm.model A/B: Stage 0 contract, Stage 1a multi-world, Stage 1b GDELT subset

Target: `bnm.model` (the weekly online event-count model), not `bnm.lattice`.
No files under `/Users/yogthos/src/bayesian-news-model` were changed (checkout
HEAD `830dcd2dba67add332a7e093e84d22f1fabce5fc`). Harness, raw results,
manifest and report output are committed under `scripts/bnm-ab/`; verbatim
configs, metrics, subset selection and hashes are in
`scripts/bnm-ab/contract.md`.

## Commands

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
```

`BNM_AB_WORK` selects the Stage 1b work directory (default
`scripts/bnm-ab/stage1b-work`, scratch data not committed). The old
`scripts/bnm-ab/results/stage1a.edn` (single world seed 12345, forecast MC
seeds 1..12, pre-CRPS harness) is retained as the pinned seed-12345 reference;
the multi-world result includes a fresh seed-12345 reference with CRPS in its
`:reference` map.

## Stage 0 contract sanity

One self-only node, 6 channels, stationary Poisson rates
`[2.0 5.0 10.0 1.0 0.5 20.0]`, 300 burn-in / 200 eval, data seed 42, sims 64.
Both models see identical raw-count observation tensors; bnm `:exposure` is
empty so `bnm.model/unit = 1.0`, matching holon raw counts. Predicted point and
forecast means tracked every channel's rate (y means
`1.880/5.135/10.290/1.000/0.455/19.825`; holon point
`1.890/5.131/10.245/1.004/0.468/19.882`; bnm point
`1.927/5.274/10.460/1.020/0.472/20.400`). Shared metric self-test passes
(Poisson log score/pmf sum, exceedance Brier, interval bounds/coverage,
empirical CRPS degenerate/two-point/symmetric cases, AUROC/AUPRC/tie handling,
precision/recall and top-K/zeroed link metrics, ECE). Exact output is in
`scripts/bnm-ab/results/stage0.txt`.

## Stage 1a multi-world planted hierarchy

Primary run: 12 independent data worlds with seeds `1..12`, same deterministic
structure (`full`: 14 nodes, 6 channels, 17 true links = 12 parent->child
weight 0.7 + 5 sibling lateral weight 0.5, self channel-0 weight 0.2, plus 25
decoy neighbour candidates; `clean`: true links only; `flat`: parents/children
removed). For each world seed, base and changepoint observations are
regenerated from that seed (700 bins; burn-in 500, eval 500..699; changepoint
multiplies `r/leaf3` channel 1 base by 3 from bin 500). Per world, one fixed
forecast MC seed `[1]` is paired between models (sims 64); this respects the
protocol choice of one fixed nested seed per world. Ten online runs per world:
base-full/flat/clean holon+bnm, changepoint holon+bnm, optional labelled
changepoint holon+CUSUM and labelled holon share-only ablation. A fresh
seed-12345 reference uses the same protocol. The previous pinned single-world
`results/stage1a.edn` (forecast seeds 1..12, no CRPS) is kept separated.

Holon `forecast` gained `:samples? true` (default false output unchanged):
each node map additionally has `:samples`, C double arrays of the exact
Gamma*Poisson draws used for mean/lo/hi. CRPS uses the empirical sample sorted
formula `mean_i |x_i-y| - (1/n^2) sum_i (2i-n+1) x_(i)` on both models'
same 64-sample one-step forecasts; metric self-tests pass and `forecast`
samples/default identity is tested in `test/holon/lattice/model_test.clj`.

### Link recovery across 12 worlds (final model; mean ± sd)

Link strength = max over target channels of learned source share of target
typical rate (same formula both models); `P@top17` is precision/recall among
the 17 top-scored links; `zeroed<0.02` is decoy share below 0.02.

| model/config | AUROC | AUPRC | P@top17 | zeroed<0.02 | true mean | decoy mean | decoy max |
|---|---:|---:|---:|---:|---:|---:|---:|
| holon base (Stage 2 C defaults) | 0.805 ± 0.058 | 0.797 ± 0.060 | 0.691 ± 0.062 | 0.973 ± 0.036 | 0.0205 ± 0.0075 | 0.0062 ± 0.0011 | 0.0208 ± 0.0097 |
| bnm base | 0.776 ± 0.045 | 0.760 ± 0.060 | 0.686 ± 0.046 | 0.620 ± 0.075 | 0.0307 ± 0.0027 | 0.0200 ± 0.0010 | 0.0356 ± 0.0057 |
| holon legacy-default ablation (labelled) | 0.527 ± 0.084 | 0.520 ± 0.086 | 0.451 ± 0.104 | 0.000 ± 0.000 | 0.1191 ± 0.0297 | 0.0939 ± 0.0138 | 0.2593 ± 0.0650 |

Paired holon - bnm per world: base-full AUROC `+0.0286 ± 0.0826` (holon higher
on `8/12` worlds), AUPRC `+0.0373 ± 0.0849` (10/12), P@top17 `+0.0049 ± 0.0920`
(higher 4/12), zeroed fraction `+0.3533 ± 0.0884` (12/12), decoy mean
`-0.0139 ± 0.0016` (holon lower all 12), true mean `-0.0102 ± 0.0058`
(holon lower 11/12; conservative shares). Legacy-default ablation vs bnm:
AUROC `-0.250 ± 0.104` (0/12), AUPRC `-0.239 ± 0.107` (0/12), P@top17
`-0.235 ± 0.109` (0/12), zeroed `-0.620 ± 0.075` (0/12). Stage 2 C keeps the
Stage 2 A link recovery lead (AUROC/AP ahead on most worlds, P@top17 edge,
97% decoys zeroed); adaptive level/CUSUM costs a small amount of link AUROC
(.805 vs .809) while closing changepoint recovery below.

### Held-out one-step metrics across 12 worlds (mean ± sd)

`log` is Poisson log score from point mean, `brier` exceedance Brier,
`crps` empirical CRPS, `coverage` 80% interval coverage, `ece` pooled
exceedance reliability error.

| run | log score | Brier | CRPS | coverage | ECE |
|---|---:|---:|---:|---:|---:|
| base-full holon (Stage 2 C defaults) | 1.62937 ± 0.00530 | 0.16334 ± 0.00137 | 0.75752 ± 0.00478 | 0.8026 ± 0.0033 | 0.0282 ± 0.0018 |
| base-full bnm | 1.63699 ± 0.00515 | 0.18108 ± 0.00192 | 0.78476 ± 0.00415 | 0.7864 ± 0.0033 | 0.1071 ± 0.0020 |
| base-flat holon | 1.63196 ± 0.00522 | 0.16372 ± 0.00133 | 0.75986 ± 0.00443 | 0.8026 ± 0.0032 | 0.0295 ± 0.0011 |
| base-flat bnm | 1.64332 ± 0.00534 | 0.16908 ± 0.00139 | 0.77361 ± 0.00490 | 0.9348 ± 0.0013 | 0.0615 ± 0.0020 |
| base-clean holon | 1.62937 ± 0.00529 | 0.16331 ± 0.00133 | 0.75763 ± 0.00464 | 0.8025 ± 0.0031 | 0.0281 ± 0.0018 |
| base-clean bnm | 1.63750 ± 0.00517 | 0.18106 ± 0.00192 | 0.78398 ± 0.00428 | 0.7838 ± 0.0027 | 0.1064 ± 0.0017 |
| holon legacy-default ablation (labelled) | 1.62652 ± 0.00533 | 0.16327 ± 0.00135 | 0.75540 ± 0.00477 | 0.8023 ± 0.0034 | 0.0293 ± 0.0024 |
| changepoint holon | 1.64200 ± 0.00607 | 0.16028 ± 0.00182 | 0.76885 ± 0.00495 | 0.8043 ± 0.0038 | 0.0282 ± 0.0025 |
| changepoint bnm | 1.64968 ± 0.00649 | 0.17811 ± 0.00227 | 0.79583 ± 0.00543 | 0.7876 ± 0.0017 | 0.1053 ± 0.0021 |
| changepoint holon CUSUM disabled (labelled) | 1.64092 ± 0.00609 | 0.16001 ± 0.00190 | 0.76787 ± 0.00491 | 0.8044 ± 0.0039 | 0.0272 ± 0.0029 |

Paired holon - bnm per world (negative = holon lower/better for
log/Brier/CRPS/ECE; coverage diff is raw holon - bnm; wins = worlds holon
lower):

| comparison | log diff | Brier diff | CRPS diff | coverage diff | ECE diff |
|---|---:|---:|---:|---:|---:|
| base-full | -0.00762 ± 0.00101 (12/12) | -0.01774 ± 0.00082 (12/12) | -0.02725 ± 0.00156 (12/12) | +0.0162 ± 0.0050 | -0.0789 ± 0.0032 (12/12) |
| base-flat | -0.01136 ± 0.00113 (12/12) | -0.00536 ± 0.00063 (12/12) | -0.01375 ± 0.00191 (12/12) | -0.1322 ± 0.0033 | -0.0319 ± 0.0022 (12/12) |
| base-clean | -0.00813 ± 0.00103 (12/12) | -0.01775 ± 0.00080 (12/12) | -0.02635 ± 0.00102 (12/12) | +0.0187 ± 0.0048 | -0.0784 ± 0.0025 (12/12) |
| legacy-default ablation vs bnm | -0.01047 ± 0.00146 (12/12) | -0.01781 ± 0.00087 (12/12) | -0.02936 ± 0.00198 (12/12) | +0.0159 ± 0.0048 | -0.0778 ± 0.0032 (12/12) |

Holon is lower on log score, Brier, CRPS and ECE on every world on base-full,
base-flat, base-clean and legacy-default; Stage 2 A defaults trade a small
log/CRPS difference versus legacy default (1.6294 vs 1.6265 log) for the link
recovery and decoy gains above. Stage 2 C keeps 80% coverage nominal (0.803;
bnm 0.786) and ECE 0.028 (bnm 0.107) while improving stationary log/Brier/
CRPS/ECE over Stage 2 B and closing the changepoint gap.

### Hierarchy and decoy ablations across 12 worlds (mean ± sd)

| effect | log score diff | Brier diff | CRPS diff | worlds full better / positive |
|---|---:|---:|---:|---:|
| holon hierarchy (flat - full; positive = full better) | +0.00259 ± 0.00033 | +0.00037 ± 0.00025 | +0.00234 ± 0.00073 | log 12/12, Brier 11/12, CRPS 12/12 |
| bnm hierarchy (flat - full) | +0.00632 ± 0.00051 | -0.01200 ± 0.00092 | -0.01116 ± 0.00179 | log 12/12, Brier 0/12, CRPS 0/12 (flat better Brier/CRPS) |
| holon decoy cost (full - clean; positive = decoys hurt) | +0.00000 ± 0.00002 | +0.00003 ± 0.00012 | -0.00011 ± 0.00037 | log 6/12, Brier 7/12, CRPS 7/12 |
| bnm decoy cost (full - clean) | -0.00051 ± 0.00005 | +0.00002 ± 0.00034 | +0.00078 ± 0.00107 | log 0/12, Brier 6/12, CRPS 8/12 |

Both improve log score with hierarchy (12/12 worlds); Stage 2 A's sparser
shares shrink holon's hierarchy log benefit to +0.00274 while keeping it
positive on all worlds and positive for Brier/CRPS on all 12 worlds. Decoy
cost for holon is now within rounding of zero on log/Brier/CRPS (and 97% of
decoys are zeroed), resolving the previous positive decoy cost. bnm's full
hierarchy still hurts Brier and CRPS on all worlds (its flat model has
coverage 0.935/ECE 0.062 vs full 0.786/0.107).

### Changepoint recovery across 12 worlds (`r/leaf3` channel 1, base x3)

| run | recovery bins | tracked log | tracked Brier | tracked CRPS | tracked coverage |
|---|---:|---:|---:|---:|---:|
| holon base (Stage 2 C) | 9.75 ± 3.22 | 2.17209 ± 0.04338 | 0.01703 ± 0.01179 | 1.20771 ± 0.04479 | 0.8413 ± 0.0186 |
| bnm base | 13.92 ± 4.29 | 2.17196 ± 0.04701 | 0.02083 ± 0.01120 | 1.25328 ± 0.04954 | 0.9296 ± 0.0123 |
| holon CUSUM disabled (labelled) | 24.42 ± 6.87 | 2.20228 ± 0.04952 | 0.01747 ± 0.01177 | 1.23738 ± 0.05933 | 0.8400 ± 0.0224 |

Paired holon - bnm: recovery `-4.17 ± 5.24` bins (holon faster on 7/12 worlds,
tied on 5/12, never slower), tracked log `+0.00013 ± 0.01081` (parity; holon
lower on 7/12), tracked Brier `-0.00380 ± 0.00130` (holon lower 12/12),
tracked CRPS `-0.04557 ± 0.01980` (holon lower 12/12), tracked coverage
`-0.0883 ± 0.0219` (holon closer to 0.80). Disabling CUSUM on the Stage 2 C
baseline (`nocusum` ablation) worsens recovery by `+14.67 ± 7.33` bins
(slower on 12/12), tracked log `+0.03019 ± 0.01290`, tracked CRPS
`+0.02966 ± 0.02082`; CUSUM is what closes the gap.

## Stage 1b: bounded GDELT early subset (one-step next-week)

### Subset selection and units (recorded before scoring)

- Source: `/Users/yogthos/src/bayesian-news-model/data/bins/gdelt.tsv` (4.35
  GB, 152.5M weekly records). Fixed early bin range `469..768` (1978-12-28 to
  1984-09-23; 300 weekly bins), extracted once by
  `scripts/bnm-ab/run.sh stage1b-filter` (awk stops after bin 768):
  1,739,437 records, 44 MB, sha256
  `186bf4ee3253e7a346a114b1db5667f9229e7977a4ebd8a94d77933a1927c17b`.
- Structure: built once from first-52-bin volumes (bins 469..520) with
  `bnm.structure/build` opts `{:max-dyads 80 :min-dyad-volume 500.0
  :max-actors 20 :min-actor-volume 500.0 :max-pairs 10 :min-pair-volume 500.0
  :max-provinces 0 :min-province-volume 1e9 :min-country-volume 1000.0
  :neighbors 3}`: 265 nodes = 46 dyads, 1 pair, 87 rest leaves, 20 actors, 87
  countries, 18 subregions, 5 regions, 1 world. Node list/structure is in
  `scripts/bnm-ab/results/gdelt-subset-structure.edn` and embedded in
  `gdelt-subset-manifest.edn`.
- Channels (0..5): `[:verbal-coop :material-coop :verbal-conflict :protest
  :coercion :violence]`.
- Observations: raw weekly event counts per node/channel, aggregated with
  `bnm.events/nodes` over the selected structure (`subset.raw.tsv`, 337,764
  nonzero entries, sha256
  `ccebca840c3dd538941608f117b66097099c59421a762f4b7bbaf93691672f73`), and
  bnm.series-normalized tensors (`subset.norm.tsv`, same nonzero shape,
  per-bin source exposure EMA rate 0.08 over the full early GDELT source,
  scale 1000, sha256
  `b9c007fb46812202151ab2be40f78e01e997c95295c037073ae3c7af345e9937`;
  per-bin exposures in the manifest). Both models receive the identical
  265-node x 6-channel tensor each bin in each contract.
- Burn-in bins 469..668 (200), held-out eval bins 669..768 (100); 159,000
  evaluation rows (265 nodes x 6 channels x 100 bins). Both raw and
  normalized contracts use two nested forecast MC seeds `[1 2]`, paired
  between models (318,000 distributional row-seeds; point log score over
  159,000 rows, identical across MC seeds). Sims 64 for both models;
  baselines use Poisson draws with a deterministic RNG per MC seed for
  distributional metrics and exact Poisson log score at point mean. Metrics
  are reported micro, macro-log (equal-weight per-series mean; identical
  numerically here because every series is observed each bin and has the same
  row count) and by burn-in-volume terciles (low/mid/high, 530 series each).
- Units/scoring target: two labelled contracts, never mixed. Raw: raw events
  per weekly bin per node/channel; bnm `:exposure` is empty and
  `bnm.model/unit = 1.0` (same direct-`observe!` contract as Stage 0/1a).
  Normalized: events per 1000 source events (bnm.series EMA exposure 0.08),
  y_t = raw_t * 1000/e_t; both models receive identical normalized tensors
  and bnm `:exposure` is set to `{"gdelt" e_t}` before observe so its
  production `unit=1000/e_t` matches during learning (forecast at bin t sees
  the previous bin's exposure state). Caveat: raw bypasses bnm.series
  exposure normalization entirely; normalized also feeds fractional
  normalized counts to holon's Poisson forecast draws (holon has no exposure
  mechanism). High-volume raw series dominate absolute raw log/CRPS means;
  strata show this.

### Raw-count contract results (159,000 paired node/origin/channel rows; log nats, raw counts)

Raw contract, two nested forecast MC seeds `[1 2]` (159,000 point rows;
318,000 distributional row-seeds, matching the normalized contract):

| method | log score | exceedance Brier | CRPS | 80% coverage | ECE |
|---|---:|---:|---:|---:|---:|
| persistence (last bin) | 19.64702 | 0.17127 | 15.27670 | 0.4360 | 0.1532 |
| 3-bin mean | 9.96413 | 0.13611 | 14.39682 | 0.4856 | 0.1093 |
| running climatology | 11.16679 | 0.13587 | 19.05261 | 0.4932 | 0.1201 |
| bnm | 7.02630 | 0.10890 | 11.18204 | 0.8648 | 0.0109 |
| holon | 6.87033 | 0.10657 | 10.78512 | 0.7983 | 0.0220 |

Paired holon - bnm on the same rows (n-log 159,000, n-dist 318,000): log
`-0.15597` mean (holon lower on 87,174 log rows), Brier `-0.00233` mean
(holon lower on 122,869 row-seeds), CRPS `-0.39692` mean (holon lower on
174,630 row-seeds); paired Brier sd 0.0720, CRPS sd 11.581 (dominated by
high-volume nodes). Stage 2 B calibration moves holon to nominal coverage
(0.799 vs target 0.80; bnm 0.865) and cuts ECE from 0.118 to 0.023 (bnm
0.011), while holon now also leads bnm on mean Brier and CRPS. Both models
beat persistence/3-bin mean/climatology on log score, Brier, CRPS and ECE.

### Normalized-unit contract results (production bnm exposure state)

Normalized contract, two nested forecast MC seeds `[1 2]` (159,000 point
rows; 318,000 distributional row-seeds):

| method | log score | exceedance Brier | CRPS | 80% coverage | ECE |
|---|---:|---:|---:|---:|---:|
| persistence | 2.02545 | 0.26313 | 0.96141 | 0.7346 | 0.3140 |
| 3-bin mean | 1.38534 | 0.23646 | 0.91138 | 0.7909 | 0.2917 |
| running climatology | 1.41925 | 0.20070 | 1.16525 | 0.8158 | 0.2393 |
| bnm | 1.18861 | 0.10961 | 0.80924 | 0.8636 | 0.0209 |
| holon | 1.19401 | 0.10690 | 0.79839 | 0.8419 | 0.0246 |

Paired holon - bnm (n-log 159,000, n-dist 318,000): log mean `+0.00522`
(holon lower on 76,041 log rows), Brier mean `-0.00271` (holon lower on
122,709 row-seeds), CRPS mean `-0.01085` (holon lower on 158,623 row-seeds);
Stage 2 B/C moves holon from Brier 0.213/CRPS 0.836/ECE 0.269 to Brier
0.107/CRPS 0.798/ECE 0.025, now ahead of bnm on mean Brier and CRPS, close on
ECE (bnm 0.021) and slightly behind on log (1.1940 vs 1.1886) and coverage
(0.842 vs 0.864, both near nominal-ish/bnm). Holon beats persistence/
3-bin/climatology on log, Brier, CRPS and ECE in this contract now.

Macro averages equal the micro values throughout (`macro-log` printed in the
report is identical to `log` because every series has the same 100 eval bins
and MC seeds); the meaningful breakdown is by burn-in volume strata.
Volume-stratum table (low / mid / high burn-in-volume terciles; normalized
contract, mean per method):

| method | low log / Brier / CRPS / cov | mid log / Brier / CRPS / cov | high log / Brier / CRPS / cov |
|---|---|---|---|
| persistence | 1.349 / 0.309 / 0.124 / 0.771 | 1.934 / 0.398 / 0.402 / 0.748 | 2.793 / 0.083 / 2.358 / 0.684 |
| 3-bin mean | 0.654 / 0.296 / 0.117 / 0.804 | 1.016 / 0.356 / 0.374 / 0.834 | 2.486 / 0.057 / 2.243 / 0.735 |
| climatology | 0.355 / 0.299 / 0.117 / 0.867 | 0.965 / 0.286 / 0.396 / 0.919 | 2.938 / 0.017 / 2.983 / 0.661 |
| bnm | 0.329 / 0.193 / 0.094 / 0.898 | 0.870 / 0.125 / 0.302 / 0.876 | 2.366 / 0.011 / 2.032 / 0.817 |
| holon | 0.333 / 0.190 / 0.096 / 0.844 | 0.878 / 0.121 / 0.306 / 0.845 | 2.372 / 0.010 / 1.993 / 0.837 |

High-volume strata carry the large absolute log/CRPS values; Stage 2 B brings
holon Brier ahead of bnm in all three normalized strata and CRPS ahead in the
high stratum (slightly behind in low/mid), with coverage close to nominal in
each stratum. Raw-contract macro equals micro too; its high-volume raw strata
dominate absolute log/CRPS: bnm low/mid/high log 2.38/5.06/13.64, Brier
0.193/0.125/0.0087, CRPS 1.28/4.09/28.17, coverage 0.912/0.880/0.803; holon
log 2.38/5.02/13.21, Brier 0.188/0.123/0.0089, CRPS 1.27/4.06/27.03,
coverage 0.763/0.807/0.825. The full low/mid/high table for all five methods
is in `scripts/bnm-ab/results/stage1b-report.txt` and
`stage1b-normalized-report.txt`.

## Stage 2 B calibration: outcome-driven dispersion, exceedance and coverage

Stage 2 B changes `holon.lattice.model` forecasting only; learning point
rates and link weights are unchanged. Every calibration parameter is learned
from realized outcomes and the pre-update projected one-step point rate
issued by `predict-rates` (stored on the node as `:calib-pred`, the same
projected/blended rate forecast and evaluation score); dispersion, the
exceedance table raw probability and the coverage residual histogram all use
that exact rate, not the unprojected learning `:lam`. A two-node
strong-excitation projection test verifies `:calib-pred` equals the issued
`predict-rates` value, dispersion matches the projected-rate formula, and
coverage stays near nominal on the projection-different stream. Forecast
samples and intervals never enter learning or calibration (`forecast` is
read-only for model state, and tests verify forecasts issued between
observes leave dispersion, residual histogram, calibration table and
subsequent bounds bit-identical).

- Dispersion: per-node/channel adaptive EWMA of squared pre-update residuals
  over the point mean (`:disp-rate` 0.2 cap falling to `:disp-rate-min`
  0.005; `:disp-min` 0.05, `:disp-max` 100). Integer-valued channels draw
  discrete counts: negative binomial above Poisson dispersion, dispersion-
  scaled Poisson with stochastic rounding at or below Poisson. Channels that
  have observed fractional values (e.g. normalized GDELT units) draw a
  zero-inflated Gamma with an online isotonic exceedance table over
  `:calib-edges` (`:calib-shrink` 1, `:calib-forget` 0.999).
- Coverage: each node/channel keeps a lazily decayed histogram of outcome
  `log1p(y) - log1p(issued-pred)` residuals (`:cov-bins` 256 over `[-12, 4]`,
  `:cov-forget` 0.995). Once `:cov-min` 10 effective bins are seen, forecast
  `:lo/:hi` are the learned 10/90 residual quantiles around the point rate
  (`:cov-qlo` 0.1, `:cov-qhi` 0.9), moving 80% interval coverage toward
  nominal without reading forecast values. `:coverage? false` restores sample
  10/90 quantiles; `:calib? false` disables the exceedance table.

Synthetic stream checks (`test/holon/lattice/model_test.clj`, one-node
streams, 600 bins, eval 300..599, 64 sims; deterministic seeds):

| stream (mean / dispersion) | learned dispersion | 80% coverage | mean p-any vs empirical P(y>0) |
|---|---:|---:|---:|
| Poisson(2) | 1.108 | 0.797 | 0.836 vs 0.853 |
| negative binomial mean 2, phi 4 | 4.874 | 0.793 | 0.527 vs 0.570 |
| binomial(8, 0.25) mean 2, phi 0.75 | 0.833 | 0.780 | 0.884 vs 0.897 |
| fractional 0.25*Poisson(1.2) | 0.244 | 0.817 | 0.695 vs 0.737 |

The fractional stream has calibrated p-any within 0.12 of empirical
positivity (tested), and tests cover over/under-dispersed streams, config
validation, determinism and no forecast feedback.

## Stage 2 C: adaptive baseline level and dispersion-standardized CUSUM

Stage 2 C changes the learning defaults that affect changepoint recovery:
`:level-discount` 0.96 (was 0.95), CUSUM enabled by default
(`:cusum-enabled true`), alarm threshold `:cusum-h` 4.5 (was 8.0),
`:cusum-forget` 0.98 (was 0.85, so an alarm moves `:level-discount` toward
0.3 but leaves excitation `:forget` unchanged), and `:cusum-disp-power` 1.0:
the Anscombe residual is divided by `max(1, dispersion) ^ power`, so noisy
overdispersed channels keep a controlled false-alarm scale while Poisson-like
channels detect sustained shifts quickly. The smoother baseline improves
stationary forecasts; the standardized CUSUM recovers the lag after a shift.
`changepoint-nocusum-holon` in the harness is the labelled ablation with CUSUM
disabled (`:cusum-enabled false`).

12-world sweep (data seeds 1..12, one forecast MC seed per world; stationary
is base-full, changepoint is `r/leaf3` channel 1 base x3):

| config (12 worlds) | stationary log | Brier | CRPS | cov | ECE | cp recovery | cp tracked log |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stage 2 B defaults (level .95, CUSUM off) | 1.62997 | 0.16345 | 0.75796 | 0.8021 | 0.0294 | 19.92 | 2.18847 |
| CUSUM h5.5 (level .96, power 1, forget .98) | 1.62831 | 0.16317 | 0.75717 | 0.8028 | 0.0281 | 13.58 | 2.17870 |
| CUSUM h5 (level .96, power 1, forget .98) | 1.62868 | 0.16319 | 0.75712 | 0.8027 | 0.0275 | 12.33 | 2.17494 |
| Stage 2 C defaults (level .96, h4.5, power 1, forget .98) | 1.62937 | 0.16334 | 0.75752 | 0.8026 | 0.0282 | 9.75 | 2.17209 |

The Stage 2 C default improves stationary log/Brier/CRPS/ECE over the Stage
2 B baseline while keeping coverage nominal (0.8026 vs 0.8021), and closes
the changepoint recovery gap (9.75 vs bnm 13.92 bins; tracked log 2.17209 vs
bnm 2.17196 parity), with hierarchy/decoy/links rechecked in the full Stage
1a run below. A 4-world screen also showed why
the pieces are paired: smoother levels without CUSUM improve stationary log
but leave recovery slow (screened level .98 no CUSUM ~37 bins on 4 worlds);
CUSUM on level .95 with raw Anscombe residuals
closes recovery but overreacts on bursty raw GDELT (raw Stage 1b Brier/ECE
degraded); dispersion standardization with `:cusum-forget` 0.98 recovers both.

## Stage 2 D1: multi-step hierarchical forecast (horizon 13)

`holon.lattice.model/forecast` now accepts `:horizon` (default 1; horizon 1
with no paths/shock/level-noise is byte-identical to the one-step forecast,
tested), `:paths? true` (per-bin path samples per simulation, C arrays of
length sims*horizon indexed `(+ (* s horizon) t)`; each path's sum equals
its period-total `:samples` entry), and optional `:shock {:sd :volume}`
(persistent mean-one lognormal multiplier per path/node/channel, volume
faded) and `:level-noise` (mean-one lognormal random walk, 52-bin sd); both
default off in config (`:shock {:sd 0.0 :volume 20.0}`, `:level-noise 0.0`).
For horizon > 1 each simulation propagates node histories, baseline and
excitation through the same projected/max-branching own-rate and bottom-up
child blend used by `predict-rates`, then draws integer NB/dispersion-scaled
Poisson or fractional calibrated zero-inflated Gamma counts. Summaries
(`:mean :p-any :lo :hi`) are over period totals. Tests cover horizon-1
identity, seed determinism, path/total sums, subset child closure, validation,
shock/level-noise widening, and horizon-5 synthetic period coverage (~0.85).

Paired comparison to `bnm.model/forecast` horizon 13, one fixed paired MC
seed (1), sims 64, non-overlapping 13-bin periods (synthetic: worlds 1..12,
origins 500..682; Stage 1b: 7 periods from bin 669; metrics on period totals):

| contract | model | CRPS | Brier | 80% cov | ECE | paired holon-bnm CRPS (wins) | Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| synthetic 12w | bnm | 3.81779 | 0.00001 | 0.9121 | 0.0003 | | |
| synthetic 12w | holon | 3.35319 | 0.00000 | 0.7735 | 0.0000 | -0.46460 ± 1.49963 (10,590/15,120) | -0.00001 |
| Stage 1b raw | bnm | 91.23260 | 0.02105 | 0.7711 | 0.0071 | | |
| Stage 1b raw | holon | 85.58682 | 0.02120 | 0.6685 | 0.0094 | -5.64577 ± 142.300 (6,637/11,130) | +0.00015 |
| Stage 1b normalized | bnm | 6.66137 | 0.02129 | 0.7650 | 0.0046 | | |
| Stage 1b normalized | holon | 6.31093 | 0.02013 | 0.6403 | 0.0051 | -0.35044 ± 7.670 (6,431/11,130) | -0.00116 |

Holon horizon-13 CRPS beats bnm on all three contracts and synthetic/period
ECE is close or better, with synthetic coverage 0.7735 near nominal; raw and
normalized GDELT period coverage under-cover (0.669/0.640 vs bnm 0.771/0.765)
because one-step dispersion/coverage calibration has not yet been extended
to period totals, which Stage 2 D3 period calibration addresses. Outputs are
in `scripts/bnm-ab/results/stage2d-horizon-{synthetic,raw,normalized}.txt`.

## Stage 2 D2: pooling, restructure and live ingestion parity

D1 follow-up blocking bug fixed: `forecast-multistep` now builds the needed
node order as the transitive closure over both `:child-idx` descendants and
`:src` sources (self, parents, neighbours). Subsetting a leaf whose parent
or neighbour is outside its descendant closure no longer leaves nil history
arrays (tested with parent+neighbor+leaf structure, horizon 3 paths/samples);
shock/level-noise options validate before merging config defaults. All-node
D1 harness results are unchanged (harness forecasts all nodes, whose closure
was already the full node set); subset RNG order depends on the simulated
set, documented in contract.md.

`holon.lattice.model` now ports bnm's empirical-Bayes pooling and
restructuring: `learn-pool` learns per-kind/channel baseline and
per-[kind source-kind] source shares (quiet nodes contribute nothing,
hand-set shares count as one node of evidence), `pool->data`/`data->pool`
round-trip pools for storage, and `restructure` carries all learned node
statistics plus calibration/CUSUM state and per-source alpha/sa/ta blocks by
source id, rebuilds links from the new structure, gives new nodes/sources
fresh priors, and does not mutate old arrays. Core kind resolution is
generic: explicit node `:kind`, optional config `:kind-fn` (validated), or
`:default`; no bnm imports or id regexes remain in core. Tests cover quiet vs
busy nodes, pool roundtrip, new-node pooled priors, link retention/change,
dropped/reintroduced no-resurrection, old-model immutability, pooling off
reusing the old pool, default unkinded nodes and kind-fn resolution (40
model tests/488 assertions). bnm's concrete `geo/kind` classification,
structure `:kind` annotation, `create-holon`/`restructure-holon`/`learn-pool`
wrappers and bnm share/config defaults live in
`scripts/bnm-ab/src/bnm_ab/lattice_adapter.clj`; every harness path builds
and restructures through the adapter, and `run.sh stage2d-adapter` runs the
adapter tests (4 tests/42 assertions covering all bnm.geo kinds, annotation
preservation, wrapper pooling/restructure and core genericity).

Live ingestion parity (`scripts/bnm-ab/src/bnm_ab/live.clj`, verified by
`scripts/bnm-ab/run.sh stage2d-live` on a deterministic two-source synthetic
stream with 164 bins spanning 1970-1973 and a structure change 16 -> 25
nodes at the 1972 rebuild):

| check | result |
|---|---|
| --every 13 origins (bnm.train vs live adapter) | 12 vs 12; periods and node id lists equal |
| --every 13 restructures | bins 52 (16 nodes), 104 (25 nodes), ids equal |
| calendar-year origins | 2 vs 2; periods and node id lists equal |
| calendar-year restructures | bins 52, 104, 157; ids equal |
| observation normalization parity | 157/157 bins bit-exact arrays (multi-source active averaging + exposure EMA) |
| routing volumes/exposure parity | 157/157 bins equal within 1e-12 |
| restructure structure parity | bins 52, 104 ids equal (bnm vs holon routing vs bnm.structure/build) |
| holon live run | 164 bins observed, 2355 observation entries, 12 forecasts |

Generic-kind refactor verification: `run.sh stage2d-adapter` passes
(6 tests/69 assertions); `run.sh stage2d-live` rerun still has exact parity
(12/12 every-13 origins and ids, 2/2 calendar-year origins, 157/157
observation/exposure/volume bins, restructure ids at bins 52/104; scale
numbers refreshed below). Stage 1a multiworld rerun (12 worlds + reference,
`BNM_AB_REFERENCE=1`) produced identical metrics/values to the pinned result
(only the contract's holon-config printout gains the D1/D2 default keys
`:pooling`, `:shock`, `:level-noise`; new result hash
`38b4eb62...`). Stage 1b raw and normalized reruns (2 MC seeds) reproduced
the committed result files byte-for-byte (same hashes). Full suite: 195
tests/13128 assertions green.

Scale check (~7.5k nodes, synthetic `bnm.structure/build` from 7530 nodes,
six channels): model structure build ~0.5s, holon create ~1.4s, node arrays
208 MB; sparse observe with 64 active nodes (closure 64) min 5.92 ms /
median 6.22 ms; realistic active set of 71 observed ids including `world`
(descendant closure 4550 nodes) min 602 ms / median 627 ms; dense observe
all 7530 nodes min 714 ms / median 752 ms. Sparse paths avoid scanning inactive nodes (64
active is ~200x faster than dense); the `world` hierarchy closure keeps most
heavy leaf nodes active in the realistic case, and per-node observe cost is
~200 us at six channels/six neighbours, so scale/driver cleanup remains in
D4. Memory/time checks report `reasonable true`; full output is pinned at
`scripts/bnm-ab/results/stage2d-live.txt`.

## Stage 2 D3: evaluation workflow parity and period calibration

D3 adds bnm.eval/bnm.calibrate/bnm.track-compatible scoring and live
evaluation state, while keeping holon.lattice.model generic: period
probability calibration, spread calibration and track state live in the
adapter-owned evaluation state (`bnm-ab.lattice-adapter/eval-state`,
`learn-period`, `prepare-forecast`), never on the core model.

`run.sh stage2d-eval` parity mode compares holon.lattice.eval,
holon.lattice.calibrate and holon.lattice.track against bnm.eval,
bnm.calibrate and bnm.track on identical deterministic samples/context over
5 periods and 120 rows per mode: every row field, score totals, outcomes,
escalation scores, sequential spread/calibration/history/climate updates,
and track register/observe/close record/calibration/spread/history/climate
match across all four spread modes `:coverage :coverage-sides :sides
:symmetric` with direct widen-by array parity (`eval parity true rows
checked 480 spread modes [:coverage :coverage-sides :sides :symmetric]
widen parity true`; track all `:ok true`). A follow-up fixed a `learn-spread`
variable-shadowing bug (q10/q90 log bounds were replaced by spread factors
in the denominator); a numeric formula test now pins sd/e2/v, decayed prior
counts and spread-factor clamping. Full suite after D3 fix + D4: 204
tests/13246 assertions (eval tests 6/79).

Paired multi-step workflow (horizon 13, sims 64, seed p, 13-bin periods,
issued-before-outcome timing, history built from burn-in periods, spread and
probability calibration learned per resolved period):

| contract | model | CRPS | err (persist/clim) | cov80 | PIT | BSS raw/cal/hist | AUC model/hist | AP model/hist | P@10 / R@10 | Brier raw/cal/clim |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| synthetic 12w x 14p (25,200 rows, 11,424 scored, 3,618 pos) | holon | 0.25790 | 0.35783 (0.45413/0.36994) | 0.7713 | 8 8 10 8 10 10 11 12 9 12 | +33.5%/+35.0%/-7.6% | 0.84924/0.43503 | 0.73161/0.27354 | 0.950/0.03676 | 0.15225/0.14870/0.22892 |
| same | bnm | 0.32161 | 0.41846 (0.45413/0.36994) | 0.7552 | 6 6 8 7 9 9 9 14 13 16 | +23.0%/+24.4%/-7.6% | 0.77861/0.43503 | 0.65907/0.27354 | 0.97143/0.03759 | 0.17618/0.17302/0.22892 |
| Stage 1b raw 7p (11,130 rows, 3,500 scored, 890 pos) | holon | 0.32052 | 0.44765 (0.51522/0.47454) | 0.7336 | 9 9 10 9 10 8 8 10 9 16 | +16.1%/+16.2%/-7.4% | 0.75259/0.52562 | 0.53719/0.26110 | 0.80000/0.06292 | 0.16110/0.16087/0.19191 |
| same | bnm | 0.33170 | 0.47364 (0.51522/0.47454) | 0.7701 | 9 9 11 10 11 9 9 9 8 12 | +15.9%/+14.4%/-7.4% | 0.74074/0.52562 | 0.51618/0.26110 | 0.80000/0.06292 | 0.16149/0.16427/0.19191 |
| Stage 1b normalized 7p | holon | 0.22007 | 0.30867 (0.34775/0.32910) | 0.7174 | 11 10 10 9 10 8 8 9 8 15 | +11.5%/+11.1%/-7.1% | 0.72848/0.53422 | 0.42575/0.21978 | 0.62857/0.06019 | 0.14794/0.14861/0.16721 |
| same | bnm | 0.22450 | 0.32351 (0.34775/0.32910) | 0.7747 | 9 9 12 10 11 9 9 9 8 12 | +11.6%/+11.1%/-7.1% | 0.72400/0.53422 | 0.40454/0.21978 | 0.57143/0.05472 | 0.14789/0.14863/0.16721 |

Holon beats bnm on CRPS and point error on all three contracts, and leads
calibrated escalation Brier skill/AUC/AP on synthetic and raw (normalized BSS
essentially tied) with PIT closer to uniform on synthetic. Period coverage
learning directly addresses D1's GDELT multi-step undercoverage: raw rises
from 0.6685 (uncalibrated D1) to 0.7336 (period coverage sequence 0.655,
0.651, 0.718, 0.765, 0.791, 0.772, 0.783), normalized from 0.6403 to 0.7174
(0.649, 0.638, 0.696, 0.730, 0.765, 0.760, 0.784); bnm reaches 0.7701/0.7747.
Normalized coverage remains below bnm on this 7-period window, so no drop-in
claim is made; D4/Perf Round 2/Stage 3 remain. Outputs:
`results/stage2d-eval-{parity,raw,normalized,synthetic}.txt`.

## Stage 2 D4: lattice ModelStore serialization and driver cleanup

`holon.lattice.store` saves/loads a holon lattice model through
holon.store/ModelStore. Header keeps config (runtime `:kind-fn` omitted;
resolved node `:kind` stored in row links), bin, stats and pool data; each
row stores node link metadata and `encode-arrays-mixed` bytes of every
learned/state array, specifically including dispersion (`:disp`),
exceedance/coverage calibration (`:cal-n :cal-pos :cal-scale :frac
:res-hist :res-scale :res-total`) and CUSUM/regime fields (`:cusum-pos
:cusum-neg :regime-strength`, long `:regime-flag :regime-last`), plus
sufficient statistics, running means, priors and derived parameters.
Loading validates format/key sets/shapes/source links and refreshes
mu/alpha; saving deletes node ids dropped by restructure. Calibration,
spread and track remain adapter-owned evaluation state and
`bnm-ab.lattice-adapter/save-state!`/`load-state` persists them in the
`:eval-state` part in the same store transaction.

Tests: `holon.lattice.store-test` 3 tests/39 assertions cover bit-exact
round-trip (including nonzero calibration/dispersion/CUSUM from a shift
stream), identical horizon-4 forecast samples, bit-exact continuation over
6 further bins and restructure, file-store round-trip, dropped-node
deletion, kind-fn fallback with preserved resolved kinds, and rejection of
bad format, corrupt blobs and row blobs from a different model shape.
Adapter tests are 5 tests/65 assertions including state save/load and
continuation in memory/file stores. Driver cleanup removed dead workflow
helpers and unused bindings. Full suite after D3 fix + D4: 204 tests/13246
assertions.

## Gaps and go/no-go (updated after Stage 2 D4)

Stage 2 C adds a smoother baseline (`:level-discount 0.96`) and enables a
dispersion-standardized CUSUM by default (`:cusum-enabled true`,
`:cusum-h 4.5`, `:cusum-disp-power 1.0`, `:cusum-forget 0.98` so alarms adapt
only the baseline level). Multi-world Stage 1a and both Stage 1b contracts
were rerun with the new defaults.

Addressed in Stage 2 A:
- **Node-level link recovery/zeroing.** Base holon AUROC 0.805 vs bnm 0.776
  (paired +0.029 ± 0.083, holon higher on 8/12 worlds), AUPRC 0.797 vs 0.760
  (10/12), P@top17 0.691 vs 0.686 (mean edge), decoy zeroing 0.973 vs 0.620
  (12/12), decoy mean 0.0062 vs 0.0200 (lower all worlds).
- **Decoy log/CRPS cost.** Full-minus-clean decoy cost is within rounding of
  zero: log +0.00000, Brier +0.00003, CRPS -0.00011.

Addressed in Stage 2 B:
- **Dispersion/coverage and exceedance calibration.** Stage 1a coverage
  nominal 0.803 (was 0.902 over-covering; bnm 0.786) and ECE 0.028 (bnm
  0.107) with Brier/CRPS still improved. Stage 1b raw coverage 0.798 (was
  0.530; bnm 0.865), ECE 0.022 (was 0.118; bnm 0.011), Brier 0.1066 vs bnm
  0.1089 and CRPS 10.785 vs bnm 11.182. Normalized coverage 0.842 (bnm
  0.864), ECE 0.025 (was 0.269; bnm 0.021), Brier 0.1068 vs bnm 0.1096 and
  CRPS 0.799 vs bnm 0.809. Synthetic over/under-dispersed and fractional
  stream tests hit nominal coverage and learn dispersion.

Addressed in Stage 2 C:
- **Changepoint responsiveness.** Base holon recovery 9.75 vs bnm 13.92 bins
  (faster on 7/12, tied 5/12, never slower), tracked log parity (+0.00013),
  tracked Brier/CRPS better 12/12, tracked coverage closer to 0.80 12/12;
  stationary log/Brier/CRPS/ECE improve over Stage 2 B and bnm and coverage
  remains nominal (0.803 vs bnm 0.786).
- **Stationary non-regression.** Stage 1a base-full log 1.62937 vs Stage 2 B
  1.62997 and bnm 1.63699; Brier .16334 vs .16345/.18108; CRPS .75752 vs
  .75796/.78476; ECE .0282 vs .0294/.1071; hierarchy benefit positive
  12/12 log/CRPS, 11/12 Brier; Stage 1b raw log 6.870 vs bnm 7.026 and
  normalized log 1.194 vs bnm 1.189 (slight normalized log gap remains;
  Brier/CRPS ahead, ECE within 0.004).

Remaining gaps before drop-in claims:
1. **Stage 3 bounded backtest**: the historical pre-parity baseline was a
   no-go, but the root-cause parity fixes below (posterior-predictive core
   defaults, dispersion unit, forecast sampler, and two driver defects)
   closed the core/forecast gap; the corrected bounded Stage 3 run matches
   bnm v4-q on the same slice and protocol. Full 2000-2024 dev remains
   unrun. See "Stage 3 parity fixes and corrected run" below.
2. Normalized Stage 1b log score is slightly behind bnm (+0.0054 mean; holon
   lower on 76,041/159,000 rows) while holon leads Brier/CRPS and is close on
   ECE/coverage. Both Stage 1b contracts are single early-window,
   static-structure bounded runs. Raw bypasses exposure normalization;
   normalized uses production bnm exposure state with fractional normalized
   counts handled by holon's zero-inflated Gamma branch.

Recommendation: the bounded Stage 3 result is a parity tie under the
posterior-predictive configuration and core defaults; optional mechanisms
(CUSUM, calibration modes, prior variants) are evaluated separately rather
than assumed in defaults. bnm remains the reference and is untouched.

## Pinned hashes

See `scripts/bnm-ab/contract.md` and
`scripts/bnm-ab/results/gdelt-subset-hashes.txt`. Key result pins:

```
38b4eb62cd3c1e9ea303405e865eda53874138a629a388842caf547ff8a98cc2  results/stage1a-multiworld.edn
c23501823cf5942fcb13b62dc90238fcb79acdf9d238827846354e88bac491e5  results/stage1b.edn (raw, 2 MC seeds)
1aefe3df6eccb3c709944c4f00d3c286257c011a66fa4700b92ed11a7c25d17e  results/stage1b-normalized.edn
e43a090111426bc3e2f4728d4d9be46e50c8549cd5cbd499b27babd7afdce00c  results/gdelt-subset-manifest.edn
186bf4ee3253e7a346a114b1db5667f9229e7977a4ebd8a94d77933a1927c17b  early GDELT bins 469..768 source extract
ccebca840c3dd538941608f117b66097099c59421a762f4b7bbaf93691672f73  subset.raw.tsv
b9c007fb46812202151ab2be40f78e01e997c95295c037073ae3c7af345e9937  subset.norm.tsv
c57050e62517ed2a30f0a7baef64850438b00c6b8891cdf10df6521c882fb4f6  results/stage2d-horizon-normalized.txt
2c660da75152ef3ff75e0fa4ccf270d96471e08018f9cf5119ac030b7b0a93e8  results/stage2d-horizon-raw.txt
0d90c7f2fec845344f1847d0f7766f2d570177665db0acc6beaed796cd16b8ae  results/stage2d-horizon-synthetic.txt
8ed5325297a39a992542adde8ad092fbd79c3346474420f273c750f63e446acc  results/stage2d-live.txt (Stage 2 D2, timings machine-dependent)
886e4640ac33ff8bf08ef48d713cbec3a30fbf3f08337b0fd0857acdfdfd96a5  stage2d_live.clj (D2)
678071f70398e0d13675ea7c8186346bb29022c18bce46084d2b87906328ac0b  live.clj (D2)
e2baf562a47658123460f36035af5d49b25a3097d361c57536cef18c23e2c430  holon/src/holon/lattice/model.clj (D1 fix + D2 generic kinds)
D3 pins:
4c8c9316642122ef499b0cb42ba3b6eefa68c61fa42e89746a23aa1f5ed8084d  results/stage2d-eval-parity.txt
b401671be53aff257b81ae1e30afd22baf339a54fd9afcbc8ef282206860f553  results/stage2d-eval-raw.txt
ae93fc2d2883754818a744297a0053edccd8bee35aa3da139bdbfd4f950b58b1  results/stage2d-eval-normalized.txt
c82e6825e48ddf0cee7b8f2f93b98969756761875d4ac2c9f3122a781e9e04bd  results/stage2d-eval-synthetic.txt
d83d53e6fac5a30b7dde562e7aeff87cd594833b22f6892af26679aab28282fd  src/holon/lattice/calibrate.clj
a31e5ef3a012446821bfe088b7798afc60b01449ce0d5e34376bd21c5bbca332  src/holon/lattice/eval.clj
fa3eff68ccc4636907aab76c8ccbc41c35edd88db9c142f4b0964b6d686358f9  src/holon/lattice/track.clj
e9ebd0cdff5d9f96f02db24032b35f0d58798d0b825da4639b932e40bb743067  stage2d_eval.clj
D4 pins:
9a4b007ec54a12c6e2c9e748fdb604d8411d9894c2cb6cbfd350be0b85444388  src/holon/lattice/store.clj
e1715a699e4efed033a3cdf27cc2ba0d05b048069e3bfe463367bcfa2ebc11c4  store_test.clj
b23789e4240eaad5dca7ddbf625cf153831f9a1b8c5fcf97f13f9c05beb06431  lattice_adapter.clj
```

## Stage 3: real-data `bnm.train --every 13` backtest (bounded pre-registered subset, historical pre-parity baseline)

Protocol (registered before looking at the subset results): the full
2000-2024 / 106-period run at 100 simulation draws is beyond this shared
host's practical budget for a single interactive round: the real-data smoke
(97 weekly bins, 3 forecasts at sims=8) took ~6 min, mostly Jolt TSV parsing
(~1.7 s/bin) and ~4.5 s/forecast, projecting ~2 h+ per model for the full
dev+confirm stream at sims=100. The bounded subset is therefore:

- Data: GDELT weekly bins 2765..2969 (the 2023-2026 slice, 189 bins consumed
  by the evaluated stream) extracted verbatim from
  `bayesian-news-model/data/bins/gdelt.tsv` with
  `awk -F'\t' '$1>=2765 && $1<=2969'`; slice sha256
  `26093e77b65f7ae0e187db5d0d2da469650ca4729bbfd0f9c9a195eddc6e6499`
  (712,393,079 bytes).
- Initial structure: built from first-year (2023) volumes, exactly
  `bnm.train` two-pass protocol; stream starts at bin 2765 (2023), yearly
  restructure at the same period/year boundaries as `bnm.train`.
- Eval window: `--eval-from 2024 --eval-to 2026 --every 13 --sims 100`,
  forecast seed = period quotient `p` (same as `bnm.train`, no offset).
  The pre-registration estimate below was 6 confirm origins / 10 scored
  periods; the actual slice yields 11 scored periods with identical
  labels/bins/nodes/channels for both models:
  dev `20240125 20240425 20240725 20241024` (4 periods) and confirm
  `20250123 20250424 20250724 20251023 20260122 20260423 20260723`
  (7 periods).
- Config: `bnm.train` baseline uses the v4-q `args.edn` config (decays
  [0.6 0.97], forget 0.99, level-discount 0.95, prior-weight 8.0, bnm share,
  scale-split [0.4 0.6], blend-forget 0.95, disp-rate 0.02, max-growth 20,
  max-branching 0.95, param-uncertainty true, pooling true, level-noise 0,
  bottom-up #{:country}, spread-mode :symmetric, scale 1000). The original
  bounded baseline run below (historical, pre-parity) passed the shared
  parameters verbatim but kept Holon's old defaults (L1 penalty 1.0, per-kind
  prior normalization, adaptive dispersion, Holon forecast sampler, cusum on,
  shock sd 0.0 vs bnm 0.4, no posterior parameter uncertainty, no bottom-up
  subset). Those defaults were later identified as parity defects (see "Stage
  3 parity fixes" below). The parity rerun maps the full reference config in
  `holon-config`: alpha-l1 0.0, prior-normalize :total, disp-update
  :constant-rate, cusum false, forecast-mode :posterior-nb, param-uncertainty true,
  shock {:sd 0.4 :volume 20.0}, bottom-up #{:country}, and unit =
  scale/sum(exposure) passed to observe!.
- Scoring: bnm lanes scored by `bnm.eval` (from the bnm subset run), holon by
  `holon.lattice.eval` (bit-compatible, Stage 2 D3 parity); period spread
  calibration `:symmetric`, probability calibration `:probability` learned
  online at issued-before-outcome timing on both sides. Escalation metrics
  pooled over scored kinds/channels; totals per kind/channel from bnm
  `report.txt` vs holon summary `:totals-map`; paired period bootstrap
  (1000 resamples, seed 20261217) for Brier skill/top-k differences.
- Commands (reproducible; slice unpacked at `/tmp/stage3-subset/bins/gdelt.tsv`):
  `BNM_AB_STAGE3_FROM=2023 BNM_AB_STAGE3_EVAL_FROM=2024 BNM_AB_STAGE3_EVAL_TO=2026 BNM_AB_STAGE3_SIMS=100 BNM_AB_STAGE3_HOLD_SCORED=0 BNM_AB_DATA_DIR=/tmp/stage3-subset/bins BNM_AB_STAGE3_TAG=q-subset BNM_AB_STAGE3_OUT=/tmp/stage3-holon-subset.edn scripts/bnm-ab/run.sh stage3-real`
  and `BNM_AB_STAGE3_SUMMARY=/tmp/stage3-holon-subset.edn BNM_AB_STAGE3_BNM_RUN=/tmp/stage3-bnm-run/data/runs/q-subset scripts/bnm-ab/run.sh stage3-report`.
  bnm baseline: in a temp dir with `deps.edn` on bnm's src/resources/tools
  and a `data/bins` symlink to the slice,
  `jolt -e '(load-file "run_bnm.clj")'` calling `bnm.train/run` with
  `{:sources "gdelt" :from "2023" :to "2026" :eval-from "2024" :eval-to "2026"
  :every "13" :sims "100" :config <v4-q config> :name "q-subset"}`.

### Stage 3 results (pre-parity run, corrected history accumulation)

First run found a driver bug: `stage3_real.clj` only appended a period's
history when a pending forecast existed, whereas `bnm.train` appends history
every period including pre-eval periods. That silently dropped the first 2024
period (0 rows at `20240125`). Fixed to append history unconditionally like
`bnm.train`; the bounded run was rerun at 100 sims on the same slice (11
periods, ~817 s wall for holon, ~24 min earlier under load for bnm). Report
artifacts are committed as
`scripts/bnm-ab/results/stage3-bounded-report.txt` and
`scripts/bnm-ab/results/stage3-bounded-bnm-report.txt`.

Per-period row alignment (all rows holon/bnm; escalation scored rows
holon/bnm; labels match exactly):

| period | split | all rows | scored rows |
|---|---|---:|---:|
| 20240125 | dev | 44310 / 44460 | 12924 / 12948 |
| 20240425 | dev | 45036 / 45036 | 13044 / 13044 |
| 20240725 | dev | 45036 / 45036 | 13044 / 13044 |
| 20241024 | dev | 45036 / 45036 | 13044 / 13044 |
| 20250123 | confirm | 43032 / 43086 | 12740 / 12752 |
| 20250424 | confirm | 45048 / 45048 | 13048 / 13048 |
| 20250724 | confirm | 45048 / 45048 | 13048 / 13048 |
| 20251023 | confirm | 45048 / 45048 | 13048 / 13048 |
| 20260122 | confirm | 43734 / 43734 | 12888 / 12880 |
| 20260423 | confirm | 45036 / 45036 | 13044 / 13044 |
| 20260723 | confirm | 45048 / 45048 | 13048 / 13048 |

Totals: holon 142,920 / bnm 142,948 rows (-28, 0.02%), concentrated at
restructure-boundary periods (`20240125` has 25 nodes lacking history in
holon, `20250123` 9 nodes); labels/bins/nodes/channels agree.

Escalation metrics (pooled scored kinds/channels; BSS against climatology;
AUC/AP/P@10/R@10 model/history; paired period bootstrap 1000 reps seed
20261217, holon - bnm):

| split | model | n (pos) | BSS raw / cal / hist | AUC | AP | P@10 | R@10 | Brier raw |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| dev | holon | 52056 (529) | +1.4% / +11.7% / -0.4% | .9140 | .1081 | .200 | .015 | .01175 |
| dev | bnm | 52080 (550) | +12.0% / +15.8% / -1.7% | .9127 | .1365 | .400 | .029 | .01080 |
| confirm | holon | 90864 (1262) | -8.2% / +3.3% / -7.2% | .9023 | .1394 | .243 | .013 | .01419 |
| confirm | bnm | 90868 (1277) | -2.7% / +2.9% / -7.3% | .9109 | .1448 | .200 | .011 | .01366 |
| all | holon | 142920 (1791) | -4.9% / +6.1% / -4.8% | .9051 | .1254 | .227 | .014 | .01330 |
| all | bnm | 142948 (1827) | +2.4% / +7.4% / -5.4% | .9119 | .1413 | .273 | .016 | .01262 |

Paired bootstrap differences (mean [95% CI], win = P(holon better) with
each metric's direction applied, so lower Brier differences win when
negative):
- dev: BSS raw -11.14 [-15.88, -7.00] (win 0.000), BSS cal -3.85
  [-6.22, +0.55] (0.064), Brier raw +0.00095 [+0.00093, +0.00097]
  (0.000), P@10 -0.198 [-0.325, -0.100], R@10 -0.0138 [-0.0206, -0.0071].
- confirm: BSS raw -5.77 [-10.11, -3.09] (0.000), BSS cal +0.40
  [-0.78, +1.49] (0.769), Brier raw +0.00054 [+0.00006, +0.00096]
  (0.012), P@10 +0.045 [-0.143, +0.243], R@10 +0.0025 [-0.0074, +0.0122].
- all: BSS raw -7.37 [-10.75, -4.69] (0.000), BSS cal -1.12
  [-3.28, +0.77] (0.144), BSS hist +0.53 [-0.10, +1.25] (0.946),
  Brier raw +0.00068 [+0.00032, +0.00096] (0.000), P@10 -0.043
  [-0.182, +0.109], R@10 -0.0025 [-0.0108, +0.0061].

Pooled totals (all 11 periods, bnm report.txt vs holon totals-map; n is
period-averaged rows per report convention):

| metric | holon | bnm |
|---|---:|---:|
| n | 44673.8 | 44694 |
| err model (mean) | 0.04506 | 0.04519 |
| err persistence | 0.04579 | 0.04670 |
| err climatology | 0.04246 | 0.04359 |
| err median | 0.07423 | 0.04629 |
| CRPS (own-history) | 0.04953 (0.03181) | 0.03477 (0.03293) |
| coverage80 | 0.6451 | 0.8022 |
| PIT tenths x10 (normalized to %) | 3 3 3 3 3 4 9 17 24 32 | 7 8 9 10 11 11 11 9 8 12 |

#### Historical pre-parity verdict (superseded)

That baseline run was a no-go: raw BSS -7.37 points against bnm, CRPS
0.04953 vs 0.03477, coverage80 0.645 vs 0.802, median error 0.074 vs 0.046,
and PIT piled at the high end. A matched shock arm
(`BNM_AB_STAGE3_HOLON_EXTRA` with `:shock {:sd 0.4 :volume 20.0}`,
`results/stage3-bounded-shock-report.txt`) was worse still (CRPS 0.05316,
coverage80 0.6476, q50=0 35.95% vs baseline 35.05%), showing the missing
shock was not the main cause. The root causes were core parity defects plus
a driver defect found by the R1/R2 parity diagnostics below: structure
normalization symmetrized asymmetric parent/child links, prior normalization
was per distinct source kind instead of over all source rows, `:alpha-l1`
defaulted to 1.0, dispersion omitted the raw unit and used a different
update rule, the forecast sampler drew counts/parameters differently (no
posterior parameter draws, shock, bottom-up totals, or fixed chunk RNG
streams), and the Stage 3 driver skipped the first bin of every period
(`(next stream)` instead of keeping the current bin at a period boundary)
and had no unit passed to learning. The pre-parity artifacts above are kept
for history; they are not the parity verdict.

### Stage 3 parity fixes and corrected run

Parity fixes (verified by `results/stage3-core-parity.txt`):

- **R1 core parity** (`run.sh stage3-parity`): both models get one structure
  and the shared reference config, identical observations bin by bin
  (synthetic 20 bins; real GDELT slice 52 bins with unit =
  scale/sum(exposure)), comparing mu/alpha/ybar/lam/disp/kappa/mu-share/
  prior/h/lam-own/lam-ch/loss-own/loss-ch/chsum. Synthetic max field
  relative difference 1.37e-15; slice max field relative difference 5.34e-15;
  no divergence beyond rel 1e-6 / abs 1e-9.
- **R2 forecast parity**: horizon-13 sims matched samples and moments on
  synthetic (2000 sims, max sample abs 4.26e-14, max moment rel 4.07e-16)
  and on the real slice (7506 nodes, 5 sims, max sample abs 2.73e-12, max
  moment rel 3.71e-15), including posterior parameter draws, persistent
  shock, and country bottom-up totals. The forecast port lives in
  `holon.lattice.model/forecast-posterior-nb` (`:forecast-mode :posterior-nb`,
  the core default); the older Holon sampler stays available as
  `:forecast-mode :per-channel`.
- **Core defaults** are posterior-predictive: `:alpha-l1 0.0` (opt-in
  Laplace sparsity with `> 0`), `:prior-normalize :total` (opt-in `:kind`),
  `:disp-update :constant-rate` with `:disp-rate 0.02` and raw-unit floor
  (opt-in `:adaptive-rate`), and `:forecast-mode :posterior-nb`; old behaviours are
  tested options. `observe!` accepts `{:unit u}` (validated positive finite)
  used by the reference dispersion/kappa rules; `restructure` and
  `holon.lattice.store` preserve `:unit`. The Stage 3 live adapter computes
  unit = scale/sum(exposure) exactly like bnm.model/unit.
  `bnm-ab.lattice-adapter/default-config` explicitly pins the historical
  pre-parity Holon options for Stage 1/2d callers so their results keep
  their old semantics.
- **Structure normalization** preserves explicit `:parents`/`:children`
  order (asymmetric structures and source order matter for exact forecast
  draws) and infers only a missing side, with index-based link inference.
- **Driver fixes**: the Stage 3 boundary branch now keeps the current bin in
  the stream so it is observed (matching bnm.train's re-cons), and period
  history accumulates every period including pre-eval warmup. Row counts
  now match bnm exactly in every period (142,948 rows, 1,827 escalation
  positives, zero row drift).
- **Store/restructure**: `:unit` is part of the store header and round-trips
  bit-exact; observe rejects non-positive/non-finite units; live ingestion
  passes the unit on both dense and sparse updates.

Additional defect fixes and engine generality changes in the same commit:
the posterior-predictive forecast iterates the model's child-before-parent
`:order` for node simulation and multi-level `:bottom-up` totals (parent-first
structures now track children correctly; bnm-ordered structures preserve R2
parity); `observe!` rejects non-positive/non-finite units; `:channel-names`
is optional config with generated `:chN` fallback; `holon.lattice.eval` and
`holon.lattice.track` take channels, escalation channels, scored kinds, kind
order, outcome-excluded levels, thresholds, history length, top-k, level
names and levels as options with generic defaults, supplied for the harness
by `bnm-ab.lattice-adapter/eval-options`; `holon.store` mixed encoding writes
non-empty long arrays as type-tagged int64 payloads (negative length marker)
so all int64 values round-trip bit-exact while legacy double-encoded blobs
still decode; attention initializes new items above the LTI floor, falls
through when focus is empty, and updates each Hebbian pair once; unified
reset clears pending forecasts; the agent loop steps modulators from
drives/reward/competence and applies resolution/competence/selection
threshold/activation to policy temperature, learning rate and attention
budget when `:modulators` is supplied; `holon.layout-test` forbids hard-coded
domain ontology literals in `src/holon`; the `bayesian-news-model` section
was removed from `THIRD_PARTY_NOTICES.md` (user's own project).

Corrected Stage 3 bounded run: same slice, same 11 periods, 100 sims, seed
20261217 bootstrap, same bnm v4-q baseline (`results/stage3-bounded-bnm-report.txt`),
with `holon-config` mapping the full reference config (no L1, total prior
normalization, constant-rate dispersion/posterior-predictive forecast, cusum off, shock
{:sd 0.4 :volume 20.0}, param-uncertainty true, bottom-up #{:country}) and
the driver fixes above. Report artifact:
`results/stage3-bounded-parity-report.txt`; diagnostics:
`results/stage3-bounded-parity-diag.txt`.

Per-period row alignment matches bnm exactly in all 11 scored periods:
491,616 total row entries (dev 179,568 / confirm 312,048) and 142,948 scored
escalation rows (dev 52,080 / 550 positives; confirm 90,868 / 1,277
positives; all 1,827 positives). The summary also records the final partial
period `20261022` as incomplete (`:observed-bins 6 :horizon 13`, not scored)
under `:incomplete-periods`.

Escalation metrics (pooled scored rows; Holon and bnm are identical):

| split | model | n (pos) | BSS raw / cal / hist | AUC | AP | P@10 | R@10 | Brier raw |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| dev | holon = bnm | 52080 (550) | +12.0% / +15.8% / -1.7% | .91273 | .13645 | .400 | .029 | .01080 |
| confirm | holon = bnm | 90868 (1277) | -2.7% / +2.9% / -7.3% | .91086 | .14483 | .200 | .011 | .01366 |
| all | holon = bnm | 142948 (1827) | +2.4% / +7.4% / -5.4% | .91194 | .14130 | .273 | .016 | .01262 |

Paired period bootstrap (1000 reps, seed 20261217, holon - bnm) differences
all round to 0.00000 with 95% CI [-0.00000, +0.00000] for BSS raw/cal/hist,
Brier raw/cal and top-k metrics; win fractions vary only from floating-point
tie signs. Diagnostics also match exactly: q50=0 9.57% vs actual=0 11.27%,
mean 1.23576, q50 0.98912, q90 2.12852, actual 1.14973, last 1.14782 (identical
to bnm's rows).

Totals (Holon is row-pooled `sum(n*metric)/sum(n)` with summed row counts;
bnm's `report.txt` retains its own period-averaged totals convention, so its
totals differ only by aggregation weighting):

| metric | holon row-pooled | bnm report.txt |
|---|---:|---:|
| rows | 491,616 total (44,692 period avg) | 44,694 period avg |
| err model (mean) | 0.04507 | 0.04519 |
| err persistence | 0.04650 | 0.04670 |
| err climatology | 0.04360 | 0.04359 |
| err median | 0.04624 | 0.04629 |
| CRPS (own-history) | 0.03470 (0.03280) | 0.03477 (0.03293) |
| coverage80 | 0.8019 | 0.8022 |
| PIT tenths x10 | 7 8 9 10 11 11 11 9 8 12 | 7 8 9 10 11 11 11 9 8 12 |

Checks in the same commit: engine suite 266 tests / 19,049 assertions,
bench suite 2 tests / 11 assertions, stage2d adapter 6/69, stage3-real-test
3/18 (complete final period scored, mid-period flagged incomplete, row-pooled
weighting), stage2d-eval parity (480 rows across four spread modes + track),
stage2d-live parity unchanged, and updated R1/R2 core-parity artifact.

Verdict: **parity tie on the bounded Stage 3 slice** under the
posterior-predictive core defaults and the reference-equivalent Stage 3
configuration. Row counts, escalation scores and diagnostics match bnm v4-q
exactly across all 11 complete periods; the remaining totals difference is
only the row-pooled vs period-averaged aggregation convention (and bnm
report.txt's own convention), not a model or config gap. The final partial
period is explicitly flagged incomplete rather than scored. The full
2000-2024 dev run remains unrun; optional mechanisms (CUSUM, calibration
modes, prior/dispersion variants), hybrid forecasting, parallelism, and the
newsroom facade are separate follow-up phases and are not assumed in the
defaults.

## Phase 7 post-parity challenge (2026-12-18)

Post-parity Stage 3 bounded challenge (8 config-only arms on GDELT bins
2765..2969, slice sha256 `26093e77...`), hybrid forecasting B1 (lattice +
sequence-expert escalation blend), B2 (unified loop over quantized event
streams) and the committed newsroom-like synthetic slice are reported in
[`docs/PHASE7-RESULTS.md`](PHASE7-RESULTS.md). Pre-registration and pinned
parameters are in `scripts/bnm-ab/challenge.md`; raw summaries/reports are
under `scripts/bnm-ab/results/phase7-*`. No arm enters engine or adapter
defaults without reviewer sign-off.
