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
scripts/bnm-ab/run.sh stage1b > /tmp/stage1b.out
scripts/bnm-ab/run.sh report-1b scripts/bnm-ab/results/stage1b.edn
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
| holon base | 0.530 ± 0.081 | 0.524 ± 0.082 | 0.466 ± 0.108 | 0.000 ± 0.000 | 0.119 ± 0.027 | 0.093 ± 0.013 | 0.250 ± 0.058 |
| bnm base | 0.776 ± 0.045 | 0.760 ± 0.060 | 0.686 ± 0.046 | 0.620 ± 0.075 | 0.031 ± 0.003 | 0.020 ± 0.001 | 0.036 ± 0.006 |
| holon share-only ablation (labelled) | 0.748 ± 0.058 | 0.712 ± 0.060 | 0.618 ± 0.064 | 0.973 ± 0.036 | 0.016 ± 0.009 | 0.004 ± 0.001 | 0.021 ± 0.011 |

Paired holon - bnm per world: base-full AUROC `-0.246 ± 0.102` (holon higher on
`0/12` worlds), AUPRC `-0.235 ± 0.104` (0/12), P@top17 `-0.221 ± 0.110` (0/12),
zeroed fraction `-0.620 ± 0.075` (0/12). Share ablation vs bnm: AUROC
`-0.028 ± 0.086` (wins 4/12), AUPRC `-0.048 ± 0.091` (2/12), P@top17
`-0.069 ± 0.090` (2/12), zeroed `+0.353 ± 0.090` (12/12), decoy mean
`-0.0158 ± 0.0017` (holon lower all 12). The base link gap is robust across
worlds; the default prior-share ablation brings AUROC/AUPRC to near parity,
zeros 97% of decoys, and lowers decoy mean/true mean.

### Held-out one-step metrics across 12 worlds (mean ± sd)

`log` is Poisson log score from point mean, `brier` exceedance Brier,
`crps` empirical CRPS, `coverage` 80% interval coverage, `ece` pooled
exceedance reliability error.

| run | log score | Brier | CRPS | coverage | ECE |
|---|---:|---:|---:|---:|---:|
| base-full holon | 1.62673 ± 0.00515 | 0.16385 ± 0.00163 | 0.75625 ± 0.00452 | 0.9025 ± 0.0020 | 0.0369 ± 0.0030 |
| base-full bnm | 1.63699 ± 0.00515 | 0.18108 ± 0.00192 | 0.78476 ± 0.00415 | 0.7864 ± 0.0033 | 0.1071 ± 0.0020 |
| base-flat holon | 1.63281 ± 0.00516 | 0.16426 ± 0.00153 | 0.76126 ± 0.00439 | 0.9001 ± 0.0017 | 0.0380 ± 0.0024 |
| base-flat bnm | 1.64332 ± 0.00534 | 0.16908 ± 0.00139 | 0.77361 ± 0.00490 | 0.9348 ± 0.0013 | 0.0615 ± 0.0020 |
| base-clean holon | 1.62551 ± 0.00517 | 0.16373 ± 0.00162 | 0.75490 ± 0.00484 | 0.9030 ± 0.0024 | 0.0367 ± 0.0026 |
| base-clean bnm | 1.63750 ± 0.00517 | 0.18106 ± 0.00192 | 0.78398 ± 0.00428 | 0.7838 ± 0.0027 | 0.1064 ± 0.0017 |
| holon share ablation (labelled) | 1.63012 ± 0.00519 | 0.16385 ± 0.00163 | 0.75911 ± 0.00437 | 0.9013 ± 0.0020 | 0.0361 ± 0.0028 |
| changepoint holon | 1.63966 ± 0.00591 | 0.16055 ± 0.00184 | 0.76633 ± 0.00505 | 0.8998 ± 0.0025 | 0.0365 ± 0.0021 |
| changepoint bnm | 1.64968 ± 0.00649 | 0.17811 ± 0.00227 | 0.79583 ± 0.00543 | 0.7876 ± 0.0017 | 0.1053 ± 0.0021 |
| changepoint holon + CUSUM (labelled) | 1.64110 ± 0.00623 | 0.16060 ± 0.00190 | 0.76773 ± 0.00530 | 0.8992 ± 0.0028 | 0.0370 ± 0.0028 |

Paired holon - bnm per world (negative = holon lower/better for
log/Brier/CRPS/ECE; coverage diff is raw holon - bnm; wins = worlds holon
lower):

| comparison | log diff | Brier diff | CRPS diff | coverage diff | ECE diff |
|---|---:|---:|---:|---:|---:|
| base-full | -0.01026 ± 0.00141 (12/12) | -0.01723 ± 0.00101 (12/12) | -0.02852 ± 0.00225 (12/12) | +0.1161 ± 0.0042 | -0.0702 ± 0.0028 (12/12) |
| base-flat | -0.01051 ± 0.00103 (12/12) | -0.00482 ± 0.00080 (12/12) | -0.01235 ± 0.00134 (12/12) | -0.0347 ± 0.0015 | -0.0234 ± 0.0035 (12/12) |
| base-clean | -0.01198 ± 0.00139 (12/12) | -0.01733 ± 0.00095 (12/12) | -0.02909 ± 0.00182 (12/12) | +0.1192 ± 0.0038 | -0.0698 ± 0.0025 (12/12) |
| share ablation vs bnm | -0.00687 ± 0.00095 (12/12) | -0.01723 ± 0.00085 (12/12) | -0.02566 ± 0.00182 (12/12) | +0.1149 ± 0.0040 | -0.0710 ± 0.0033 (12/12) |

Holon is lower on log score, Brier, CRPS and ECE on every world on base-full,
base-flat, base-clean and share ablation; its 80% intervals over-cover
(0.902 vs target 0.80) while bnm's coverage is near target (0.786) but its
exceedance probabilities are overconfident (ECE 0.107, top reliability bins
over-predict exceedance). ECE is lower for holon on every world.

### Hierarchy and decoy ablations across 12 worlds (mean ± sd)

| effect | log score diff | Brier diff | CRPS diff | worlds full better / positive |
|---|---:|---:|---:|---:|
| holon hierarchy (flat - full; positive = full better) | +0.00608 ± 0.00103 | +0.00041 ± 0.00027 | +0.00501 ± 0.00084 | log 12/12, Brier 11/12, CRPS 12/12 |
| bnm hierarchy (flat - full) | +0.00632 ± 0.00051 | -0.01200 ± 0.00092 | -0.01116 ± 0.00179 | log 12/12, Brier 0/12, CRPS 0/12 (flat better Brier/CRPS) |
| holon decoy cost (full - clean; positive = decoys hurt) | +0.00122 ± 0.00026 | +0.00012 ± 0.00019 | +0.00135 ± 0.00072 | log 12/12, Brier 9/12, CRPS 11/12 |
| bnm decoy cost (full - clean) | -0.00051 ± 0.00005 | +0.00002 ± 0.00034 | +0.00078 ± 0.00107 | log 0/12, Brier 6/12, CRPS 8/12 |

Both improve log score with hierarchy (similar magnitude, 12/12 worlds).
Holon's full hierarchy also improves Brier/CRPS on almost all worlds; bnm's
full hierarchy hurts Brier and CRPS on all worlds (its flat model has coverage
0.935/ECE 0.062 vs full 0.786/0.107). Decoy Brier cost is <= 0.0003 for both
mean values; holon pays a small positive log/CRPS cost and fails to zero base
decoys, while bnm decoy cost on log score is slightly negative.

### Changepoint recovery across 12 worlds (`r/leaf3` channel 1, base x3)

| run | recovery bins | tracked log | tracked Brier | tracked CRPS | tracked coverage |
|---|---:|---:|---:|---:|---:|
| holon base | 20.92 ± 3.96 | 2.19713 ± 0.04890 | 0.01629 ± 0.01141 | 1.20416 ± 0.04772 | 0.8463 ± 0.0223 |
| bnm base | 13.92 ± 4.29 | 2.17196 ± 0.04701 | 0.02083 ± 0.01120 | 1.25328 ± 0.04954 | 0.9296 ± 0.0123 |
| holon + CUSUM (labelled) | 16.75 ± 5.22 | 2.19091 ± 0.04701 | 0.01628 ± 0.01146 | 1.20696 ± 0.04624 | 0.8438 ± 0.0219 |

Paired holon - bnm: recovery `+7.00 ± 2.70` bins (holon faster on 0/12), tracked
log `+0.02517 ± 0.01131` (0/12 holon lower), tracked Brier
`-0.00453 ± 0.00144` (holon lower 12/12), tracked CRPS `-0.04913 ± 0.02107`
(holon lower 12/12), tracked coverage `-0.0833 ± 0.0219` (holon closer to
0.80). Optional CUSUM vs base holon: recovery `-4.17 ± 4.04` bins (faster on
8/12 worlds), tracked log `-0.00622 ± 0.00738` (better on 9/12), Brier/CRPS
near-zero difference. Base holon remains slower than bnm on recovery/tracked
log; CUSUM helps partially and is reported as a labelled ablation.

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
  evaluation rows (265 nodes x 6 channels x 100 bins). Raw contract: one
  forecast MC seed (1). Normalized contract: two nested forecast MC seeds
  `[1 2]`, paired between models (318,000 distributional row-seeds; point log
  score over 159,000 rows). Sims 64 for both models; baselines use Poisson
  draws with a deterministic RNG per MC seed for distributional metrics and
  exact Poisson log score at point mean. Metrics are reported micro, macro
  (equal-weight per-series mean; identical numerically here because every
  series is observed each bin) and by burn-in-volume terciles (low/mid/high,
  530 series each).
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

| method | log score | exceedance Brier | CRPS | 80% coverage | ECE |
|---|---:|---:|---:|---:|---:|
| persistence (last bin) | 19.64702 | 0.17125 | 15.27802 | 0.4358 | 0.1526 |
| 3-bin mean | 9.96413 | 0.13607 | 14.39722 | 0.4853 | 0.1093 |
| running climatology | 11.16679 | 0.13590 | 19.05504 | 0.4935 | 0.1201 |
| bnm | 7.02630 | 0.10883 | 11.18727 | 0.8642 | 0.0114 |
| holon | 7.18448 | 0.13260 | 12.83092 | 0.5237 | 0.1194 |

Paired holon - bnm on the same 159,000 rows: log `+0.15819` mean (holon
higher/worse; holon lower on 81,716 rows, bnm on 77,284), Brier `+0.02377`
(holon lower on 76,091 rows), CRPS `+1.64366` (holon lower on 68,714 rows);
mean paired Brier sd 0.1916, CRPS sd 16.644 (dominated by high-volume nodes),
so per-row win counts and mean differences both point to bnm better on this
raw-count subset, especially calibration: bnm coverage 0.864 and ECE 0.011
versus holon coverage 0.524 and ECE 0.119. Both models beat persistence/3-bin
mean/climatology on log score and CRPS; bnm beats all baselines on Brier and
ECE as well, while holon's interval under-coverage and exceedance calibration
are clear Stage 1b gaps.

### Normalized-unit contract results (production bnm exposure state)

Normalized contract, two nested forecast MC seeds `[1 2]` (159,000 point
rows; 318,000 distributional row-seeds):

| method | log score | exceedance Brier | CRPS | 80% coverage | ECE |
|---|---:|---:|---:|---:|---:|
| persistence | 2.02545 | 0.26313 | 0.96141 | 0.7346 | 0.3140 |
| 3-bin mean | 1.38534 | 0.23646 | 0.91138 | 0.7909 | 0.2917 |
| running climatology | 1.41925 | 0.20070 | 1.16525 | 0.8158 | 0.2393 |
| bnm | 1.18861 | 0.10961 | 0.80924 | 0.8636 | 0.0209 |
| holon | 1.20808 | 0.21273 | 0.85365 | 0.8451 | 0.2683 |

Paired holon - bnm (n-log 159,000, n-dist 318,000): log mean `+0.01946`
(holon lower on 75,704 rows), Brier mean `+0.10312`, CRPS mean `+0.04441`
(holon lower on 86,229 Brier rows and 134,275 CRPS row-seeds); bnm is better
on every metric, with holon coverage 0.845 and ECE 0.268 vs bnm 0.864 and
0.021. Both models beat persistence/3-bin/climatology on log score and CRPS;
bnm also beats all baselines on Brier and ECE, while holon's Brier/ECE are
worse than running climatology's (0.2007/0.2393).

Macro averages equal the micro values here because each series has the same
number of eval rows. Volume-stratum table (low / mid / high burn-in-volume
terciles; normalized contract, mean per method):

| method | low log / Brier / CRPS / cov | mid log / Brier / CRPS / cov | high log / Brier / CRPS / cov |
|---|---|---|---|
| persistence | 1.349 / 0.309 / 0.124 / 0.771 | 1.934 / 0.398 / 0.402 / 0.748 | 2.793 / 0.083 / 2.358 / 0.684 |
| 3-bin mean | 0.654 / 0.296 / 0.117 / 0.804 | 1.016 / 0.356 / 0.374 / 0.834 | 2.486 / 0.057 / 2.243 / 0.735 |
| climatology | 0.355 / 0.299 / 0.117 / 0.867 | 0.965 / 0.286 / 0.396 / 0.919 | 2.938 / 0.017 / 2.983 / 0.661 |
| bnm | 0.329 / 0.193 / 0.094 / 0.898 | 0.870 / 0.125 / 0.302 / 0.876 | 2.366 / 0.011 / 2.032 / 0.817 |
| holon | 0.334 / 0.290 / 0.111 / 0.847 | 0.883 / 0.313 / 0.356 / 0.913 | 2.407 / 0.035 / 2.094 / 0.776 |

High-volume strata carry the large absolute log/CRPS values; on low-volume
strata bnm/holon log scores are close (0.329 vs 0.334) while Brier/CRPS/
calibration remain clearly better for bnm. Raw-contract macro equals micro
too; its high-volume raw strata dominate absolute log/CRPS: bnm low/mid/high
log 2.38/5.06/13.64, Brier 0.193/0.125/0.0087, CRPS 1.28/4.09/28.19,
coverage 0.912/0.880/0.801; holon log 2.41/5.13/14.01, Brier
0.242/0.148/0.0083, CRPS 1.42/4.62/32.45, coverage 0.774/0.482/0.315. The
full low/mid/high table for all five methods is in
`scripts/bnm-ab/results/stage1b-report.txt` and
`stage1b-normalized-report.txt`. Raw/normalized baseline numbers use the
updated MC-stream baseline RNG, so legacy single-seed values shift only at
the fourth decimal.

## Gaps and go/no-go (updated after multi-world Stage 1a + Stage 1b)

Robust positive findings for `holon.lattice.model`:
- Multi-world Stage 1a (12 independent worlds): holon beats bnm on held-out
  log score (`-0.01026 ± 0.00141`, 12/12), Brier (`-0.01723 ± 0.00101`,
  12/12), CRPS (`-0.02852 ± 0.00225`, 12/12) and ECE (`-0.0702 ± 0.0028`,
  12/12); it also has positive hierarchy benefit on log/Brier/CRPS and decoy
  Brier cost within 0.0003 in mean.
- `:samples? true` in holon forecast exposes exact draws for distributional
  CRPS without changing default outputs; CRPS is now part of the frozen
  harness.

Exact gaps:
1. **Node-level link recovery/zeroing.** Base holon AUROC 0.530 vs bnm 0.776
   (paired -0.246 ± 0.102, 0/12 worlds holon better), AUPRC 0.524 vs 0.760,
   P@top17 0.466 vs 0.686, decoy zeroing 0 vs 0.620. The labelled share-only
   ablation reaches AUROC 0.748, AUPRC 0.712, zeroing 0.973 and decoy mean
   0.004 (AUROC/AP near parity, 4/12 wins; zeroing 12/12), confirming default
   prior-share parity/pooling as the main targeted fix.
2. **80% coverage calibration and dispersion.** Stage 1a holon over-covers
   (0.902 vs 0.80 target) while bnm is near target (0.786); on Stage 1b raw
   GDELT counts holon under-covers badly (0.524 vs bnm 0.864) and has ECE
   0.119 vs bnm 0.011. Holon needs learned spread/coverage calibration (and
   dispersion handling) before drop-in claims.
3. **Changepoint responsiveness.** Base holon recovery is 20.92 vs bnm 13.92
   bins on multi-world (`+7.00 ± 2.70`, 0/12 faster) and tracked log score is
   worse by 0.0252; CUSUM helps recovery on 8/12 worlds (-4.17 bins mean) and
   tracked log on 9/12, but base remains slower. Need targeted adaptive
   level/forgetting or CUSUM sensitivity tuning.
4. **Decoy log/CRPS cost.** Decoy Brier cost is within target, but holon has
   positive mean log cost +0.00122 and CRPS cost +0.00135 across worlds and
   never zeroes base decoys; bnm's log cost is slightly negative.
5. **Stage 1b (real early GDELT subset, raw and normalized contracts):** bnm
   dominates holon on every metric in both contracts. Raw: log 7.026 vs
   7.184, Brier 0.1088 vs 0.1326, CRPS 11.187 vs 12.831, coverage 0.864 vs
   0.524, ECE 0.011 vs 0.119. Normalized (two MC seeds): log 1.1886 vs
   1.2081, Brier 0.1096 vs 0.2127, CRPS 0.8092 vs 0.8537, coverage 0.864 vs
   0.845, ECE 0.021 vs 0.268. Holon beats the three simple baselines on
   log/CRPS but not on Brier/ECE vs bnm (and in normalized, Brier/ECE are
   worse than running climatology). Both Stage 1b contracts are single
   early-window, static-structure bounded runs; full bnm.train --every 13
   backtesting remains Stage 3. Raw bypasses exposure normalization;
   normalized uses production bnm exposure state but feeds fractional
   normalized counts to holon's Poisson draws.

Recommendation: **still no-go on claiming drop-in replacement**; the
multi-world rerun confirms a credible targeted parity path (default
prior-share/pooling parity, coverage/spread calibration with CRPS/PIT/coverage
scoring, changepoint responsiveness, then full workflow structure/forecast
parity). No Stage 2 parity changes were made; bnm is untouched.

## Pinned hashes

See `scripts/bnm-ab/contract.md` and
`scripts/bnm-ab/results/gdelt-subset-hashes.txt`. Key result pins:

```
886de10b5ddc454dbe9006ebb6bc6553949d3d3c15277c989b3b58f252683f5d  results/stage1a-multiworld.edn
c840fd8f80b837a50e7560d5ffa11e7170ec3b95c5bcee9fbd9f668d8d3ee75e  results/stage1b.edn (raw)
718c889a3804ba859de5a716f8ae946dd3338e22ed93cc19d6b718bd5992363d  results/stage1b-normalized.edn
e43a090111426bc3e2f4728d4d9be46e50c8549cd5cbd499b27babd7afdce00c  results/gdelt-subset-manifest.edn
186bf4ee3253e7a346a114b1db5667f9229e7977a4ebd8a94d77933a1927c17b  early GDELT bins 469..768 source extract
ccebca840c3dd538941608f117b66097099c59421a762f4b7bbaf93691672f73  subset.raw.tsv
b9c007fb46812202151ab2be40f78e01e997c95295c037073ae3c7af345e9937  subset.norm.tsv
```
