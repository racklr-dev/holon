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
BNM_AB_UNITS=raw BNM_AB_MC_SEEDS=1 scripts/bnm-ab/run.sh stage1b > /tmp/stage1b-raw.out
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
| holon base (Stage 2 A defaults) | 0.809 ± 0.058 | 0.802 ± 0.054 | 0.686 ± 0.063 | 0.973 ± 0.036 | 0.0207 ± 0.0074 | 0.0061 ± 0.0010 | 0.0199 ± 0.0086 |
| bnm base | 0.776 ± 0.045 | 0.760 ± 0.060 | 0.686 ± 0.046 | 0.620 ± 0.075 | 0.0307 ± 0.0027 | 0.0200 ± 0.0010 | 0.0356 ± 0.0057 |
| holon legacy-default ablation (labelled) | 0.530 ± 0.081 | 0.524 ± 0.082 | 0.466 ± 0.108 | 0.000 ± 0.000 | 0.1192 ± 0.0265 | 0.0926 ± 0.0127 | 0.2503 ± 0.0585 |

Paired holon - bnm per world: base-full AUROC `+0.0327 ± 0.0826` (holon higher
on `9/12` worlds), AUPRC `+0.0426 ± 0.0823` (9/12), P@top17 `0.0000 ± 0.0938`
(higher 4/12, ties 4/12), zeroed fraction `+0.3533 ± 0.0884` (12/12), decoy
mean `-0.0140 ± 0.0015` (holon lower all 12), true mean
`-0.0100 ± 0.0056` (holon lower 11/12; conservative shares). Legacy-default
ablation vs bnm: AUROC `-0.246 ± 0.102` (0/12), AUPRC `-0.235 ± 0.104` (0/12),
P@top17 `-0.221 ± 0.110` (0/12), zeroed `-0.620 ± 0.075` (0/12). Stage 2 A
bnm-like share defaults with `:prior-weight 0.5` close the link gap: AUROC/
AUPRC now lead bnm on most worlds, P@top17 ties in mean, 97% of decoys are
zeroed, and true/decoy mean shares are much smaller and sparse.

### Held-out one-step metrics across 12 worlds (mean ± sd)

`log` is Poisson log score from point mean, `brier` exceedance Brier,
`crps` empirical CRPS, `coverage` 80% interval coverage, `ece` pooled
exceedance reliability error.

| run | log score | Brier | CRPS | coverage | ECE |
|---|---:|---:|---:|---:|---:|
| base-full holon (Stage 2 A defaults) | 1.62997 ± 0.00516 | 0.16393 ± 0.00166 | 0.75884 ± 0.00437 | 0.9018 ± 0.0019 | 0.0366 ± 0.0025 |
| base-full bnm | 1.63699 ± 0.00515 | 0.18108 ± 0.00192 | 0.78476 ± 0.00415 | 0.7864 ± 0.0033 | 0.1071 ± 0.0020 |
| base-flat holon | 1.63271 ± 0.00517 | 0.16434 ± 0.00162 | 0.76091 ± 0.00440 | 0.9006 ± 0.0019 | 0.0386 ± 0.0022 |
| base-flat bnm | 1.64332 ± 0.00534 | 0.16908 ± 0.00139 | 0.77361 ± 0.00490 | 0.9348 ± 0.0013 | 0.0615 ± 0.0020 |
| base-clean holon | 1.62998 ± 0.00516 | 0.16392 ± 0.00167 | 0.75884 ± 0.00442 | 0.9016 ± 0.0020 | 0.0365 ± 0.0026 |
| base-clean bnm | 1.63750 ± 0.00517 | 0.18106 ± 0.00192 | 0.78398 ± 0.00428 | 0.7838 ± 0.0027 | 0.1064 ± 0.0017 |
| holon legacy-default ablation (labelled) | 1.62673 ± 0.00515 | 0.16385 ± 0.00163 | 0.75625 ± 0.00452 | 0.9025 ± 0.0020 | 0.0369 ± 0.0030 |
| changepoint holon | 1.64277 ± 0.00613 | 0.16068 ± 0.00179 | 0.76885 ± 0.00510 | 0.8984 ± 0.0025 | 0.0368 ± 0.0021 |
| changepoint bnm | 1.64968 ± 0.00649 | 0.17811 ± 0.00227 | 0.79583 ± 0.00543 | 0.7876 ± 0.0017 | 0.1053 ± 0.0021 |
| changepoint holon + CUSUM (labelled) | 1.64353 ± 0.00626 | 0.16071 ± 0.00179 | 0.76953 ± 0.00511 | 0.8987 ± 0.0023 | 0.0365 ± 0.0023 |

Paired holon - bnm per world (negative = holon lower/better for
log/Brier/CRPS/ECE; coverage diff is raw holon - bnm; wins = worlds holon
lower):

| comparison | log diff | Brier diff | CRPS diff | coverage diff | ECE diff |
|---|---:|---:|---:|---:|---:|
| base-full | -0.00702 ± 0.00080 (12/12) | -0.01715 ± 0.00081 (12/12) | -0.02593 ± 0.00175 (12/12) | +0.1153 ± 0.0038 | -0.0706 ± 0.0026 (12/12) |
| base-flat | -0.01060 ± 0.00088 (12/12) | -0.00474 ± 0.00082 (12/12) | -0.01269 ± 0.00157 (12/12) | -0.0342 ± 0.0015 | -0.0228 ± 0.0037 (12/12) |
| base-clean | -0.00752 ± 0.00082 (12/12) | -0.01714 ± 0.00079 (12/12) | -0.02514 ± 0.00172 (12/12) | +0.1178 ± 0.0035 | -0.0700 ± 0.0025 (12/12) |
| legacy-default ablation vs bnm | -0.01026 ± 0.00141 (12/12) | -0.01723 ± 0.00101 (12/12) | -0.02852 ± 0.00225 (12/12) | +0.1161 ± 0.0042 | -0.0702 ± 0.0028 (12/12) |

Holon is lower on log score, Brier, CRPS and ECE on every world on base-full,
base-flat, base-clean and legacy-default; Stage 2 A defaults trade a small
log/CRPS difference versus legacy default (1.6300 vs 1.6267 log) for the link
recovery and decoy gains above. Its 80% intervals still over-cover (0.902 vs
target 0.80) while bnm's coverage is near target (0.786) but its exceedance
probabilities are overconfident (ECE 0.107, top reliability bins over-predict
exceedance).

### Hierarchy and decoy ablations across 12 worlds (mean ± sd)

| effect | log score diff | Brier diff | CRPS diff | worlds full better / positive |
|---|---:|---:|---:|---:|
| holon hierarchy (flat - full; positive = full better) | +0.00274 ± 0.00028 | +0.00040 ± 0.00017 | +0.00208 ± 0.00046 | log 12/12, Brier 12/12, CRPS 12/12 |
| bnm hierarchy (flat - full) | +0.00632 ± 0.00051 | -0.01200 ± 0.00092 | -0.01116 ± 0.00179 | log 12/12, Brier 0/12, CRPS 0/12 (flat better Brier/CRPS) |
| holon decoy cost (full - clean; positive = decoys hurt) | -0.00001 ± 0.00002 | +0.00001 ± 0.00004 | +0.00000 ± 0.00023 | log 5/12, Brier 8/12, CRPS 6/12 |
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
| holon base | 19.92 ± 4.08 | 2.18847 ± 0.04848 | 0.01601 ± 0.01139 | 1.19820 ± 0.04712 | 0.8475 ± 0.0229 |
| bnm base | 13.92 ± 4.29 | 2.17196 ± 0.04701 | 0.02083 ± 0.01120 | 1.25328 ± 0.04954 | 0.9296 ± 0.0123 |
| holon + CUSUM (labelled) | 17.17 ± 5.44 | 2.18613 ± 0.04610 | 0.01613 ± 0.01146 | 1.20066 ± 0.04531 | 0.8479 ± 0.0212 |

Paired holon - bnm: recovery `+6.00 ± 3.22` bins (holon faster on 0/12), tracked
log `+0.01652 ± 0.00620` (0/12 holon lower), tracked Brier
`-0.00482 ± 0.00135` (holon lower 12/12), tracked CRPS `-0.05508 ± 0.01599`
(holon lower 12/12), tracked coverage `-0.0821 ± 0.0220` (holon closer to
0.80). Optional CUSUM vs base holon: recovery `-2.75 ± 4.03` bins (faster on
5/12 worlds), tracked log `-0.00234 ± 0.00727` (better on 9/12), Brier/CRPS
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
| holon | 6.87935 | 0.13167 | 12.40695 | 0.5302 | 0.1180 |

Paired holon - bnm on the same 159,000 rows: log `-0.14695` mean (holon lower
on 88,776 rows), Brier `+0.02284` (holon lower on 76,060 rows), CRPS
`+1.21969` (holon lower on 68,002 rows); mean paired Brier sd 0.1876, CRPS sd
11.969 (dominated by high-volume nodes). Stage 2 A defaults give holon a
better mean raw log score than bnm, but bnm remains better on Brier, CRPS and
especially calibration: bnm coverage 0.864 and ECE 0.011 versus holon
coverage 0.530 and ECE 0.118. Both models beat persistence/3-bin mean/
climatology on log score and CRPS; bnm beats all baselines on Brier and ECE
as well, while holon's interval under-coverage and exceedance calibration
remain clear Stage 1b gaps for Stage 2 B.

### Normalized-unit contract results (production bnm exposure state)

Normalized contract, two nested forecast MC seeds `[1 2]` (159,000 point
rows; 318,000 distributional row-seeds):

| method | log score | exceedance Brier | CRPS | 80% coverage | ECE |
|---|---:|---:|---:|---:|---:|
| persistence | 2.02545 | 0.26313 | 0.96141 | 0.7346 | 0.3140 |
| 3-bin mean | 1.38534 | 0.23646 | 0.91138 | 0.7909 | 0.2917 |
| running climatology | 1.41925 | 0.20070 | 1.16525 | 0.8158 | 0.2393 |
| bnm | 1.18861 | 0.10961 | 0.80924 | 0.8636 | 0.0209 |
| holon | 1.19384 | 0.21283 | 0.83588 | 0.8459 | 0.2686 |

Paired holon - bnm (n-log 159,000, n-dist 318,000): log mean `+0.00522`
(holon lower on 76,821 rows), Brier mean `+0.10322` (holon lower on 86,178
rows), CRPS mean `+0.02664` (holon lower on 135,433 CRPS row-seeds); bnm is
better on every metric, with holon coverage 0.846 and ECE 0.269 vs bnm 0.864
and 0.021. Both models beat persistence/3-bin/climatology on log score and
CRPS; bnm also beats all baselines on Brier and ECE, while holon's Brier/ECE
are worse than running climatology's (0.2007/0.2393).

Macro averages equal the micro values here because each series has the same
number of eval rows. Volume-stratum table (low / mid / high burn-in-volume
terciles; normalized contract, mean per method):

| method | low log / Brier / CRPS / cov | mid log / Brier / CRPS / cov | high log / Brier / CRPS / cov |
|---|---|---|---|
| persistence | 1.349 / 0.309 / 0.124 / 0.771 | 1.934 / 0.398 / 0.402 / 0.748 | 2.793 / 0.083 / 2.358 / 0.684 |
| 3-bin mean | 0.654 / 0.296 / 0.117 / 0.804 | 1.016 / 0.356 / 0.374 / 0.834 | 2.486 / 0.057 / 2.243 / 0.735 |
| climatology | 0.355 / 0.299 / 0.117 / 0.867 | 0.965 / 0.286 / 0.396 / 0.919 | 2.938 / 0.017 / 2.983 / 0.661 |
| bnm | 0.329 / 0.193 / 0.094 / 0.898 | 0.870 / 0.125 / 0.302 / 0.876 | 2.366 / 0.011 / 2.032 / 0.817 |
| holon | 0.333 / 0.289 / 0.111 / 0.846 | 0.879 / 0.313 / 0.353 / 0.913 | 2.370 / 0.036 / 2.043 / 0.780 |

High-volume strata carry the large absolute log/CRPS values; on low-volume
strata bnm/holon log scores are close (0.329 vs 0.333) while Brier/CRPS/
calibration remain clearly better for bnm. Raw-contract macro equals micro
too; its high-volume raw strata dominate absolute log/CRPS: bnm low/mid/high
log 2.38/5.06/13.64, Brier 0.193/0.125/0.0087, CRPS 1.28/4.09/28.19,
coverage 0.912/0.880/0.801; holon log 2.39/5.03/13.22, Brier
0.240/0.147/0.0082, CRPS 1.42/4.55/31.25, coverage 0.774/0.489/0.327. The
full low/mid/high table for all five methods is in
`scripts/bnm-ab/results/stage1b-report.txt` and
`stage1b-normalized-report.txt`.

## Gaps and go/no-go (updated after Stage 2 A)

Stage 2 A changed holon's default prior shares to bnm's sparse hierarchical
shares and `:prior-weight 0.5`. Multi-world Stage 1a and both Stage 1b
contracts were rerun with the new defaults; bnm and the legacy-default
ablation are unchanged in config.

Addressed in Stage 2 A:
- **Node-level link recovery/zeroing.** Base holon AUROC 0.809 vs bnm 0.776
  (paired +0.033 ± 0.083, holon higher on 9/12 worlds), AUPRC 0.802 vs 0.760
  (9/12), P@top17 0.686 vs 0.686 (mean tie; higher 4/12), decoy zeroing 0.973
  vs 0.620 (12/12), decoy mean 0.006 vs 0.020 (lower all worlds).
- **Decoy log/CRPS cost.** Full-minus-clean decoy cost is within rounding of
  zero: log -0.00001, Brier +0.00001, CRPS +0.00000 (vs legacy +0.00122/
  +0.00012/+0.00135); 97% of decoys zeroed vs 0% legacy.

Remaining gaps for Stage 2 B/C:
1. **80% coverage calibration and dispersion.** Stage 1a holon still
   over-covers (0.902 vs 0.80 target) while bnm is near target (0.786); on
   Stage 1b raw GDELT counts holon under-covers badly (0.530 vs bnm 0.864)
   and has ECE 0.118 vs bnm 0.011. Normalized holon coverage is 0.846 vs bnm
   0.864 but ECE is 0.269 vs 0.021. Holon needs learned dispersion/coverage
   calibration before drop-in claims.
2. **Changepoint responsiveness.** With Stage 2 A defaults, base holon
   recovery is 19.92 vs bnm 13.92 bins (`+6.00 ± 3.22`, 0/12 faster) and
   tracked log worse by 0.0165; labelled CUSUM helps recovery on 5/12 worlds
   (-2.75 bins mean) and tracked log on 9/12, but base remains slower. Stage
   2 C targets adaptive level/forgetting or CUSUM defaults.
3. **Stage 1b (real early GDELT subset, raw and normalized contracts):** bnm
   is still better on Brier/CRPS/coverage/ECE in both contracts and on log in
   normalized. Raw: log 7.026 vs 6.879 (holon now better on mean log), Brier
   0.1088 vs 0.1317, CRPS 11.187 vs 12.407, coverage 0.864 vs 0.530, ECE
   0.011 vs 0.118. Normalized (two MC seeds): log 1.1886 vs 1.1938, Brier
   0.1096 vs 0.2128, CRPS 0.8092 vs 0.8359, coverage 0.864 vs 0.846, ECE
   0.021 vs 0.269. Both Stage 1b contracts are single early-window,
   static-structure bounded runs; full bnm.train --every 13 backtesting
   remains Stage 3. Raw bypasses exposure normalization; normalized uses
   production bnm exposure state but feeds fractional normalized counts to
   holon's Poisson draws.

Recommendation: **still no-go on claiming drop-in replacement**; Stage 2 A
closes link recovery and decoy cost. Stage 2 B (dispersion/coverage and
exceedance calibration) and Stage 2 C (changepoint responsiveness) remain
before Stage 2 D/full workflow parity. bnm is untouched.

## Pinned hashes

See `scripts/bnm-ab/contract.md` and
`scripts/bnm-ab/results/gdelt-subset-hashes.txt`. Key result pins:

```
4603c11c8874ba1b3c532a910073b9bfe35ddf592eb0b08063b8019b07d59bb7  results/stage1a-multiworld.edn
b566a1b4cf5b71107154e1574722762d9764d1ae43754e7165386d6b08a57bcc  results/stage1b.edn (raw)
4fe9efbc922146f273e13459d420cee5646cf33d82842959310388cdd4d6023c  results/stage1b-normalized.edn
e43a090111426bc3e2f4728d4d9be46e50c8549cd5cbd499b27babd7afdce00c  results/gdelt-subset-manifest.edn
186bf4ee3253e7a346a114b1db5667f9229e7977a4ebd8a94d77933a1927c17b  early GDELT bins 469..768 source extract
ccebca840c3dd538941608f117b66097099c59421a762f4b7bbaf93691672f73  subset.raw.tsv
b9c007fb46812202151ab2be40f78e01e997c95295c037073ae3c7af345e9937  subset.norm.tsv
```
