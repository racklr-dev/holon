# bnm.model A/B: Stage 0 contract and Stage 1a synthetic results

Target: `bnm.model` (the weekly online event-count model), not `bnm.lattice`.
No files under `/Users/yogthos/src/bayesian-news-model` were changed (checkout
HEAD `830dcd2dba67add332a7e093e84d22f1fabce5fc`). Stage 1b (GDELT subset) has
not been run yet; it is gated on reporting Stage 1a. Harness and raw results
are committed under `scripts/bnm-ab/`; the Stage 0 contract note and verbatim
configs are in `scripts/bnm-ab/contract.md`.

## Commands and pins

```bash
BNM_DIR=/Users/yogthos/src/bayesian-news-model scripts/bnm-ab/run.sh stage0
BNM_DIR=/Users/yogthos/src/bayesian-news-model scripts/bnm-ab/run.sh stage1a > /tmp/stage1a.out
scripts/bnm-ab/run.sh report scripts/bnm-ab/results/stage1a.edn
```

Stage 0 sanity: one self-only node, 6 channels, stationary Poisson rates
`[2.0 5.0 10.0 1.0 0.5 20.0]`, 300 burn-in / 200 eval, data seed 42, sims 64;
both models saw identical raw-count observation tensors (bnm `:exposure` empty
so `bnm.model/unit` = 1.0, holon raw counts). Predicted point and forecast
means tracked every channel's rate in the same units (e.g. channel y means
`1.880/5.135/10.290/1.000/0.455/19.825`; holon point
`1.890/5.131/10.245/1.004/0.468/19.882`; bnm point
`1.927/5.274/10.460/1.020/0.472/20.400`). Metrics self-test passed; exact
output is in `scripts/bnm-ab/results/stage0.txt`.

Stage 1a: deterministic planted world (data seed 12345, 700 bins, burn-in 500,
eval 500..699), eval seeds 1..12 varying only forecast Monte Carlo seeds (both
models paired), sims 64. Fourteen nodes (8 leaves, 4 mids, 2 regions), 6
channels, lag-1 Poisson excitation with 12 parent->child links (weight 0.7),
5 sibling lateral links (weight 0.5), self excitation on channel 0 (weight
0.2); 42 candidate directed links = 17 true + 25 decoy neighbour candidates.
Configs are each model's defaults (verbatim in `contract.md`); the one labelled
parameter ablation replaces only holon's `:share` with bnm's share map.
Learning and link metrics are deterministic across eval seeds (sd 0 by
construction); Brier/coverage vary with forecast seeds.

## Link recovery (full structure, final model)

Link strength is the maximum over target channels of the source's learned
share of the target's typical rate (same formula for both models; see
`contract.md`). `P@top17` is precision/recall among the 17 highest-scored
links (scale-free); `zeroed <0.02` is the fraction of decoy links below 0.02
share. Per-seed values are identical for seeds 1..12 because structure, data
and learning are deterministic (mean = value, spread 0).

| model / config | AUROC | AUPRC | P@top17 | true mean | decoy mean | decoy median | decoy max | zeroed<0.02 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| holon base | 0.6141 | 0.6456 | 0.5882 | 0.1136 | 0.0759 | 0.0741 | 0.1328 | 0.00 |
| bnm base | 0.8329 | 0.8088 | 0.7647 | 0.0296 | 0.0182 | 0.0176 | 0.0332 | 0.76 |
| holon share-only ablation | 0.8541 | 0.8274 | 0.7059 | 0.0112 | 0.0024 | 0.0020 | 0.0055 | 1.00 |

At a fixed 0.05 share threshold, holon recalls 14/17 true links with precision
0.41 (34 selected) while bnm selects 2/17 with precision 1.0; the threshold is
scale-dependent because holon's base share values are ~4x larger, so AUROC,
AUPRC and P@top17 are the primary comparisons. The labelled share-only
ablation (bnm's `:share` map, all other holon defaults unchanged) closes the
link-recovery gap (AUROC 0.614 -> 0.854, AUPRC 0.646 -> 0.827, decoy
zeroing 0.00 -> 1.00), identifying the default prior-share configuration
(holon `mu 0.5 / self 0.1 / parent 0.2 / neighbor 0.4` vs bnm
`mu 0.8 / self 0.6 / parent 0.05 / neighbor 0.03`) as the main source of this
gap, not the node EM/blending mechanics. It is a labelled ablation, not the
base config.

## Held-out one-step metrics (seeds 1..12, 84 series x 200 bins)

| run | log score | exceedance Brier mean ± sd | 80% coverage mean ± sd | ECE |
|---|---:|---:|---:|---:|
| base-full holon | 1.62228 | 0.16491 ± 0.00038 | 0.9014 ± 0.0028 | 0.0343 |
| base-full bnm | 1.63575 | 0.18397 ± 0.00042 | 0.7852 ± 0.0026 | 0.1083 |
| base-flat holon | 1.62979 | 0.16540 ± 0.00040 | 0.8995 ± 0.0029 | 0.0357 |
| base-flat bnm | 1.64094 | 0.17022 ± 0.00041 | 0.9358 ± 0.0019 | 0.0565 |
| base-clean holon | 1.62040 | 0.16484 ± 0.00049 | 0.9023 ± 0.0028 | 0.0337 |
| base-clean bnm | 1.63629 | 0.18397 ± 0.00030 | 0.7852 ± 0.0032 | 0.1076 |
| holon share ablation (labelled) | 1.62746 | 0.16500 ± 0.00033 | 0.9001 ± 0.0030 | 0.0337 |
| changepoint holon | 1.63004 | 0.16215 ± 0.00047 | 0.9025 ± 0.0030 | 0.0336 |
| changepoint bnm | 1.64199 | 0.18033 ± 0.00025 | 0.7899 ± 0.0035 | 0.1031 |
| changepoint holon + CUSUM (labelled) | 1.63231 | 0.16220 ± 0.00045 | 0.9019 ± 0.0027 | 0.0338 |

Paired `holon - bnm` (negative log/Brier better for holon; per-seed win count
= seeds where holon has lower Brier):

| comparison | log diff | Brier diff mean ± sd | Brier wins | coverage diff |
|---|---:|---:|---:|---:|
| base-full | -0.01347 | -0.01906 ± 0.00035 | 12/12 | +0.1162 |
| base-flat | -0.01115 | -0.00482 ± 0.00049 | 12/12 | -0.0363 |
| base-clean | -0.01588 | -0.01913 ± 0.00051 | 12/12 | +0.1171 |
| share ablation vs bnm (labelled) | -0.00829 | -0.01897 ± 0.00033 | 12/12 | +0.1150 |

Baseline per-seed paired Brier differences (holon - bnm, base-full, seeds
1..12): `-0.018744, -0.018901, -0.018269, -0.019075, -0.019463, -0.018798,
-0.019284, -0.019228, -0.019107, -0.018963, -0.019412, -0.019468`; coverage
differences `0.1166, 0.1109, 0.1140, 0.1167, 0.1140, 0.1206, 0.1181, 0.1140,
0.1153, 0.1176, 0.1173, 0.1197`. All per-run per-seed arrays are in
`scripts/bnm-ab/results/stage1a.edn`.

Holon has lower held-out log score and Brier on all 12 seeds and much lower
exceedance ECE, but its 80% intervals over-cover (0.901 vs target 0.80); bnm's
coverage is close to target (0.785) while its exceedance probabilities are
overconfident in the upper bins (ECE 0.108; pooled bin `[0.9,1.0]` mean
predicted 0.978 vs empirical 0.817, n=97,903; holon same bin 0.951 vs 0.916,
n=45,628).

## Hierarchy benefit (full minus flat; positive = full better)

Both models are trained/evaluated online on the same observations under full
(`:parents`/`:children` present) and flat (removed) structures.

| model | log flat - full | Brier flat - full mean ± sd | full better on Brier |
|---|---:|---:|---:|
| holon | +0.00750 | +0.00049 ± 0.00022 | 12/12 |
| bnm | +0.00519 | -0.01375 ± 0.00050 | 0/12 (flat lower on all 12) |

Both benefit from hierarchy on one-step log score (holon larger improvement).
On exceedance Brier, holon's full hierarchy also helps on all seeds, while bnm's
full hierarchy is worse than flat on Brier (and better on log score), driven by
its coverage/calibration shift (full coverage 0.785/ECE 0.108 vs flat 0.936/ECE
0.057).

## Noise-link cost (full minus clean; positive = decoys hurt)

| model | log cost | Brier cost mean ± sd | seeds with positive Brier cost |
|---|---:|---:|---:|
| holon | +0.00188 | +0.000070 ± 0.000189 | 9/12 |
| bnm | -0.00054 | -0.000004 ± 0.000370 | 5/12 |

Both satisfy the <= 0.0003 Brier cost target on the mean (holon +0.000070,
bnm -0.000004). Holon pays a small positive point log-score cost from decoys
(+0.00188) while bnm's decoy cost on log score is slightly negative within
seed noise; holon also fails to zero decoy weights at the base config (link
table above).

## Changepoint recovery (`r/leaf3`, channel 1, base x3 from bin 500)

Recovery time = first post-shift bin where three consecutive point
predictions are within ±25% of the true post-shift mean 4.05 (200-bin window;
deterministic). Tracked values are this node/channel; overall rows are in the
metrics table above.

| run | recovery bins | tracked log score | tracked Brier mean ± sd | tracked coverage |
|---|---:|---:|---:|---:|
| holon base | 27 | 2.13894 | 0.01135 ± 0.00056 | 0.8383 |
| bnm base | 4 | 2.11627 | 0.01447 ± 0.00136 | 0.9371 |
| holon + CUSUM (labelled) | 27 | 2.13894 | 0.01139 ± 0.00062 | 0.8367 |

Holon's base adaptive level is much slower to track this base-rate shift than
bnm's (27 vs 4 bins), and the optional holon CUSUM config with default
`h=8` did not alarm on this node/channel shift (no regime flag set) and did
not improve recovery; CUSUM is reported as a labelled ablation only, not the
base comparison. Tracked Brier is lower for holon despite slower recovery;
tracked log score is lower for bnm.

## Gaps and go/no-go

Positives for `holon.lattice.model`:
- Beats bnm on held-out one-step log score (-0.01347) and exceedance Brier
  (-0.01906, 12/12 seeds) and has much lower exceedance ECE (0.034 vs 0.108)
  on the base synthetic world.
- Positive hierarchy benefit on log score and Brier; decoy Brier cost within
  the 0.0003 target; comparable or faster wall-clock per run (~7-8 s vs 22-40 s
  for the paired forecast loop).

Exact gaps against bnm:
1. **Link recovery / noise zeroing (node-level signal task).** Base holon
   AUROC 0.614/AUPRC 0.646/P@top17 0.588/zeroed 0.00 vs bnm 0.833/0.809/0.765/0.76.
   The labelled share-only ablation (bnm share map; other holon defaults
   unchanged) reaches 0.854/0.827/0.706/1.00, so there is a credible targeted
   parity path in default prior shares / prior pooling rather than a missing
   learning mechanism.
2. **80% interval calibration.** Holon over-covers (0.901 vs target 0.80);
   bnm is close (0.785) and has spread/coverage recalibration in its workflow.
   Holon's interval width needs coverage-based calibration parity.
3. **Changepoint response.** Holon base recovers in 27 bins vs bnm 4 on the
   shifted node/channel; the optional CUSUM ablation with current defaults
   did not alarm on this moderate shift. Faster local-level/forgetting
   response or a more sensitive CUSUM warmup/threshold needs targeted work.
4. **Decoy log-score cost / zeroing.** Although Brier cost is within target,
   holon's base decoys are never zeroed and add +0.00188 log score; bnm's
   shrinkage zeros 76% of decoys and has no log-score cost.

Recommendation: **do not claim drop-in replacement yet** on node-level
link/signal tasks and coverage calibration, but the evidence supports a
credible targeted parity path (prior-share/default parity or pooling, spread
coverage calibration, changepoint tracking). Stage 1b (GDELT subset) was not
started pending this Stage 1a report and review decision. No parity features
were added to holon; bnm is untouched.
