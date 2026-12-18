# Phase 7 post-parity challenge results

Pre-registration and pinned parameters: `scripts/bnm-ab/challenge.md` (section
1 Stage 3 arms, section 2 design, section 3 pre-run parameter pins and the
committed synthetic generator parameters/hash). No engine or bnm-adapter
defaults were changed. All results below are on the pre-registered slices and
metric definitions; raw summaries are under `scripts/bnm-ab/results/`.

## Stage 3 bounded challenge

Raw outputs: `scripts/bnm-ab/results/phase7-stage3-report.txt` (full per-arm
metrics, deltas and criteria) and `phase7-stage3-report.edn`, with per-arm
meta/run logs/summaries under `scripts/bnm-ab/results/phase7-stage3/arms/`.
The GDELT slice bins 2765..2969 (sha256
`26093e77b65f7ae0e187db5d0d2da469650ca4729bbfd0f9c9a195eddc6e6499`) was
extracted into a scratch workspace outside the repo; `run-challenge.sh`
verified the hash before every arm and recorded it in each arm's `meta.txt`,
`run.log`, `summary.edn` and contract. All eight arms passed the report's
sha checks (`:all-ok true`); arms ran in pairs with explicit `JOLT_WORKERS=4`
(workers recorded in meta). Protocol, configs, overrides, metrics and the
adoption rule are pinned in `challenge.md` sections 1 and 3; 11 scored periods
(4 dev, 7 confirm), 100 sims, paired period bootstrap 1000 reps seed
20261217, primary metric pooled escalation BSS raw vs climatology.

| Arm | Override | Dev BSS raw | Confirm BSS raw | All BSS raw / cal | Paired BSS raw delta [95% CI] win | Cov80 | PIT-ECE | CRPS all / conf | Err all / conf | Criteria (Y/N) | Adopt |
|---|---|---:|---:|---:|---|---:|---:|---|---|---|---|
| `baseline` | `{}` | +12.02% | -2.67% | +2.41% / +7.36% | +0.000 [+0.000,+0.000] 0.000 | 0.8019 | 0.01342 | 0.03470 / 0.03639 | 0.04507 / 0.04636 | dev N conf N CI N cov Y pit Y crps Y err Y crpsC Y errC Y | no |
| `cusum-on` | `{:cusum-enabled true}` | +11.67% | -2.37% | +2.49% / +7.50% | +0.082 [-0.189,+0.334] 0.731 | 0.8020 | 0.01326 | 0.03465 / 0.03629 | 0.04506 / 0.04636 | dev N conf Y CI N cov Y pit Y crps Y err Y crpsC Y errC Y | no |
| `disp-adaptive` | `{:disp-update :adaptive-rate :disp-rate 0.2}` | -3.03% | -9.93% | -7.54% / +4.99% | -9.991 [-14.124,-6.654] 0.000 | 0.7504 | 0.08030 | 0.04491 / 0.04744 | 0.04673 / 0.04720 | dev N conf N CI N cov N pit N crps N err N crpsC N errC N | no |
| `alpha-l1-0.1` | `{:alpha-l1 0.1}` | +17.45% | -0.37% | +5.80% / +7.82% | +3.455 [+0.889,+6.374] 0.998 | 0.8336 | 0.02527 | 0.03490 / 0.03726 | 0.04167 / 0.04337 | dev Y conf Y CI Y cov N pit N crps N err Y crpsC N errC Y | no |
| `alpha-l1-1.0` | `{:alpha-l1 1.0}` | +18.36% | -0.28% | +6.17% / +7.78% | +3.838 [+0.895,+7.219] 0.997 | 0.8386 | 0.02850 | 0.03551 / 0.03820 | 0.04126 / 0.04305 | dev Y conf Y CI Y cov N pit N crps N err Y crpsC N errC Y | no |
| `prior-kind` | `{:prior-normalize :kind}` | +10.10% | -3.80% | +1.01% / +7.34% | -1.433 [-2.327,-0.683] 0.000 | 0.8018 | 0.01251 | 0.03480 / 0.03639 | 0.04577 / 0.04690 | dev N conf N CI N cov Y pit Y crps N err N crpsC N errC N | no |
| `per-channel-cal` | `{:forecast-mode :per-channel :calib? true :coverage? true}` | +2.13% | -12.90% | -7.70% / +5.01% | -10.264 [-13.682,-7.778] 0.000 | 0.8495 | 0.04386 | 0.03648 / 0.03875 | 0.04614 / 0.04737 | dev N conf N CI N cov N pit N crps N err N crpsC N errC N | no |
| `per-channel-raw` | `{:forecast-mode :per-channel :calib? false :coverage? false}` | -28.53% | -20.83% | -23.50% / +2.44% | -26.114 [-37.221,-17.682] 0.000 | 0.3565 | 0.11296 | 0.06774 / 0.06941 | 0.05069 / 0.05180 | dev N conf N CI N cov N pit N crps N err N crpsC N errC N | no |

Criteria columns: dev/conf = primary BSS raw improves on dev and confirm; CI =
pooled all-period paired BSS raw delta bootstrap 95% CI excludes 0 in the
improving direction; cov = coverage80 all-period in [0.77,0.83]; pit =
PIT-ECE all-period <= baseline + 0.005; crps/err = CRPS / err-model all and
confirm deltas <= 0 vs baseline. `PIT-ECE` is
`(1/10)*sum_i|pit_i-0.1|` on the pooled 10-bin PIT proportions.

Outcome: **no arm satisfies all pre-registered adoption criteria**; no
engine or adapter defaults were changed. `alpha-l1-0.1` and `alpha-l1-1.0`
are the only arms that improve primary BSS raw on both dev and confirm with a
pooled paired CI excluding 0 (+3.455 [+0.889,+6.374] win 0.998 and +3.838
[+0.895,+7.219] win 0.997) and improve err-model (+0.00340 / +0.00381 all),
but both violate coverage80 (0.8336 / 0.8386), PIT-ECE (0.02527 / 0.02850 vs
baseline 0.01342; limit 0.01842) and CRPS (all 0.03490 / 0.03551 vs 0.03470;
confirm 0.03726 / 0.03820 vs 0.03639), so they are rejected under the pinned
rule. `cusum-on` has a tiny all-period BSS gain (+0.082) whose CI includes 0
and is worse on dev; `prior-kind` degrades primary BSS and CRPS/err;
`disp-adaptive`, `per-channel-cal` and `per-channel-raw` degrade coverage,
PIT-ECE and CRPS broadly. Every arm and all metrics are reported in the TXT
and EDN; any adoption still requires explicit reviewer sign-off.

## B1: lattice + sequence-expert escalation blend

Raw outputs: `scripts/bnm-ab/results/phase7-b1.edn` and
`scripts/bnm-ab/results/phase7-b1-report.txt`. Blend parameters
`:discount 0.99`, `:temper 1.0`, `:initial-log-weights [0.0 0.0]` (expert order
`[lattice sequence]`); sequence expert is a fresh online TM+delta hybrid per
series with the pinned small config; escalation mapping uses the exact
`holon.lattice.eval/escalated?` predicate with adapter options (`a >= 1.5*b`
AND `(a-b) >= 0.04*horizon`). Bucket edges are nearest-rank p50/p75/p90/p97 of
complete pre-eval period totals only; every slice records its edges and
edge-history rule. One blend pool and one prequential calibration table per
slice; paired deltas are period-cluster bootstraps (1000 reps, seed 20261217).

| Slice | Rows | Pos | Lattice BSS raw / cal | Blend BSS raw / cal | Paired raw BSS delta [95% CI] | Paired cal BSS delta [95% CI] | Lattice -> blend Brier raw | AUC (lattice / blend) | AP (lattice / blend) | P@10 (lattice / blend) | R@10 (lattice / blend) | CRPS / cov80 |
|---|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|
| Stage 1a (12 worlds) | 9408 | 1180 | +25.32% / +27.62% | +25.42% / +27.65% | +0.090 [-0.036,+0.316] win .629 | +0.029 [-0.155,+0.296] win .539 | 0.08165 -> 0.08155 | 0.8796 / 0.8791 | 0.5614 / 0.5605 | 0.4524 / 0.4530 | 0.6441 / 0.6449 | 2.9359 / 0.7936 |
| Stage 1b raw | 3500 | 890 | +13.52% / +14.81% | +13.47% / +14.74% | -0.049 [-0.154,0.000] win 0 | -0.071 [-0.201,+0.048] win .139 | 0.16222 -> 0.16231 | 0.7600 / 0.7597 | 0.5410 / 0.5405 | 0.8000 / 0.8000 | 0.0629 / 0.0629 | 62.3904 / 0.6340 |
| Stage 1b normalized | 3500 | 731 | +9.02% / +10.15% | +8.99% / +10.09% | -0.028 [-0.088,0.000] win 0 | -0.057 [-0.157,+0.069] win .191 | 0.14983 -> 0.14988 | 0.7323 / 0.7318 | 0.4297 / 0.4294 | 0.6571 / 0.6571 | 0.0629 / 0.0629 | 4.6686 / 0.6154 |
| Stage 3 baseline rows | 142948 | 1827 | +2.41% / +7.24% | -31.35% / -3.08% | -34.358 [-52.076,-20.703] win 0 | -10.491 [-21.478,-3.924] win 0 | 0.01262 -> 0.01698 | 0.9119 / 0.8937 | 0.1413 / 0.0824 | 0.2727 / 0.0909 | 0.0164 / 0.0055 | 0.0347 / 0.8019 |
| Newsroom-like | 600 | 38 | +13.38% / +12.00% | +12.97% / +11.50% | -0.409 [-1.366,0.000] win 0 | -0.505 [-1.429,+0.055] win .066 | 0.05187 -> 0.05212 | 0.8106 / 0.8095 | 0.3132 / 0.3072 | 0.1600 / 0.1600 | 0.6316 / 0.6316 | 5.7423 / 0.6933 |

Distribution CRPS/coverage80 is the unchanged lattice forecast distribution
(Stage 3 from baseline summary `:all`; others from the same lattice forecast
samples used for the rows). Stage 3 label mismatch count between the exact
predicate and baseline scored labels is 0; edges and edge-history rules are in
the EDN. bnm escalation scoring on these custom period-level slices was not
available, so lattice-only is the comparison baseline. No slice shows a
paired improvement with a CI excluding 0: the Stage 1a point estimate is
slightly positive (+0.09 pp, CI includes 0), the other slices are neutral to
slightly negative, and the Stage 3 real escalation rows are strongly
negative. B1 is not adopted; no default changes.

## B2: unified loop over quantized event streams

Raw outputs: `scripts/bnm-ab/results/phase7-b2.edn` and
`scripts/bnm-ab/results/phase7-b2-report.txt`. Token scheme and bounded
Stage 3 subset (256 complete series x 12 tokens = 3,072 tokens, 2,816 eval
tokens) are pinned in `challenge.md` section 3.3; all slice token counts match
the pins (Stage 1a 35,616 tokens / 9,408 eval; Stage 1b raw and normalized
11,500 / 3,500 each; newsroom 1,120 / 600). Unified uses the pinned hybrid,
scope, lattice and default controller/calibrator; hybrid-only uses the same
hybrid experts with no controller/calibrator/scope/lattice.

| Slice | Seqs | Tokens (eval) | Unified loss / acc / ECE | Hybrid-only loss / acc / ECE | Runtime ms unified / hybrid | Growths / controller | Fine / coarse scopes / lattice nodes | Forecast coverage |
|---|---:|---:|---|---|---|---:|---:|---:|
| Stage 1a | 672 | 35616 (9408) | 1.50670 / 0.3844 / 0.0076 | 2.11709 / 0.3844 / 0.4852 | 26022 / 13124 | 1 / 1 | 6 / 5 / 11 | 0.9621 (31782/33035) |
| Stage 1b raw | 500 | 11500 (3500) | 1.51642 / 0.3560 / 0.0449 | 2.22102 / 0.3563 / 0.5088 | 7197 / 3476 | 1 / 1 | 6 / 5 / 11 | 0.9573 (9117/9524) |
| Stage 1b normalized | 500 | 11500 (3500) | 1.41263 / 0.4346 / 0.0405 | 1.95449 / 0.4343 / 0.4399 | 7010 / 3216 | 1 / 1 | 6 / 5 / 11 | 0.9511 (8561/9001) |
| Newsroom-like | 40 | 1120 (600) | 1.57382 / 0.3217 / 0.0709 | 2.28671 / 0.3217 / 0.5228 | 573 / 211 | 1 / 1 | 6 / 5 / 11 | 0.9380 (907/967) |
| Stage 3 bounded | 256 | 3072 (2816) | 0.87352 / 0.7237 / 0.0441 | 0.99165 / 0.7237 / 0.1803 | 1373 / 481 | 1 / 1 | 6 / 5 / 11 | 0.7784 (2041/2622) |

Unified lowers next-token log loss on every slice (by 0.12 to 0.71 nats) and
drastically lowers top-1 ECE via the online calibrator/temperature, with
accuracy essentially unchanged (0.3560 vs 0.3563 on Stage 1b raw; +0.0003 on
normalized; identical elsewhere). Runtime is about 2.0-2.9x hybrid-only.
Scope/lattice growth is identical and tiny on every slice (6 fine, 5 coarse,
11 lattice nodes, 1 growth event), so the unified scope layer is not yet
diversifying across slices; this is a feasibility result and changes no
defaults. Mean top-1 confidences and full token counts/edges are in the EDN
and report TXT.

## Commands and artifacts

- Stage 3 arm runner: `scripts/bnm-ab/run-challenge.sh <arm>` with
  `BNM_AB_DATA_DIR=<scratch>/stage3-subset/bins` and
  `BNM_AB_CHALLENGE_DIR=<scratch>`; explicit `JOLT_WORKERS=4` per parallel arm;
  slice sha256 checked before each arm and recorded in meta/log/summary.
- Challenge report: `scripts/bnm-ab/run.sh phase7-stage3-report`.
- B1/B2: `scripts/bnm-ab/run.sh phase7-b1` / `phase7-b2` with pinned env and
  scratch outputs; text reports can be regenerated from the committed EDN
  with `scripts/bnm-ab/run.sh phase7-b1b2-report` (`BNM_AB_B1_EDN`,
  `BNM_AB_B2_EDN`, optional `BNM_AB_B1_TXT`/`BNM_AB_B2_TXT`); test runner
  `scripts/bnm-ab/run.sh phase7-test` (7 tests, 149 assertions) and
  `stage3-real-test` (3 tests, 18 assertions).
- Committed results: Stage 3 report/arm summaries under
  `scripts/bnm-ab/results/phase7-stage3/`; B1/B2 EDN and text reports under
  `scripts/bnm-ab/results/phase7-*`.
- Scratch workspace (`/private/var/.../phase7-work`) holds the extracted slice
  and archived per-arm scored rows; none of the large scored files or scratch
  paths are required in the repo (summaries, reports and reproduced commands
  are committed).
