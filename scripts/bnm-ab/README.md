# bnm.model A/B harness

Reproducible Stage 0 contract, Stage 1a multi-world synthetic comparison and
Stage 1b bounded GDELT early subset comparison between `bnm.model`
(bayesian-news-model) and `holon.lattice.model`. The bnm checkout is read from
disk and never edited.

## Layout

- `run.sh` — builds a temporary Jolt `deps.edn` with holon + bnm + augur
  v0.30.0 + dodeca v0.1.4 and runs:
  `stage0`, `stage1a`, `stage1a-mw`, `stage1b-filter`, `stage1b-prep`,
  `stage1b`, `stage2d-horizon`, `report`, `report-mw`, `report-1b`.
- `src/bnm_ab/metrics.clj` — frozen shared metrics (Poisson log score,
  exceedance Brier, empirical CRPS, 10/90 coverage, reliability/ECE,
  AUROC/AUPRC, top-K/zeroed link metrics); includes self-test.
- `src/bnm_ab/adapter.clj` — model adapters, forecast summaries with samples,
  link strength, online evaluation loop.
- `src/bnm_ab/world.clj` — deterministic 14-node planted hierarchical world
  (full/clean/flat structures and changepoint stream).
- `src/bnm_ab/stage0.clj` — stationary one-node contract sanity check.
- `src/bnm_ab/stage1a.clj` — earlier single-world Stage 1a runner (kept for
  reproducing the pinned seed-12345 reference).
- `src/bnm_ab/stage1a_mw.clj`, `report_mw.clj` — primary 12-world Stage 1a with
  CRPS, one paired forecast MC seed per world, labelled share/CUSUM ablations
  and seed-12345 reference.
- `src/bnm_ab/stage1b_prep.clj`, `stage1b.clj`, `report_1b.clj` — GDELT early
  subset structure/raw-count preparation, one-step A/B vs persistence, 3-bin
  mean, running climatology and bnm, report.
- `src/bnm_ab/stage2d_horizon.clj` — Stage 2 D1 horizon-13 paired period-total
  comparison of holon multi-step forecast vs bnm.model forecast on synthetic
  worlds and both Stage 1b contracts.
- `contract.md` — contract note, configs verbatim, metrics, world/subset
  selection, commands and hashes.
- `results/` — pinned outputs: `stage0.txt`, `stage1a.edn` (legacy
  seed-12345 reference), `stage1a-multiworld.edn` + report (timings stripped),
  `stage1b.edn` raw + report, `stage1b-normalized.edn` normalized + report,
  `stage2d-horizon-{synthetic,raw,normalized}.txt` horizon-13 reports,
  `gdelt-subset-manifest.edn` (contains structure and exposures),
  `gdelt-subset-structure.edn`, `gdelt-subset-hashes.txt`.
- `docs/BNM-AB-RESULTS.md` — result tables, gaps and go/no-go.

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
`scripts/bnm-ab/stage1b-work`). `stage1a-mw` runs data seeds 1..12 with one
paired forecast MC seed per world; `BNM_AB_REFERENCE=1` also runs the
seed-12345 reference. `stage1b-filter` extracts GDELT bins 469..768 with awk;
`stage1b-prep` builds the 265-node structure from bins 469..520 and raw weekly
observation tensors; `stage1b` scores 159,000 held-out rows. Results tables and
the go/no-go recommendation are in
[`docs/BNM-AB-RESULTS.md`](../../docs/BNM-AB-RESULTS.md).
