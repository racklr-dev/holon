# bnm.model A/B harness

Reproducible Stage 0 contract and Stage 1a synthetic comparison between
`bnm.model` (bayesian-news-model) and `holon.lattice.model`. The bnm checkout
is read from disk and never edited. Stage 1b (GDELT subset) is not included
yet.

## Layout

- `run.sh` — builds a temporary Jolt `deps.edn` with holon + bnm + augur
  v0.30.0 + dodeca v0.1.4 and runs `stage0`, `stage1a`, or `report`.
- `src/bnm_ab/metrics.clj` — frozen shared metrics (Poisson log score,
  exceedance Brier, 10/90 interval coverage, reliability/ECE, AUROC/AUPRC,
  top-K/zeroed link metrics); includes self-test.
- `src/bnm_ab/adapter.clj` — model adapters, common forecast summaries, link
  strength, online evaluation loop.
- `src/bnm_ab/world.clj` — deterministic 14-node planted hierarchical world
  (full/clean/flat structures and changepoint stream).
- `src/bnm_ab/stage0.clj` — stationary one-node contract sanity check.
- `src/bnm_ab/stage1a.clj` — Stage 1a runner (9 base runs + labelled
  share ablation; seeds 1..12 vary forecast MC seeds only).
- `src/bnm_ab/report.clj` — summary tables from the result EDN.
- `contract.md` — Stage 0 contract note, configs verbatim, metrics, world
  spec, hashes.
- `results/stage0.txt`, `results/stage1a.edn` — pinned raw outputs.
- `docs/BNM-AB-RESULTS.md` — result tables, gaps and go/no-go.

## Commands

```bash
BNM_DIR=/Users/yogthos/src/bayesian-news-model scripts/bnm-ab/run.sh stage0
BNM_DIR=/Users/yogthos/src/bayesian-news-model scripts/bnm-ab/run.sh stage1a > /tmp/stage1a.out
# put the EDN line after ===RESULT=== in /tmp/stage1a.edn, then:
scripts/bnm-ab/run.sh report /tmp/stage1a.edn
```

`BNM_DIR` defaults to `/Users/yogthos/src/bayesian-news-model`. `stage1a`
takes a few minutes on the current machine; `stage0` takes about a second.
Results tables and the go/no-go recommendation are in
[`docs/BNM-AB-RESULTS.md`](../../docs/BNM-AB-RESULTS.md).
