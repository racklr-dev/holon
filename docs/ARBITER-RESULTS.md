# A1 results: generic Bayesian priority arbiter + competing-priorities toy

A1 was pre-registered docs-only at `8777955` (`docs/ARBITER-DESIGN.md`),
failing tests committed at `082389d`, and implemented at `eeb0f0d` (with a
per-seed block-mean summary fix at `38e5307`; no mechanism or gate values
changed). Artifacts are under `bench/results/arbiter-a1/`: `summary.edn` plus
45 per-arm-per-seed shards (`shards/<arm>-seed<seed>.edn`). Engine changes are
generic and opt-in (`holon.agent.arbiter`); no existing defaults, Doom files,
or scenario files were touched by A1 commits. S1b-2 work was not part of A1
and was later landed as the stopped preflight baseline `04333ce` under the
2026-12-19 scope-change amendment.

Runner command (from repo root):
`jolt -M:bench -m holon.bench.arbiter-a1 [out-dir]` (default
`bench/results/arbiter-a1`). Same-seed rerun reproduces all numeric summary
and shard fields exactly excluding timing (`:timing`, `:latency`, and
`:gates :g5 :latency`); verified by rerunning to a separate output directory.
Latency is reported separately and is excluded from that equality check.

## A1 gate outcome: PASS (G1-G5 all pass; no adoption/default change)

All values below are from `summary.edn`; 5 paired seeds, 250 evaluation
episodes per phase, 10,000-resample paired-seed bootstrap seed `20261217`
(percentile 2.5/97.5).

### Evaluation returns and critical-step fractions (pre P1 / post P2)

| Arm | Pre mean | Pre per-seed (1-5) | Post mean | Post per-seed (1-5) | Pre crit | Post crit |
|---|---:|---|---:|---|---:|---:|
| `bayes-arbiter` (A) | 0.3088 | 0.313 / 0.301 / 0.316 / 0.309 / 0.305 | 0.2935 | 0.299 / 0.299 / 0.295 / 0.294 / 0.281 | 0.0010 | 0.0038 |
| `bayes-no-forget` (B) | 0.3115 | 0.313 / 0.314 / 0.318 / 0.308 / 0.305 | 0.2386 | 0.261 / 0.277 / 0.265 / 0.187 / 0.203 | 0.0005 | 0.0066 |
| `bayes-greedy` (C) | 0.3022 | 0.305 / 0.311 / 0.315 / 0.302 / 0.278 | -0.1323 | 0.252 / -0.298 / 0.165 / -0.666 / -0.114 | 0.0008 | 0.2356 |
| `bayes-no-conjunction` (D) | 0.2647 | 0.263 / 0.265 / 0.276 / 0.257 / 0.262 | 0.1929 | 0.185 / 0.197 / 0.198 / 0.196 / 0.188 | 0.0048 | 0.0060 |
| `bayes-no-context` (E) | 0.2238 | 0.220 / 0.236 / 0.233 / 0.227 / 0.204 | 0.2247 | 0.230 / 0.222 / 0.233 / 0.220 / 0.219 | 0.0032 | 0.0029 |
| `bayes-no-need` (F) | 0.2356 | 0.240 / 0.227 / 0.251 / 0.222 / 0.239 | 0.2267 | 0.218 / 0.233 / 0.220 / 0.231 / 0.232 | 0.0200 | 0.0200 |
| `fixed-headroom-avg` (G) | 0.2444 | 0.225 / 0.253 / 0.264 / 0.251 / 0.230 | 0.2467 | 0.245 / 0.249 / 0.257 / 0.237 / 0.245 | 0.0018 | 0.0018 |
| `fixed-urgency` (H) | 0.2445 | 0.225 / 0.253 / 0.264 / 0.251 / 0.230 | 0.2467 | 0.245 / 0.250 / 0.257 / 0.236 / 0.245 | 0.0017 | 0.0018 |
| `myopic-oracle` (I, reference) | 0.3188 | 0.321 / 0.321 / 0.327 / 0.315 / 0.308 | 0.3125 | 0.309 / 0.318 / 0.319 / 0.308 / 0.309 | 0.0004 | 0.0004 |

Training curves: per-episode returns (120) and per-seed 10-episode block
means (12 blocks) are in each shard and in `summary.edn` under
`:arm-summaries <arm> :per-seed :training-block-means`. Mean-over-seed
training block means (`0-9, 10-19, ..., 110-119`):

| Arm | 12 training block means (mean over seeds) |
|---|---|
| `bayes-arbiter` | 0.250 / 0.290 / 0.243 / 0.301 / 0.309 / 0.254 / 0.285 / 0.291 / 0.270 / 0.247 / 0.141 / 0.266 |
| `bayes-no-forget` | 0.253 / 0.296 / 0.247 / 0.304 / 0.315 / 0.286 / 0.302 / 0.300 / 0.275 / 0.258 / 0.045 / 0.230 |
| `bayes-greedy` | 0.120 / 0.126 / 0.094 / 0.143 / 0.130 / 0.108 / 0.127 / 0.113 / 0.136 / 0.262 / -0.221 / -0.080 |
| `bayes-no-conjunction` | 0.287 / 0.285 / 0.227 / 0.276 / 0.283 / 0.275 / 0.281 / 0.240 / 0.245 / 0.264 / 0.215 / 0.178 |
| `bayes-no-context` | 0.193 / 0.187 / 0.160 / 0.235 / 0.207 / 0.258 / 0.266 / 0.234 / 0.213 / 0.170 / 0.228 / 0.180 |
| `bayes-no-need` | 0.220 / 0.252 / 0.206 / 0.263 / 0.276 / 0.236 / 0.273 / 0.242 / 0.222 / 0.230 / 0.107 / 0.235 |
| `fixed-headroom-avg` | 0.258 / 0.272 / 0.184 / 0.291 / 0.241 / 0.261 / 0.258 / 0.174 / 0.260 / 0.205 / 0.270 / 0.251 |
| `fixed-urgency` | 0.258 / 0.272 / 0.184 / 0.291 / 0.238 / 0.261 / 0.258 / 0.183 / 0.260 / 0.205 / 0.270 / 0.251 |
| `myopic-oracle` | 0.320 / 0.330 / 0.294 / 0.332 / 0.334 / 0.317 / 0.328 / 0.309 / 0.307 / 0.290 / 0.322 / 0.323 |

### Gates and paired-seed contrasts (A minus comparator; CI lower bound rule)

| Gate | Contrast | Phase | Mean diff | 95% CI | Criterion | Result |
|---|---|---|---:|---|---|---|
| G1 | A - `fixed-headroom-avg` | pre P1 | +0.0644 | [+0.0518, +0.0784] | CI lo > 0 | PASS |
| G1 | A - `bayes-no-context` | pre P1 | +0.0849 | [+0.0742, +0.0960] | CI lo > 0 | PASS |
| G2 | A - `bayes-no-conjunction` | pre P1 | +0.0441 | [+0.0388, +0.0492] | CI lo > 0 | PASS |
| G3 | A - `bayes-no-forget` | post P2 | +0.0549 | [+0.0282, +0.0859] | CI lo > 0 | PASS |
| G3 | A - `bayes-no-forget` | pre P1 | -0.0028 | [-0.0080, +0.0004] | CI lo > -0.02 | PASS |
| G3 | A - `fixed-headroom-avg` | post P2 | +0.0468 | [+0.0391, +0.0545] | CI lo > 0 | PASS |
| G4 | A - `bayes-greedy` | post P2 | +0.4257 | [+0.1496, +0.7218] | CI lo > 0 | PASS |
| G4 (reported) | A - `bayes-greedy` | pre P1 | +0.0065 | [-0.0033, +0.0182] | report only | n/a |

**G1 PASS, G2 PASS, G3 PASS, G4 PASS, G5 PASS.** `bayes-arbiter` is close
to the myopic oracle on both phases (0.3088/0.2935 vs 0.3188/0.3125), while
removing context, conjunctions, need buckets, or forgetting degrades the
appropriate gate; Thompson exploration is essential after the P2 swap
(`bayes-greedy` collapses post-change with critical-step fraction 0.2356).

### G5 operational evidence

- Pre-registration docs commit before code: `8777955`; failing tests commit:
  `082389d`; implementation commit: `eeb0f0d`; summary fix: `38e5307` (no
  mechanism/value/gate change). S1b-2 files were not part of A1 and were
  landed separately as the stopped preflight baseline `04333ce`.
- Engine tests: 4 tests / 70 assertions for `holon.agent.arbiter`; dynamic
  candidate add/retire/restore/drop/identity/no-fixed-K tests included.
  Full clean-HEAD suites (verified from a clean `git archive` checkout):
  engine **336 tests / 22,167 assertions**, bench **29 tests / 2,511
  assertions**, demo unit **62 / 978**, demo+sidecar **71 / 1,016** — all
  green. (Bench includes A1 + existing 26 spatial/LM tests.)
- Engine is generic with no domain tokens; no existing engine/default path or
  Doom/scenario file was modified by A1.
- Deterministic same-seed rerun: a second full run to a separate out-dir
  produced identical numeric summary and all 45 shard files after stripping
  timing/latency fields (`:summary-equal true`, `:shards-equal true`).
- Latency (standalone probe, width 30, 3 active candidates, warmup 1000,
  2000 timed select+observe iterations): runner summary **median 0.016 ms,
  mean 0.0167 ms, p99 0.020 ms**; fresh standalone process **median 0.016 ms,
  mean 0.0167 ms, p99 0.021 ms** (determinism rerun median 0.016 ms, p99
  0.037 ms) — PASS target median <=0.1 ms, p99 <=0.5 ms. Timing fields are
  excluded from numeric-artifact reproduction checks.
- No adoption/default change (A1 is a generic capability test; PASS proceeds
  to Doom v5 pre-registration).

## Implementation notes and deviations

- `make-arbiter` uses `:seed` default `20261219` if omitted (documented in
  `docs/ARBITER-DESIGN.md`; runner always passes `seed+1000` as frozen).
- Test-only typo fixes were folded into the implementation commit: corrected
  a no-need feature expectation to the frozen `1+c` index, fixed persistent
  state threading in one engine test, approximate vector comparison for
  decayed needs, and a `false?` assertion argument placement. No mechanism,
  toy value, arm, metric, or gate changed.
- The per-seed training block-mean summary bug (`nil` lookup) was fixed at
  `38e5307` before artifacts were generated; it did not affect any
  pre/post evaluation metric or gate.
- `select` validates that every active candidate has a features entry and
  that feature indices are distinct in `[0,W)`; inactive extra entries in
  `features-by-id` are ignored. Box-Muller uses `cos` with two
  `holon.rng/next-double!` draws per active candidate in deterministic
  lowest-ID order.

## Region<->Bayesian decision-node lifecycle appendix status

The design-only appendix is committed in `docs/ARBITER-DESIGN.md` covering
stable never-reused column/region IDs and epochs, region-birth Bayesian node
attach via the region event stream, split/merge/death transfer/retire,
provenance and affinity links, code-space ownership/collisions,
epoch-committed consumer updates, checkpoints, separate decision-head vs
predictive count-node state, direct affinity-community reference parity, and
no hand-assigned Doom regions. It is not implemented in A1 and is to fold into
the S1c amendment before S1c implementation or any dynamic region/decision
testbed.
