# Spatial-structure S1 results (corrected E1/E2 run)

Status: **corrected E1/E2 harness run complete; E1 gate failed, so the
decision gate is "investigate layout learning; do not run E3-E5".** No
engine/adoption default changed; no critic/credit claim is made. Frozen
pre-registration: `docs/SPATIAL-DESIGN.md` including the S1 evaluation
erratum, its clarifications (AUC convention and E2 spatial-prior predictor),
and the design-only experience-driven map addendum.

## Audit trail

- `d8ee975`: evaluation erratum and superseded diagnostics labeling.
- `3e29123`: pre-run clarification of 0-based mid-rank AUC and the
  probabilistic E2 spatial-prior predictor.
- `d3a42a6`: design-only addendum, "End state: experience-driven spatial
  map" (no implementation).
- `556fa2f`: failing tests-first spec and frozen `holon@567f563` source
  fixture.
- `a6632d5`: corrected harness implementation; tests green before rerun.
- Harness tests: `holon.spatial-eval-test` + `holon.spatial-test` = 16 tests
  / 2266 assertions, 0 failures; tracker tests 4/51, 0 failures.
- The earlier partial outputs from `5d73245` remain under
  `demos/doom/results/spatial-s1/superseded/` and are **not results**.

## E1 association quality

Synthetic ring (n=32), 8 held-out edges (20%) excluded from all training
affinities and temporal counts; 24 unique matched negatives; 5 seeds; score =
inverse dodeca hop distance; tie-aware 0-based mid-rank ROC-AUC. Dataset
geometry: `:n 32 :L 3 :occupancy 0.0333 :collision-displaced 0`; all layouts
35792 bytes; source shares: temporal-only `{:temporal 1.0}`, hints-only
`{:relations 1.0}`, combined/scrambled `~0.801 temporal / 0.199 relations`,
random `{}`.

| arm | mean ROC-AUC | mean precision@10 |
|---|---:|---:|
| temporal-only | 0.3896 | 0.180 |
| hints-only | 0.5547 | 0.300 |
| combined | 0.4208 | 0.260 |
| random | 0.3516 | 0.100 |
| scrambled | 0.5271 | 0.300 |

Paired seed bootstrap (10,000 resamples, seed 20261217, 5 seed clusters,
percentile 95% CI):
- combined - random: mean `+0.0693`, CI `[+0.0271, +0.1031]` -> gate
  `combined-beats-random` PASS.
- combined - temporal-only: mean `+0.0313`, CI `[-0.0401, +0.0917]` -> gate
  `combined-beats-temporal-only` FAIL.

E1 **fails**. Corrected E1 outcome triggers the pre-registered decision:
investigate layout learning (directly, E2's zero-shot failure is also
consistent with layouts placing held-out graph neighbours apart).

## E2 TEM-style structural generalization

Corrected protocol: graph families ring, 2D torus, binary tree (15 nodes, 14
edges, both children per internal node), clusters. Held-out edges (every 5th
canonical edge) are absent from relations hints and training transitions;
seeded walks restart per connected component of the non-held graph and
coverage paths guarantee every node (hence both endpoints of every held-out
edge) is visited without traversing held-out edges. Nonzero directed
zero-shot edge counts per dataset: ring 8, torus 14, tree 6, clusters 8.
`exclusion-ok` is true for all 20 seed x family datasets; actual-dataset
held-out exclusion tests also pass for E2 all families and the frozen E3
`holon@567f563` snapshot. Predictor (pre-registered): probabilistic
spatial-prior probe `log1p(c(u,v)) + 2.0 * Jaccard(S(u),S(v))`, hybrid-only
omits where; ties lexicographic. Primary gated arm is P1/k0 only; P1/k1,
P2/k0 are secondary diagnostics only; no best-of-three.

Geometry/source shares for primary P1/k0 (seed means): ring/torus `n=16`,
tree/clusters `n=15`; all `L=3`, occupancy `0.0167/0.0156`, collision 0,
table bytes `35536` (n=16) / `35520` (n=15). Per-source shares by family:
ring `{:temporal .312 :relations .344 :groups .344}`, torus
`{:temporal .418 :relations .398 :groups .183}`, tree
`{:temporal .349 :relations .395 :groups .257}`, clusters
`{:temporal .338 :relations .431 :groups .231}`.

| arm | zero-shot edge mean | seen-edge mean |
|---|---:|---:|
| hybrid-only | 0.0000 | 0.5416 |
| P1/k0 (primary) | 0.0000 | 0.5370 |
| P1/k1 | 0.0000 | 0.5350 |
| P2/k0 | 0.0000 | 0.5416 |
| random P1/k0 | 0.0000 | 0.5245 |
| scrambled P1/k0 | 0.0000 | 0.5357 |
| temporal-only P1/k0 | 0.0000 | 0.5398 |
| hints-only P1/k0 | 0.0000 | 0.5325 |

Zero-shot edge accuracy is 0.0000 for every arm and every family (ring,
torus, tree, clusters). By source-node revisits (all arms, 180 zero-shot
directed edge evaluations across 5 seeds): `1` revisit n=6 acc 0.0;
`2-3` n=6 acc 0.0; `4-7` n=19 acc 0.0; `8+` n=149 acc 0.0. The primary
contrast P1/k0 - hybrid-only is mean `0.0`, CI `[0.0, 0.0]`, so gate
`primary-zero-shot-beats-hybrid` FAILS. Seen-edge regression (hybrid-only -
P1/k0) is `0.00455` (0.45 pp), so gate `seen-edge-regression-le-1pp` PASSES.

## Decision gate

Corrected E1 failed (`combined-beats-temporal-only` CI includes 0), so the
pre-registered decision is: **investigate layout learning; do not run E3-E5**.
E2 also failed its primary adoption gate (all zero-shot accuracies 0.0).
E3/E4/E5 were not run; no default changed. S1b online map, S2 path
integration and S3 critic remain separate approved paths.

## Budgets (per dataset and process)

Artifacts: `demos/doom/results/spatial-s1/{e1.edn,e1-trials.jsonl,e2.edn,e2-trials.jsonl,e12-summary.edn,e12-budget.edn}`.

One measured run (`/usr/bin/time -l jolt -A:doom -m doom.spatial-eval` on the
quiet dev host): total internal wall 18.89 s (process real 19.23 s), process
peak RSS 229,310,464 bytes (~219 MiB), peak memory footprint 194,053,696
bytes; all under the `<= 10 min` and `<= 2 GB` budgets.

Per-dataset observed wall / peak-observed heap / max runtime-table bytes:
- E1 (5 seed datasets): wall 828.8-902.5 ms; peak observed heap
  36.2-41.4 MB; table bytes 35,792 each.
- E2 (20 seed x family datasets): wall 686.8-777.4 ms; peak observed heap
  43.9-51.1 MB; table bytes 35,536 (ring/torus) or 35,520 (tree/clusters)
  each. Full per-dataset rows are in `e12-budget.edn` (`:datasets`) and
  `e12-summary.edn`.
- No `M^2` all-cells hop table is built (bounded SOM neighborhoods; measured
  tables are tens of KB), all within the table/budget limits.
