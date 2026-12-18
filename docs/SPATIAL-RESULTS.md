# Spatial-structure S1 results (second corrected E1/E2 run, spectral primary learner)

Status: **E1 passes both gates; E2 fails its primary spatial-prior top-1 gate
and seen-edge regression gate.** Pre-registered decision: **E1 passed, E2
failed -> investigate where-block/readout integration; do not run E3-E5.**
No engine/adoption default changed; no critic/credit claim is made. Frozen
pre-registration: `docs/SPATIAL-DESIGN.md` including the evaluation erratum,
its clarifications, the spectral-learner/benchmark amendment, the S1b
experience-driven map design addendum, and the S1c emergent-regions design
section (both S1b/S1c are design only, no implementation).

## Audit trail

- `d24a0b0`: fixed default Doom `run-agent` path when tracker options are nil;
  regression test added. Demo unit 49/440, demo+sidecar 58/478 green.
- `2902785` + `7cd331e`: spectral primary learner + E1/E2 redesign amendment.
- `b30d93c`: S1c emergent-regions design section (design doc only).
- `6697f50`: failing tests-first spec for the spectral learner/E1/E2 redesign.
- `8272937`: topology fixture sizing and oracle-layout construction
  clarification (pre-run; test fixture sizes chosen so the prescribed top-3
  spectral eigenmap resolves local neighbourhoods at L=3; E2 evaluation
  datasets keep the pre-registered 4x4 torus and 15-node tree).
- `aa5134c`: spectral eigenmap primary learner and redesigned E1/E2 harness.
- Tests at `aa5134c`: full engine suite **318 tests / 21891 assertions green**;
  demo unit **49/440**, demo+sidecar **58/478** green; spatial eval tests
  10 tests/2056 assertions green.
- Earlier partial outputs from `5d73245` remain under
  `demos/doom/results/spatial-s1/superseded/` and are **not results**.

## Learner and absolute topology tests

Primary trained layout is now spectral eigenmap placement (`:addressing
:spectral`, default): top-3 non-trivial right eigenvectors of `Ahat` computed
via symmetric normalized adjacency with seeded orthogonal power iteration
(100 iterations, seed 20261219), eigenvalue-weighted coordinates, unit
3-vector -> lon-lat -> dodeca cell at occupancy resolution, unique-address
rule. Diffusion+SOM remains opt-in diagnostic (`:addressing :som`).

Measured absolute topology values (`e12-topology.edn`):

| fixture | edge hop mean (threshold <=3) | all-pair mean | random all-pair mean | spread ratio (threshold >=0.5) |
|---|---:|---:|---:|---:|
| ring n=32 (full hints) | 2.5313 | 13.8911 | 14.2641 | 0.9739 |
| torus 16x16 | 2.7363 | 13.9475 | 14.0964 | 0.9894 |
| binary tree n=63 (parent-child) | 2.7258 | 13.3354 | 14.0440 | 0.9495 |

Hinted-coordinate rank correlation is `0.8759` (`> 0.8`). Clusters remain
separated under the existing within/between test.

## E1 association quality (redesigned ring n=32)

Full hint graph: first-neighbour relations weight 1.0 + redundant
second-neighbour relations `i<->i+2` weight 0.5; held-out every 4th
first-neighbour edge (8 pairs) removed from all training affinities and
temporal counts; 24 unique seeded random non-edge negatives (seed `5000+seed`);
temporal stream = seeded random walk of 240 tokens on the non-held training
graph (seed `3000+seed`). Geometry: `:n 32 :L 3 :occupancy 0.0333
:collision-displaced 0`; table bytes 35,792 each. Source shares: temporal-only
`{:temporal 1.0}`, hints-only `{:relations 1.0}`, combined/scrambled
`~0.444 temporal / 0.556 relations`, random `{}`.

| arm | mean ROC-AUC | mean precision@10 |
|---|---:|---:|
| temporal-only | 0.7969 | 0.58 |
| hints-only | 0.9505 | 0.74 |
| combined | 0.9281 | 0.70 |
| random | 0.3250 | 0.12 |
| scrambled | 0.5099 | 0.28 |

Paired seed bootstrap (10,000 resamples, seed 20261217, 5 seed clusters,
percentile 95% CI):
- combined - random: mean `+0.6031`, CI `[+0.5276, +0.6740]` -> gate
  `combined-beats-random` **PASS**.
- combined - temporal-only: mean `+0.1313`, CI `[+0.0427, +0.2714]` -> gate
  `combined-beats-temporal-only` **PASS**.

Oracle ceiling: layout trained on FULL hints (held edges included) reaches
AUC `0.9635, 1.0000, 0.9688, 0.9974, 0.9818` for seeds 1-5 (min `0.9635 >=
0.95`), confirming benchmark/learner integrity.

## E2 TEM-style structural generalization (redesigned readout)

Dataset protocol unchanged (ring n=16, torus 4x4, binary tree 15 nodes/14
edges, clusters 15; held-out edges absent from training hints and
walk; seeded component-restart walks + coverage; nonzero zero-shot directed
counts ring 8, torus 14, tree 6, clusters 8; `exclusion-ok` true for all 20
seed x family datasets). Geometry for primary P1/k0: ring/torus `n=16`, tree/
clusters `n=15`, all `L=3`, occupancy `0.0167/0.0156`, collision 0, table
bytes `35,536` / `35,520`. Per-source shares by family (P1/k0): ring
`{:temporal .300 :relations .350 :groups .350}`, torus
`{:temporal .462 :relations .369 :groups .170}`, tree
`{:temporal .366 :relations .384 :groups .250}`, clusters
`{:temporal .310 :relations .449 :groups .241}`.

Zero-shot metric: rank true unseen successor among unseen candidates
`C(u) = {w != u : c(u,w)=0}` by spatial prior `(hop distance, -where-overlap
Jaccard, lexicographic id)`; report top-1 and MRR alongside the old
seen-count predictor's zero-shot edge accuracy.

| arm | spatial top-1 mean | spatial MRR mean | seen-count zero-shot acc | seen-edge mean |
|---|---:|---:|---:|---:|
| hybrid-only | 0.0107 | 0.1483 | 0.0000 | 0.5416 |
| P1/k0 (primary) | 0.0107 | 0.1483 | 0.0000 | 0.5222 |
| P1/k1 | 0.0036 | 0.1448 | 0.0000 | 0.5367 |
| P2/k0 | 0.0107 | 0.1483 | 0.0000 | 0.5328 |
| random P1/k0 | 0.0000 | 0.1934 | 0.0000 | 0.5245 |
| scrambled P1/k0 | 0.0000 | 0.1451 | 0.0000 | 0.5023 |
| temporal-only P1/k0 | 0.0000 | 0.1659 | 0.0000 | 0.5243 |
| hints-only P1/k0 | 0.0000 | 0.1182 | 0.0000 | 0.5255 |

Primary P1/k0 per-family means: ring top-1 0.000 / MRR 0.0866 / seen 0.6250;
torus 0.0429 / 0.1807 / 0.3104; tree 0.000 / 0.1848 / 0.6273; clusters 0.000
/ 0.1412 / 0.5263. Revisit bins for P1/k0 (n=180 zero-shot directed edges):
`1` n=6 top-1 0.000 MRR 0.0885; `2-3` n=6, 0.000 / 0.0907; `4-7` n=19,
0.000 / 0.1570; `8+` n=149, 0.0201 / 0.1560; seen-count accuracy 0.0 in all
bins.

- Primary contrast P1/k0 - hybrid-only spatial top-1: mean `0.0`, CI
  `[0.0, 0.0]` -> gate `primary-zero-shot-top1-beats-hybrid` **FAIL**.
- MRR contrast: mean `0.0`, CI `[0.0, 0.0]` (reported secondary).
- Seen-edge regression (hybrid-only - P1/k0): `0.01932` (1.93 pp) > 1 pp ->
  gate `seen-edge-regression-le-1pp` **FAIL**.

Oracle ceiling: topology-preserving oracle layout constructed with full graph
knowledge (held-edge components placed along adjacent dodeca cells at
separated anchors) reaches spatial-prior zero-shot top-1 **34/36 = 0.9444**
(`>= 0.9`; ring 8/8, torus 12/14, tree 6/6, clusters 8/8; MRR 1.0/0.9286/1.0/
1.0), confirming the readout metric can reach the ceiling independently of
learner quality. E2 arm failure is therefore in layout/where integration on
these graphs, per the decision gate.

## Decision gate

E1 passed both gates; E2 failed primary top-1 and seen-regression gates. The
pre-registered decision is: **E1 passed, E2 failed -> investigate where-block/
readout integration; do not run E3-E5.** E3/E4/E5 were not run; no default
changed. S1b/S1c/S2/S3 remain separate approved paths.

## Budgets (per dataset and process)

Artifacts: `demos/doom/results/spatial-s1/{e1.edn,e1-trials.jsonl,e2.edn,e2-trials.jsonl,e12-summary.edn,e12-budget.edn,e12-topology.edn}`.

One measured run (`/usr/bin/time -l jolt -A:doom -m doom.spatial-eval` on the
quiet dev host): total internal wall **1830.4 ms** (E1 407.5 ms, E2 1422.9
ms); process real 2.20 s; process peak RSS **233,521,152 bytes** (~223 MiB),
peak memory footprint **198,297,280 bytes**; all under `<= 10 min` / `<= 2 GB`.

Per-dataset observed wall / peak-observed heap / max runtime-table bytes:
- E1 (5 seed datasets): wall 47.2-122.5 ms; peak observed heap 41.1-65.4 MB;
  table bytes 35,792 each.
- E2 (20 seed x family datasets): wall 47.2-96.7 ms; peak observed heap
  45.8-50.2 MB; table bytes 35,536 (ring/torus) or 35,520 (tree/clusters)
  each. Full per-dataset rows are in `e12-budget.edn` (`:datasets`) and
  `e12-summary.edn`.
- No `M^2` all-cells hop table is built; measured tables are tens of KB, all
  within table/budget limits.
