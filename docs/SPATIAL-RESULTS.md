# Spatial-structure S1 results (E1 passing; redesigned E2 rerun)

Status: **E1 passes both gates (unchanged); E2 benchmark redesigned and rerun;
E2 primary spatial-prior MRR gate fails (P1/k0 equals hybrid-only), seen-edge
gate passes.** Pre-registered decision: **E1 passed, E2 failed -> investigate
where-block/readout integration; do not run E3-E5.** No engine/adoption
default changed; no critic/credit claim is made. Frozen pre-registration:
`docs/SPATIAL-DESIGN.md` including the evaluation erratum/clarifications, the
spectral-learner amendment, the S1b experience-driven-map design addendum,
the S1c emergent-regions design section, the deferred integration backlog
design section, and the inferable E2 redesign amendment. S1b/S1c/backlog
items are design only; no implementation.

## Audit trail

- `3891688`: spectral-learner E1/E2 rerun (E1 passed, E2 failed old
  benchmark).
- `ef70032`: inferable E2 redesign + MRR/hit@3/hit@5 + no-info control +
  like-for-like seen gate amendment.
- `acd33a2`: failing tests-first spec for the E2 redesign.
- `6f59c95`: deferred integration backlog design-only section.
- `9065e10`: E2 redesign implementation + runner e2-only support.
- `c531c99`: revised S1c design with region-identity/output contract and
  controls (design doc only).
- Tests at `1347c80`: full engine suite **324 tests / 21878 assertions green**;
  spatial eval tests 16/2043; demo unit **49/440**, demo+sidecar **58/478**.
- E1 artifacts (`e1.edn`, `e1-trials.jsonl`) are unchanged from `3891688`;
  only `e2.edn`, `e2-trials.jsonl`, `e12-summary.edn`, `e12-budget.edn`,
  `e12-topology.edn` reflect the E2-only rerun. Superseded early diagnostics
  remain under `demos/doom/results/spatial-s1/superseded/` (not results).

## E1 association quality (unchanged from `3891688`)

Redesigned ring n=32: first-neighbour + second-neighbour hints, held-out
every 4th first-neighbour edge (8 pairs), 24 seeded random non-edge negatives,
240-token seeded walk on training graph. Geometry `:n 32 :L 3 :occupancy
0.0333 :collision-displaced 0`, table bytes 35,792. Mean ROC-AUC /
precision@10: temporal-only 0.7969/0.58, hints-only 0.9505/0.74, combined
0.9281/0.70, random 0.3250/0.12, scrambled 0.5099/0.28. Paired bootstrap:
combined-random `+0.6031 [+0.5276,+0.6740]` PASS; combined-temporal-only
`+0.1313 [+0.0427,+0.2714]` PASS. Oracle full-hints AUC seeds 1-5
`[0.9635,1.0,0.9688,0.9974,0.9818]`, min 0.9635 >= 0.95. Spectral topology:
ring edge mean 2.5313 / spread ratio 0.9739; torus 16x16 edge 2.7363 / 0.9894;
tree 63 parent-child 2.7258 / 0.9495; coordinate rank corr 0.8759 (>0.8).
Budgets/artifacts unchanged from `3891688`.

## E2 TEM-style structural generalization (redesigned inferable benchmark, joint prior score)

Families: ring n=16 (base cycle + redundant second-neighbour relations,
hold every 4th base edge -> 4 held pairs/8 directed zero-shot edges); torus
4x4 (base grid + redundant diagonal relations, hold every 5th base edge ->
7 held pairs/14 directed zero-shot edges); clusters n=15 (three 5-cycle
clusters + connector triangle + redundant cluster 2-step links completing
each K5, hold every 5th base edge -> 4 held pairs/8 directed zero-shot
edges). Binary tree zero-shot family dropped (unobserved tree edge is
genuinely uninferable). Arbitrary mod-4 `:groups` hint removed entirely; E2
hints use structural graph relations only. All held edges have finite
training-graph distance exactly 2. E2 actual-dataset exclusion tests pass;
`:exclusion-ok` true for all 15 seed x family datasets.

**Readout amendment (before this rerun).** The previous E2 run at `8013035`
used hop-first ranking `[hop, -Jaccard, id]`, which made P1/k0 vs hybrid-only
contrast identically zero because hop was primary; that previous E2 failure
is **not evidence about the where-block**. This rerun uses the joint score
`score(u,w) = 2.0*Jaccard(S(u),S(w)) - hop(u,w)` (higher better, tie
lexicographic id); hybrid-only has Jaccard=0 and ranks by `-hop`, P1/k0 gains
+2.0 for a same-coarse-cell candidate. Old hop-first ranking is reported as
a diagnostic alongside. Unseen candidates `C(u) = {w != u : c(u,w)=0}`
ranked by the joint score; MRR primary + hit@3/hit@5 + matched-distance
subset reported; analytic uniform chance means all-candidate MRR 0.2463,
hit@3 0.2333, hit@5 0.3889, matched MRR 0.4819. Families/geometry/source
shares are unchanged: P1/k0 ring/torus `n=16`, clusters `n=15`, all `L=3`,
occupancy 0.0167/0.0156, collision 0, table bytes 35,536/35,520; source
shares ring `{:temporal .357 :relations .643}`, torus
`{:temporal .433 :relations .567}`, clusters
`{:temporal .297 :relations .703}` (no groups source).

| arm | joint MRR | hit@3 | hit@5 | matched MRR | hop-first MRR diag | seen-edge acc |
|---|---:|---:|---:|---:|---:|---:|
| hybrid-only | 0.2814 | 0.4000 | 0.6821 | 0.5178 | 0.2814 | 0.5083 |
| P1/k0 (primary) | 0.2814 | 0.4000 | 0.6821 | 0.5178 | 0.2814 | 0.5083 |
| P1/k1 | 0.2800 | 0.4000 | 0.6821 | 0.5136 | 0.2814 | 0.5083 |
| P2/k0 | 0.2814 | 0.4000 | 0.6821 | 0.5178 | 0.2814 | 0.5083 |
| random P1/k0 | 0.2637 | 0.1905 | 0.5000 | 0.5373 | 0.2637 | 0.5083 |
| scrambled P1/k0 | 0.1422 | 0.0250 | 0.1643 | 0.3828 | 0.1422 | 0.5083 |
| temporal-only P1/k0 | 0.1497 | 0.0548 | 0.1643 | 0.3791 | 0.1497 | 0.5083 |
| hints-only P1/k0 | 0.3140 | 0.5417 | 0.7143 | 0.6393 | 0.3140 | 0.5083 |
| no-info-p1-k0 | 0.1489 | 0.0333 | 0.1905 | 0.3798 | 0.1489 | 0.5083 |

Seen-count zero-shot acc is 0.0 for all arms; hidden diagnostic reported in
rows. Per-family P1/k0: ring MRR 0.3438 / hit@3 .450 / hit@5 .975 / matched
.5104 / seen .6667; torus .1266/.0/.0714/.2263/.3226; clusters
.3737/.75/1.0/.8167/.5357. Revisit bins P1/k0: `1` n=1 MRR .3333/hit@3 1.0;
`2-3` n=3 .2004/.3333; `4-7` n=19 .2768/.4211; `8+` n=127 .2470/.2992.
Hints-only-p1-k0 is the source ablation diagnostic (MRR .3140, do not
promote to primary).

- Primary contrast P1/k0 - hybrid-only joint MRR: mean `0.0`, CI `[0,0]`
  -> gate `primary-zero-shot-mrr-beats-hybrid` **FAIL**; hit@3/hit@5/matched
  contrasts also `0.0` CI `[0,0]`.
- The joint-score harness tests pass non-degeneracy on a real E2 dataset
  (seed2 clusters query edge `t9->t7`: joint MRR .5 vs hybrid 1.0; where
  Jaccard promotes `t6` at hop3 over `t7` hop2), but **no held-edge source in
  these 15 datasets has a where-sharing candidate that crosses its held
  successor rank** (where-sharing candidates are already nearer than the
  held successor); so the held-edge primary contrast remains 0.0 in this
  rerun. This is recorded as an empirical property of these layouts, not
  hidden.
- Seen-edge accuracy is count-only next-token prediction unchanged by where
  support/layout for every arm (0.5083 all arms); regression 0.0 <= 1pp ->
  gate `seen-edge-regression-le-1pp` **PASS**.

**No-information control:** `no-info-p1-k0` remains at/below analytic chance
under the joint score (MRR 0.1489 vs chance 0.2463; hit@3 0.0333 vs 0.2333;
matched MRR 0.3798 vs 0.4819) -> near-chance control PASSES (<= +0.10).

**Oracle ceiling:** topology-preserving oracle layout with held edges
included reaches aggregate joint-score MRR 0.9667 and hit@3 1.0000 (matched
MRR 0.9667; ring 1.0, torus 0.9286, clusters 1.0) -> >=0.9 PASSES.

## Decision gate

E1 still passes both gates; E2 fails its primary MRR gate while benchmark
validity checks pass (held edges inferable at distance 2, no-info control at
chance, oracle ceiling passed, seen-edge like-for-like gate passes). Decision:
**E1 passed, E2 failed -> investigate where-block/readout integration; do not
run E3-E5.** No default changed. S1b/S1c/deferred backlog/S2/S3 remain
separate design/approval paths.

## Budgets (E2-only rerun; E1 artifacts kept)

Artifacts: `demos/doom/results/spatial-s1/{e1.edn,e1-trials.jsonl,e2.edn,e2-trials.jsonl,e12-summary.edn,e12-budget.edn,e12-topology.edn}`.

One measured E2-only run (`/usr/bin/time -l jolt -A:doom -m
doom.spatial-eval e2-only` on quiet dev host): E2 internal wall **1471.8 ms**
(E1 prior wall 407.5 ms kept; combined summary 1879.4 ms); process real
1.86 s; process peak RSS **237,092,864 bytes** (~226 MiB), peak memory
footprint **201,852,544 bytes**; all under `<= 10 min` / `<= 2 GB`.

Per-dataset observed wall / peak-observed heap / max runtime-table bytes for
the 15 E2 seed x family datasets: wall 56.4-140.0 ms; peak observed heap
43.2-66.7 MB; table bytes 35,536 (ring/torus) or 35,520 (clusters). E1
geometry/table bytes unchanged (35,792). Full per-dataset rows are in
`e12-budget.edn` (`:datasets`) and `e12-summary.edn`. No `M^2` all-cells hop
table is built.
