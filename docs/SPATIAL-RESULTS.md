# Spatial-structure S1 results (E1 passing; E2 layout validation passing)

Status: **E1 passes both gates; E2 where-block spatial-prior gate retired as
structurally uninformative; E2 layout-validation primary gate PASSES all nine
hints-only vs control contrasts plus the like-for-like seen-edge gate.**
Both valid S1 evaluations now pass, so per the amended design the next stage
is E3 (single-repository case study), E4 (Doom orientation/tracking) and E5
(budgets) under their existing pre-registrations. No engine/adoption default
changed; no critic/credit claim is made. Frozen pre-registration:
`docs/SPATIAL-DESIGN.md` including the evaluation erratum, spectral-learner
amendment, E2 redesign/readout/reframing amendments, and the S1b/S1c/deferred
backlog design-only sections.

## Audit trail

- `3891688`: spectral-learner E1/E2 rerun (E1 passed, old E2 failed).
- `ef70032` -> `9065e10`: inferable E2 redesign, MRR metric, no-info control,
  like-for-like seen gate; full engine suite 320/21865 at fix.
- `c531c99`: revised S1c design with column/region identity contract and
  controls (design doc only).
- `8013035`: redesigned-E2 rerun (accepted valid negative for hop-first readout).
- `32407af` / `65ecc43`: joint spatial-prior score amendment.
- `b12aa40` / `1347c80` / `aed1518`: joint-score tests, implementation, rerun
  (accepted valid negative for where-block spatial-prior gate; retired).
- `ea78e07`: S1c unit/aggregation clarification + E2 verdict/layout-validation
  reframing amendment (design doc only).
- `00532d5`: failing tests-first for layout-validation contrasts.
- `519a9f4`: layout-validation implementation/gates; full engine suite
  **325 tests / 21908 assertions green**; spatial eval 17/2073; demo unit
  49/440; demo+sidecar 58/478.
- Current report commit: E2 layout-validation rerun artifacts +
  `docs/SPATIAL-RESULTS.md` updated.
- Superseded early diagnostics remain under `demos/doom/results/spatial-s1/superseded/` (not results).

## E1 association quality (unchanged)

Ring n=32: first-neighbour + second-neighbour hints, held-out every 4th
first-neighbour edge (8 pairs), 24 seeded random non-edge negatives, 240-token
seeded walk on training graph. Geometry `:n 32 :L 3 :occupancy 0.0333
:collision-displaced 0`, table bytes 35,792. Mean ROC-AUC / precision@10:
temporal-only 0.7969/0.58, hints-only 0.9505/0.74, combined 0.9281/0.70,
random 0.3250/0.12, scrambled 0.5099/0.28. Paired bootstrap:
combined-random `+0.6031 [+0.5276,+0.6740]` PASS; combined-temporal-only
`+0.1313 [+0.0427,+0.2714]` PASS. Oracle full-hints AUC seeds 1-5
`[0.9635,1.0,0.9688,0.9974,0.9818]`, min 0.9635 >= 0.95. Absolute topology:
ring edge 2.5313 / spread ratio 0.9739; torus 16x16 edge 2.7363 / 0.9894;
tree 63 parent-child 2.7258 / 0.9495; coordinate rank corr 0.8759 (>0.8).
E1 artifacts unchanged.

## E2 verdict and layout-validation results

**Where-block spatial-prior gate retired.** The E2 where-block Jaccard and
hop distance derive from the SAME layout (coarse-cell membership is a
coarse-graining of proximity). On seed 1 families the held successor never
shares a coarse cell with its source (`v-shares-cell 0` for ring/torus/
clusters), and wherever a where-sharing candidate exists it is already nearer
than the remote held successor; the +2 Jaccard boost never crosses the held
successor's rank (combined hop MRR == combined joint MRR exactly; hints-only
too). Any score on (hop, Jaccard-of-same-layout) cannot let the where-block
beat the same layout without it. This gate is retired and is not iterated
again. Where-block-as-input-feature is tested in E4 (Doom D2 A/B), not here.

The E2 benchmark remains valid and is retained: families ring16/torus4x4/
clusters15 (tree dropped), redundant hint relations (all held edges at
training-graph distance 2), exclusion/no groups, MRR + hit@3/hit@5 + matched
subset, controls, oracle, no-info, like-for-like seen gate. Harness tests
remain green: equal-hop where-sharing ordering, one-hop vacuity, real-dataset
non-degeneracy, oracle >=0.9, no-info near chance. Controls under joint score:
no-info MRR .1489 / hit@3 .0333 / matched .3798 (below chance .2463/.2333/
.4819); scrambled .1422/.025/.3828; random .2637/.1905/.5373; oracle .9667/
1.0/.9667.

**Primary E2 claim = layout/association validation.** Primary arm
`hints-only-p1-k0` (source ablation; combined arm diagnostic only) versus
controls `random-p1-k0`, `scrambled-p1-k0`, `no-info-p1-k0`, paired-seed
bootstrap over 5 seeds x 3 families (per-seed mean across families; 10,000
resamples seed 20261217, percentile 95% CI):

| contrast (hints-only minus control) | mean | 95% CI | gate lo>0 |
|---|---:|---|---|
| random MRR | +0.05027 | [+0.05027,+0.05027] | PASS |
| random hit@3 | +0.35119 | [+0.35119,+0.35119] | PASS |
| random matched MRR | +0.10209 | [+0.10209,+0.10209] | PASS |
| scrambled MRR | +0.17171 | [+0.16614,+0.17752] | PASS |
| scrambled hit@3 | +0.51667 | [+0.50000,+0.53333] | PASS |
| scrambled matched MRR | +0.25654 | [+0.23455,+0.27810] | PASS |
| no-info MRR | +0.16505 | [+0.15344,+0.17463] | PASS |
| no-info hit@3 | +0.50833 | [+0.48333,+0.53333] | PASS |
| no-info matched MRR | +0.25956 | [+0.24861,+0.27060] | PASS |

All nine contrast CIs exclude 0; seen-edge count-only regression 0.0 <= 1pp
PASS. E2 layout validation **PASSES**.

Arm means (joint spatial prior; MRR / hit@3 / hit@5 / matched MRR / seen):
hybrid-only .2814/.4000/.6821/.5178/.5083; P1/k0 .2814/.4000/.6821/.5178/
.5083; P1/k1 .2800/.4000/.6821/.5136/.5083; P2/k0 .2814/.4000/.6821/.5178/
.5083; random .2637/.1905/.5000/.5373/.5083; scrambled
.1422/.0250/.1643/.3828/.5083; temporal-only .1497/.0548/.1643/.3791/.5083;
hints-only .3140/.5417/.7143/.6393/.5083; no-info .1489/.0333/.1905/.3798/
.5083. Combined P1/k0 remains a source-weight diagnostic (combined > chance
but diluted by fixed equal source weights; hints-only > combined is an S1b
online source-weighting item). The retired P1/k0 vs hybrid where-block contrast
remains 0.0 and is not gated. Revisit bins P1/k0: `1` n=1 MRR .3333/hit3 1.0;
`2-3` n=3 .2004/.3333; `4-7` n=19 .2768/.4211; `8+` n=127 .2470/.2992.
Geometry/source shares unchanged (ring/torus n=16, clusters n=15, L=3,
occupancy .0167/.0156, collision 0, table bytes 35,536/35,520; source shares
ring `{:temporal .357 :relations .643}`, torus `{:temporal .433 :relations
.567}`, clusters `{:temporal .297 :relations .703}`).

## Decision gate

E1 passes both association gates and E2 passes layout-validation gates with
benchmark controls valid. Proceed to **E3 (single-repository holon@567f563
case study), E4 (Doom orientation/tracking with where-block as input feature:
baseline vs +where, egocentric-only, shuffled tracker), and E5 budgets** under
the already-amended pre-registrations. No defaults change; no critic/credit
claims.

## Budgets (E2-only rerun; E1 artifacts kept)

Artifacts: `demos/doom/results/spatial-s1/{e1.edn,e1-trials.jsonl,e2.edn,e2-trials.jsonl,e12-summary.edn,e12-budget.edn,e12-topology.edn}`.

One measured E2-only run (`/usr/bin/time -l jolt -A:doom -m
doom.spatial-eval e2-only` on quiet dev host): E2 internal wall **1569.2 ms**
(E1 prior wall 407.5 ms kept; combined summary 1976.8 ms); process real
1.96 s; process peak RSS **236,994,560 bytes** (~226 MiB), peak memory
footprint **201,754,240 bytes**; all under `<= 10 min` / `<= 2 GB`.

Per-dataset observed wall / peak-observed heap / max runtime-table bytes for
the 15 E2 seed x family datasets: wall 55.9-139.6 ms; peak observed heap
43.3-66.8 MB; table bytes 35,536 (ring/torus) or 35,520 (clusters). E1
geometry/table bytes unchanged (35,792). Full per-dataset rows are in
`e12-budget.edn` (`:datasets`) and `e12-summary.edn`. No `M^2` all-cells hop
table is built.
