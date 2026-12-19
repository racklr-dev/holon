# Spatial-structure S1 results (E1 passing; E2 layout validation passing)

Status: **S1 E1-E5 evaluation complete.** E1 passes both gates; E2
layout-validation passes all nine hints-only-vs-control contrasts (the
where-block spatial-prior gate is retired as structurally uninformative); E3
single-repository case study completed with controls/ceiling passing; E4
tracker calibration/path-integration/identity and latency pass but the primary
where-allocentric Doom agent gate FAILS (valid negative); E5 budgets and exact
rerun determinism pass. No engine/adoption default changed; no critic/credit
claim is made; S1 sign-off awaits review. Frozen pre-registration:
`docs/SPATIAL-DESIGN.md` including evaluation errata, spectral-learner/E2
reframing amendments, E3/E4 final pre-registrations, and S1b/S1c/deferred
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


## E3 single-repository case study (`holon@567f563`)

**Qualification:** strictly `holon@567f563 src/holon/**/*.clj` case study; no
generalization claim. Snapshot fixture sha256
`9b2ca554839fc70320cd1eee408cd9cd4d8090307d17d6d2a2aa31ee1c7bba82`.
`tree-sitter-jolt` was unavailable (empty local checkout, not fetchable); no
third-party dependency/licence added; harness used a deterministic static
parser over the committed fixture (limitation recorded). 681 namespace-
qualified defn/defn- ids, 1777 directed in-snapshot var references, 1695
canonical call edges; hints relations (non-held calls), groups (42
namespaces), hierarchy (42 namespace->vars). Held-out selection: 313 canonical
held pairs / 326 directed held call edges, all inferable at training-graph
distance 2 (245) or 3 (68); held edges absent from relations hints and DFS
stream, zeroed from all training sources incl groups/hierarchy and
scrambled/random controls. DFS walk covers all 681 ids (1313 tokens across
seeds/backtracking). Layout geometry `n=681 L=4 collision-displaced` varies by
arm; table bytes 126,816; offline wall **138.0 s** (rerun 136.9 s) and process
peak RSS **338,149,376 B** (~323 MiB; rerun 327,270,400 B), all under
`<=10 min / <=2 GB`; no M^2 table.

Arm means (5 seeds; no-info/oracle seed1 controls; pure deterministic spectral
layouts have zero-width seed CIs where appropriate):

| arm | retrieval@10 | zero-shot MRR | hit@3 | matched MRR | seen MRR | purity@5 | topo err |
|---|---:|---:|---:|---:|---:|---:|---:|
| combined-off | 0.1991 | 0.0917 | 0.0859 | 0.1988 | 0.1832 | 0.4668 | 0.7778 |
| combined-p1-k0 (primary) | 0.1991 | 0.0883 | 0.0859 | 0.1965 | 0.1792 | 0.4668 | 0.7778 |
| hints-only-off | 0.1718 | 0.0778 | 0.0663 | 0.1928 | 0.1059 | 0.5075 | 0.7179 |
| hints-only-p1-k0 | 0.1718 | 0.0790 | 0.0706 | 0.1894 | 0.1033 | 0.5075 | 0.7179 |
| temporal-only-off | 0.1528 | 0.0756 | 0.0761 | 0.1723 | 0.2902 | 0.3587 | 0.9335 |
| temporal-only-p1-k0 | 0.1528 | 0.0748 | 0.0755 | 0.1689 | 0.2796 | 0.3587 | 0.9335 |
| random-off / p1-k0 | 0.0147 | 0.0114/0.0116 | 0.0049 | 0.1095 | 0.0098 | 0.0469 | 0.9908 |
| scrambled-off / p1-k0 | 0.0178 | 0.0126/0.0118 | 0.0043 | 0.1091 | 0.0235 | 0.0563 | 0.9870 |
| no-info | 0.0230 | 0.0139 | 0.0092 | 0.1121 | 0.0095 | 0.0473 | 0.9513 |
| oracle-full-hints | 0.2439 | 0.1189 | 0.1135 | 0.2437 | 0.1426 | 0.4579 | 0.7812 |

Chance: zero-shot MRR 0.01048, matched chance MRR 0.10696, retrieval@10
chance 10/680 = 0.01471. Oracle ceiling PASSES (retrieval .2439 >= .10,
zero-shot MRR .1189 >= .05); no-info near-chance PASSES (retrieval .0230 <=
chance+.05, MRR .0139 <= chance+.05). Primary `combined-p1-k0` paired-seed
contrasts all CI lower > 0: vs random retrieval +.18436 [+.17209,+.19663],
zero-shot MRR +.07672 [+.06729,+.08721], matched MRR +.08723
[+.07324,+.10004]; vs scrambled +.18129 [+.16902,+.19509], +.07647
[+.06713,+.08924], +.08807 [+.07843,+.09884]; vs no-info +.17607
[+.16319,+.18804], +.07443 [+.06438,+.08604], +.08440 [+.07374,+.09510].
`hints-only-p1-k0` contrasts are also all positive and exclude 0 (retrieval
+.149..+.157; MRR +.065..+.067; matched MRR +.077..+.081). E3 is reported as
a descriptive single-repo case study (no adoption gate); no-info/random/
scrambled controls and oracle ceiling validate the harness.

## E4 Doom orientation/tracking

Tracker metrics (official scenarios unchanged; calibration matching pre-run
clarification uses one-to-one same-name smallest-bbox-size change because
actual sidecar label bbox sizes change with view perspective; direction sign
must match turn):
- Calibration: **2.953125 deg/tic** (fit n=6, left median = right median =
  2.953125, IQR 0.28125); held-out validation n=6, MAE **3.375 deg**, median
  **5.0625 deg**. Prior 1.25 was not assumed.
- Path-integration error (separate health_gathering seed1 12-turn probe):
  n=12, mean **2.0859 deg**, median **0.5625 deg**, p90 5.0625 deg;
  distance-bucket match 0.5833.
- Identity persistence: synthetic occlusion/reappearance stress fixture
  **8/8 = 1.0**; observed-label reappearance events n=47, persisted 44
  (**0.9362**).
- Off-path bit identity true; feature width baseline 627 -> where arms 827
  (where-block 200 bits at [627,827)).

Agent A/B (seeds 1-5 x 12 episodes; official scenarios unchanged; D2
hyperparameters same; primary `where-allocentric`; `where-egocentric` and
`where-shuffled` controls; `health_gathering` diagnostic-only S1):

| scenario | arm | raw mean | reached | mean steps | fire-on frac |
|---|---|---:|---:|---:|---:|
| defend_the_center | baseline | 2.217 | 40/60 | 108.10 | 0.7956 |
| defend_the_center | where-allocentric | 2.717 | 46/60 | 111.02 | 0.8260 |
| defend_the_center | where-egocentric | 2.867 | 52/60 | 112.50 | 0.8547 |
| defend_the_center | where-shuffled | 2.833 | 49/60 | 112.35 | 0.8404 |
| basic | baseline | -62.633 | 30/60 | 30.03 | 0.6376 |
| basic | where-allocentric | -40.333 | 36/60 | 25.52 | 0.7028 |
| basic | where-egocentric | -41.500 | 38/60 | 25.62 | 0.7189 |
| basic | where-shuffled | -34.583 | 39/60 | 24.52 | 0.6859 |
| health_gathering | baseline | 484.733 | 32/60 | 134.93 | 0 |
| health_gathering | where-allocentric | 459.400 | 27/60 | 130.27 | 0 |
| health_gathering | where-egocentric | 478.400 | 30/60 | 132.93 | 0 |
| health_gathering | where-shuffled | 379.733 | 14/60 | 114.93 | 0 |

Primary paired-seed contrasts (10,000 resamples seed 20261217):
`where-allocentric` - baseline: defend **+0.500** CI `[-0.050,+1.117]`
reached +6; basic **+22.300** CI `[-25.050,+86.517]` reached +6;
health (diagnostic) -25.333 CI `[-109.467,+44.200]` reached -5. Controls vs
baseline: egocentric defend +0.650 CI `[+0.050,+1.333]` reached +12; basic
+21.133 `[-26.583,+84.800]` reached +8; shuffled defend +0.617
`[~0,+1.250]` reached +9; basic +28.050 `[-19.217,+91.450]` reached +9;
health controls reported in `e4-summary.edn`.

**E4 primary gates FAIL as a valid negative:** no-regression defend PASS
(lo -0.05 > -0.3), no-regression basic FAIL (lo -25.05 < -15); reached gates
PASS (+6/+6 >= -3); improvement-at-least-one FAIL (no CI lower > 0 on gated
scenarios for primary allocentric; defend lo -0.05, basic lo -25.05). No
defaults changed. Egocentric/shuffled are controls, not gated.

**E4 reading — no spatial-specific attribution.** The controls show NO
spatial-specific effect: `where-egocentric` (defend 2.867/52, basic
-41.5/38) and `where-shuffled` (defend 2.833/49, basic -34.583/39) match or
beat the primary `where-allocentric` (defend 2.717/46, basic -40.333/36) on
both gated scenarios. The uniform improvement of all three where arms over
baseline is most plausibly a generic added-context-bits/capacity effect (all
three arms append the same heading-sector bit + track-presence bits at width
827), not spatial tracking. E4's negative is therefore both a gate failure
and a no-spatial-attribution result. Future where-block A/B tests must add a
same-width random-bits control and a heading-only control to separate
capacity from spatial information (recorded in the deferred backlog).

Latency with tracker on (defend_the_center, frame-skip 4, 1200 requested,
full 827-bit width, quiet host): 1191 steady decisions, median **1.231 ms**,
p99 **1.724 ms** -> PASS (<=2/<=5 ms); tracker overhead separately median
**0.061 ms**, p99 **0.166 ms**. E4 process wall 104.0 s, peak RSS
**278,626,304 B** (~266 MiB), footprint 243,435,328 B; rerun 109.9 s /
308,838,400 B; within memory budget; no M^2 table.

## E5 realtime/memory/determinism

`e5-summary.edn` records budgets, table bytes, determinism and test counts:
- Offline wall/peak budgets: E1/E2 max dataset wall 139.6 ms / max table
  35,792 B; E3 wall 138.0 s, peak RSS 338.1 MB, table bytes 126,816 B (all
  <=10 min / <=2 GB); E4 wall 104.0 s, peak RSS 278.6 MB, latency PASS;
  no `M^2` all-cells hop tables (bounded k<=6 neighborhoods only; layout
  table bytes well under 5 MB and table count bounded).
- Exact rerun reproducibility: E1 `true`, E2 `true`, E3 `true` (all rows/
  oracle/controls exact excluding wall/heap timing), E4 `e4-trials-exact`,
  `e4-metrics-exact`, `e4-ab-summary-exact` all `true` (timing fields
  excluded).
- Suites: full engine **326 tests / 21,792 assertions green**; demo unit
  **51/460**; demo+sidecar **60/498**.
- Engine defaults untouched; no critic/credit claims.

**Reporting footnotes.** Deterministic-layout contrasts (hints-only vs
random, and other deterministic spectral layouts) can have degenerate
zero-width paired-seed bootstrap CIs; these are descriptive, not precision
claims. Combined-arm source-weight dilution remains an S1b online
source-weighting item. The retired where-block spatial-prior contrast remains
a diagnostic and is not gated. E3 is a single-repository case study only
(no generalization claim), and no tree-sitter-jolt dependency was added (see
E3 limitation). E4 health_gathering is diagnostic-only in S1; no S2
translation was implemented. No defaults change; S1b/S1c/deferred backlog/
S2/S3 remain separate design/approval paths.

## S1b online experience-driven map + E6 (implementation and evaluation)

S1b implementation was added tests-first per the accepted pre-registration
(933d560, a27c3cf, 3163a22, 0409e7d, plus the pre-run negative-set correction
now recorded for torus old G_union 56 and clusters15 72 available non-edge
pairs). Engine additions are generic: `src/holon/spatial/online.clj` (online
per-feature map, attraction/repulsion, birth, hysteresis/address epochs,
capped O(n) affinity accumulator, sleep consolidation, persistence) and two
generic wrappers in `src/holon/spatial.clj` (`resolution-table`,
`spectral-unit-vectors`). Benchmark harness lives in
`bench/src/holon/bench/spatial_e6.clj`; tests are
`test/holon/spatial_online_test.clj` and
`bench/test/holon/bench/spatial_e6_test.clj`; runner is
`demos/doom/src/doom/spatial_e6.clj`; artifacts are committed under
`demos/doom/results/spatial-s1b/` (`e6.edn`, `e6-trials.jsonl`,
`e6-summary.edn`, `e6-criteria.edn`, `e6-latency.edn`). S1 defaults and
artifacts are untouched.

**Pre-registered adoption outcome: FAIL (all-gates false, adopt? false); no
default change.** All controls and failures are reported below; no
critic/credit claims.

### Latency, stress row, and memory

Singleton E6 stream step (one active token, <=7 pair events + 8 repulsion
samples; 300 measured steps after 100 warmup): **mean 0.0598 ms, median
0.051 ms, p99 0.365 ms** — meets the <=0.1 ms mean/median target. Sleep sweep
reported separately: mean 4.94 ms per consolidation (2 sweeps; amortized
0.0697 ms/stream-step at the 500-event trigger). Separate `k=16` active-set
stress row (not gated by 0.1 ms): 19.59 ms measured runtime during this run
(host was running unrelated CPU jobs; 960 pair updates + 8 repulsion samples,
n=16), O(n) state with capped degree-8 accumulator and no M^2 hop table.

### E6 end-of-stream means (5 seeds; checkpoint 2000)

| family | arm | AUC | zero-shot MRR | churn/1000 | persistence | mean cos | coarse cells |
|---|---|---:|---:|---:|---:|---:|---:|
| ring32-rewire | online | .9478 | .2343 | 106.7 | .9966 | .1424 | 16.8 |
| ring32-rewire | batch-end | .9621 | .2592 | 0 | 1.0000 | -.0308 | 18.8 |
| ring32-rewire | frozen-layout | .9635 | .2421 | 0 | 1.0000 | -.0313 | 17.6 |
| ring32-rewire | random-init | .8947 | .1925 | 200.7 | .9937 | .1264 | 15.4 |
| ring32-rewire | no-repulsion | .9262 | .2458 | 77.5 | .9976 | .4481 | 13.0 |
| ring32-rewire | no-hysteresis | .9497 | .2368 | 334.7 | .9895 | .1424 | 16.4 |
| torus4x4-new-items | online | .6948 | .1278 | 63.1 | .9965 | .4758 | 12.2 |
| torus4x4-new-items | batch-end | .7375 | .1476 | 0 | 1.0000 | -.0415 | 14.6 |
| torus4x4-new-items | frozen-layout | .7481 | .1041 | 0 | 1.0000 | -.0372 | 18.4 |
| torus4x4-new-items | random-init | .6728 | .1490 | 135.1 | .9933 | .4201 | 12.2 |
| torus4x4-new-items | no-repulsion | .6932 | .1882 | 51.4 | .9971 | .8023 | 8.8 |
| torus4x4-new-items | no-hysteresis | .6958 | .1286 | 295.4 | .9835 | .4758 | 11.8 |
| clusters15-rewire | online | .9322 | .2832 | 63.0 | .9958 | .2889 | 7.6 |
| clusters15-rewire | batch-end | .9527 | .2469 | 0 | 1.0000 | -.0692 | 10.6 |
| clusters15-rewire | frozen-layout | .9145 | .3132 | 0 | 1.0000 | -.0673 | 7.8 |
| clusters15-rewire | random-init | .9511 | .2806 | 87.5 | .9942 | .0410 | 7.6 |
| clusters15-rewire | no-repulsion | .9254 | .2713 | 39.7 | .9973 | .5870 | 6.0 |
| clusters15-rewire | no-hysteresis | .9327 | .2727 | 150.4 | .9899 | .2889 | 8.2 |
| coords24-move | online | 1.0000 | .6500 | 6.0 | .9997 | -.0417 | 20.0 |
| coords24-move | batch-end | .9779 | .3483 | 0 | 1.0000 | -.0399 | 15.2 |
| coords24-move | frozen-layout | .9512 | .2038 | 0 | 1.0000 | -.0388 | 13.2 |
| coords24-move | random-init | 1.0000 | .6500 | 6.0 | .9998 | -.0417 | 20.0 |
| coords24-move | no-repulsion | 1.0000 | .6500 | 6.0 | .9997 | -.0417 | 20.0 |
| coords24-move | no-hysteresis | 1.0000 | .6500 | 6.0 | .9997 | -.0417 | 20.0 |

`coords24-move` is the separate coordinate-tracking family (clamped anchors;
random-init/no-repulsion/no-hysteresis coincide) and is excluded from pooled
adoption criteria (a)/(b). Online mean learning curves (all arms/checkpoints
in `e6-trials.jsonl`): ring AUC by checkpoint 100..2000 =
.599/.599/.599/.915/.923/.919/.929/.928/.931/.930/.929/.942/.945/.947/.948,
MRR = .258/.258/.258/.218/.276/.224/.240/.238/.232/.235/.229/.242/.243/.232/.234;
torus AUC = .562/.562/.562/.651/.662/.666/.679/.683/.695/.696/.696/.694/.693/.698/.695,
MRR = .263/.263/.263/.160/.152/.134/.112/.112/.115/.112/.107/.110/.110/.113/.128;
clusters AUC = .626/.626/.561/.944/.954/.964/.939/.937/.939/.939/.945/.931/.928/.928/.932,
MRR = .236/.236/.277/.390/.364/.391/.355/.373/.349/.347/.350/.348/.327/.306/.283;
coords AUC = 1.000 throughout, MRR .750 through checkpoint 1000 then .650.

### Adoption criteria detail

- **(a) end non-inferiority/beat — FAIL.** Pooled paired bootstrap (15
  graph-family/seed pairs, 10,000 resamples seed 20261217): online - batch-end
  AUC mean -0.0258, 95% CI [-0.0406, -0.0141]; zero-shot MRR mean -0.0028,
  95% CI [-0.0286, +0.0239]; both lower bounds are <= -0.02. Per-seed AUC
  differences are negative on 14/15 pairs (clusters seed1 +0.0040 is the only
  positive).
- **(b) recovery — FAIL.** Online median recovery 50 events; ring seeds
  50/50/50/50/400; clusters all 50; torus 1000/censored/50/50/censored
  (seeds 2 and 5 censored >1000). Criterion requires every graph-family/seed
  <=500 and median <=500 (the torus censored seeds fail the every seed rule)
  and frozen-layout censored on >=3 of 4 families; frozen-layout recovered at
  50 events in 19/20 family/seed runs (only clusters seed3 censored), so 0/4
  families are censored. Frozen baseline layout remains competitive after the
  small relation changes because most edges/negatives are unchanged.
- **(c) bounded churn — FAIL.** Online mean churn/1000 by family: ring 106.7
  (exceeds <=100; per-seed 96.5-118.5), torus 63.1, clusters 63.0, coords 6.0.
  Mean address persistence .9963 passes >=.99. No-hysteresis separation passes
  (ring 334.7, torus 295.4, clusters 150.4; all >=2x online), so hysteresis
  benefit is supported but the churn bound is missed on ring.
- **(d) collapse control — FAIL.** Pooled graph-family means: no-repulsion
  end mean pairwise cosine 0.6125 >= online 0.3024 + 0.20 passes; occupied
  coarse cells no-repulsion 9.27 vs online 12.2 fails <=50% of online (<=6.1).
  Online collapse diagnostic: ring cos .1424/16.8 cells, torus .4758/12.2,
  clusters .2889/7.6; no-repulsion: .4481/13.0, .8023/8.8, .5870/6.0.
- **(e) all arms/controls reported — PASS.** All six arms, four families,
  five seeds, all checkpoints, curves, recovery, churn, persistence, and
  collapse diagnostics are in `demos/doom/results/spatial-s1b/`; no
  critic/credit claims.

S1b is therefore not adopted as a default: end-of-stream online association
is slightly below batch-end (and pool lower bounds miss the -0.02 margin),
torus new-item recovery is not uniformly within 500 events, ring churn
slightly exceeds 100/1000, and the no-repulsion occupancy separation misses
the <=50% criterion even though cosine separation passes. S1 remains the
signed-off default; S1c and deferred backlog remain separate approval paths.
`holon.spatial.online` is explicitly opt-in/unvalidated for spatial-layout
superiority; no default/adoption claim is made from these results.

## S1b-2 WIP baseline (preflight harness FAIL 15/15; not adopted)

The previously parked S1b-2 implementation/tests are landed as a documented
WIP baseline, not an adopted mechanism change. The implementation includes:

- `spatial/online.clj`: configurable `:lambda-sleep` (default 0.25) and
  `:sleep-interval` (default 500) with persistence in snapshot/restore, plus
  configurable `:hysteresis-margin` used by the address commit path.
- `bench/src/holon/bench/spatial_e6.clj`: amended E6 change events (8-edge
  ring rewire, 8 new torus tokens, 5-edge clusters rewire, 8 coords moves),
  candidate arms `S1b-2a` (`lambda_sleep=0.5`, sleep interval 250) and
  `S1b-2b` (`eta_rep=0.002`, hysteresis margin 2), per-candidate adoption
  criteria, and the pre-registered frozen-deficit harness stop rule.
- `demos/doom/src/doom/spatial_e6.clj`: `preflight` command writing
  `results/spatial-s1b2/e6-preflight.edn`; `run` writes full E6 artifacts
  only after the harness stop rule passes.

Preflight outcome: **FAIL 15/15** graph-family/seed entries against the
required `batch-end - frozen-layout >= 0.08` stop rule. Deficits ranged from
-0.0250 to +0.0749 (ring32 all negative; torus seeds 3/4 at
+0.0749/+0.0709; clusters all +0.0095..+0.0373). The full E6 rerun was never
started (`:full-e6-run-started? false`, `:recovery-scored? false`,
`:recovery-reported? false`); artifact is committed at
`demos/doom/results/spatial-s1b2/e6-preflight.edn`.

Consequences: S1b-2 is **not adopted** and no defaults change (`make-map`
defaults remain lambda-sleep 0.25, sleep interval 500, hysteresis margin 1,
and repulsion eta unchanged; S1b-2 arms are bench-only candidate options).
S1 remains the signed-off default. Under the reviewed 2026-12-19 scope-change
amendment (`holon-1l7.8`,
`docs/S1C-SCOPE-AMENDMENT-S1B2-PAUSED.md`), `P-S1b2` is paused and not a
C1/C2 gate; `holon.spatial.online` is opt-in/unvalidated for spatial-layout
superiority.

## S1c scope-change amendment: S1b-2 stopped, P-S1b2 paused, direct-affinity active

Effective 2026-12-19 (`holon-1l7.8`; `docs/S1C-CONTRACT.md` §1.3/§7.4 and
`docs/S1C-SCOPE-AMENDMENT-S1B2-PAUSED.md`):

- **Direct-affinity regions are the active C1/C2 path.** C1/C2 do not block
  on spatial-layout superiority or learned-layout validation until a workload
  demonstrates either a direct sparse-affinity scaling limit (graph size/edge
  density/community quality/latency/memory/update cost) or genuine geometric
  coordinates requiring a learned layout. Reopening P-S1b2 requires a new
  reviewed pre-registration amendment before any redesign/tuning/run.
- **S1b-2 stopped at preflight.** The frozen-deficit stop rule failed 15/15
  (`demos/doom/results/spatial-s1b2/e6-preflight.edn`, stopped baseline
  `04333ce`): ring32 frozen beats batch-end by .0059-.0250, torus deficits
  .0393-.0749, clusters .0095-.0373; full E6 not started; recovery not
  scored/reported; S1b-2 not adopted; defaults unchanged.
- **spatial.online opt-in/unvalidated; S1b-2a/2b bench-only.** No superiority
  claim, no default/adoption change, S1 remains signed-off default.

Root-cause analysis of likely design/baseline flaws exposed by the stopped
preflight:

1. `add-affinity` accumulates weights without decay (only degree-8 eviction),
   so pre-change history can swamp a post-change rewire.
2. The batch-end oracle may use the accumulated graph rather than a clean
   post-change-only affinity graph.
3. Spectral shifted power iteration on degenerate ring eigenvalues/3D
   saddles plus degree-cap crowding; torus does not embed cleanly on the
   sphere.
4. The frozen step still calls `birth-ids!` before the `frozen?` branch,
   giving the frozen control free centroid placement for new torus items.
5. `batch-affinity` leaked `:exclude-pairs` into hint affinities/sleep
   targets (fixed in the landed opt-in module).
6. Global end-of-stream AUC over partial rewires has ceiling/frozen-high
   artifacts; sleep/repulsion/hysteresis knobs cannot fix these flaws.

Redesign directions if reopened later (pre-register before tuning): lazy
`0.999^dt` decay in `add-affinity`; clean post-change batch oracle; drastic
regime shift (full reassignment/deep permutation) dropping frozen toward
~.5-.65; random frozen births or post-birth relocation scoring; changed-
subgraph AUC/sphere-friendly families/local kNN recall; simple decayed
attraction + context-centroid-birth baseline vs sleep/hysteresis arms; judge
on downstream region metrics rather than synthetic AUC alone.

Landed opt-in bug fixes (not adoption/validation): spatial.online displaced
raw-valid/occ-version trap + complete snapshot/restore occ state;
immutable geometry/per-thread BFS scratch; primitive occupancy array;
canonical add-affinity/singleton pair; exclude-pair filtering in
batch-affinity; birth/repulsion seeds from `:seed`/`(inc seed)`.
