# S1c scope-change amendment: pause S1b-2/P-S1b2; direct-affinity regions active; spatial.online opt-in

Status: **reviewed scope-change amendment (holon-1l7.8, 2026-12-19).** This
amendment supersedes the S1b-2 prerequisite wording in `docs/S1C-CONTRACT.md`
§1.3/§7.4 and the related freeze-map rows. It does not change frozen C0
numbers/targets, S1 defaults, or any adopted mechanism.

## Decision

1. **Direct-affinity regions are the active region-formation path for S1c
   (C1/C2).** Region formation consumes direct sparse affinity edges through
   the generic region/column contract. The direct affinity-community path is
   no longer merely a parity/debug path; it is the supported active path.
2. **Stop blocking C1/C2 on spatial-layout superiority claims.** C1/C2 do not
   require learned-layout validation or a spatial-layout superiority claim
   until a workload shows either:
   - direct sparse affinity hits a scaling limit (graph size, edge density,
     community quality, latency, memory, or update cost), or
   - genuine geometric coordinates are present and require a learned layout.

   Reopening requires a new reviewed pre-registration amendment (`P-S1b2`)
   before any redesign/tuning/run. Existing synthetic E6 criteria are not
   reused for tuning.
3. **P-S1b2 is paused, not a prerequisite or blocker.** No S1b-2 redesign,
   tuning, or full E6 run is in progress. Reopening criteria are the two
   workload triggers above plus a pre-registered redesign proposal that
   fixes the root causes below and defines adoption/downstream gates.
4. **`holon.spatial.online` is explicitly opt-in/unvalidated for
   spatial-layout superiority.** S1b-2a/2b arms are bench-only candidate
   options; there is no default or adoption change, no spatial-layout
   superiority claim, and S1 remains the signed-off spatial default.

## S1b-2 stopped preflight evidence

The S1b-2 WIP implementation/tests/preflight artifact landed as the stopped
baseline commit `04333ce` (initial local landing hash `4ad7faa` before the
scope-amendment doc correction; preflight artifact unchanged). The preflight
harness applies the pre-registered frozen-deficit stop rule
(`batch-end end-of-stream post-change AUC - frozen-layout end-of-stream AUC
>= 0.08` on every graph family/seed) before any full E6 rerun or recovery
scoring/reporting.

Result: **FAIL 15/15**, artifact
`demos/doom/results/spatial-s1b2/e6-preflight.edn`:

- `ring32-rewire`: deficits -0.0059 to -0.0250 (frozen beats batch-end on all
  5 seeds).
- `torus4x4-new-items`: deficits +0.0393 to +0.0749 (best seeds 3/4 at
  +0.0749/+0.0709; all below 0.08).
- `clusters15-rewire`: deficits +0.0095 to +0.0373 (all below 0.08).
- `:full-e6-run-started? false`, `:recovery-scored? false`,
  `:recovery-reported? false`; `:pass? false`; `:wall-ms 4876.327`.

Consequences: S1b-2 is **not adopted**; no defaults change (`make-map`
defaults remain lambda-sleep 0.25, sleep interval 500, hysteresis margin 1,
repulsion eta 0.005); S1b online E6 adoption remains FAIL; S1 remains the
signed-off default.

## Root-cause analysis of the stopped preflight/design

These are the likely design and baseline flaws identified in the user's
final review; they explain why knob changes (sleep/repulsion/hysteresis)
cannot be tuned into a fix:

1. **`add-affinity` has no decay.** It accumulates weights with only degree-8
   eviction, so pre-change history can swamp a post-change rewire and keep
   old edges dominant/crowded.
2. **Batch-end oracle is not a clean post-change oracle.** It may use the
   accumulated graph rather than a clean post-change-only affinity graph,
   confounding the recovery comparison.
3. **Spectral eigenvector/baseline structure.** Shifted power iteration on
   the ring's degenerate eigenvalues, 3D saddle configurations, and degree-cap
   crowding can produce layouts that do not represent the graph cleanly.
4. **Frozen control still births new items.** Step calls `birth-ids!` before
   the `frozen?` branch, giving the frozen control free centroid placement on
   the new torus items, which contaminates the "frozen-layout" comparison.
5. **`batch-affinity` leaked `:exclude-pairs`.** Held-out hint edges entered
   sleep/spectral targets, contaminating evaluation and sleep targets (fixed
   for the landed opt-in online module; the stopped redesign still needs a
   clean oracle).
6. **Global AUC ceiling/partial-rewire artifacts.** Global end-of-stream AUC
   over partial rewires has a high ceiling and frozen-layout artifacts that
   mask real recovery differences.
7. **Torus-to-sphere distortion.** The torus graph does not embed cleanly on
   the sphere, so geometric layout metrics conflate distortion with learning.
8. **Sleep/repulsion knobs cannot fix these.** The S1b-2a/2b mechanism arms
   tune consolidation/repulsion/hysteresis, not the accumulator/oracle/
   baseline flaws above.

## Redesign ideas if P-S1b2 is reopened later

Pre-register before implementation/tuning; do not select by post-hoc results:

- Lazy `0.999^dt` decay in `add-affinity` (forget stale pre-change history
  under the degree cap).
- Clean post-change-only batch oracle (exclude pre-change accumulation from
  the oracle graph).
- Drastic regime shift (full reassignment/deep permutation) that drops frozen
  performance toward ~0.50-0.65, avoiding the partial-rewire ceiling.
- Random frozen births or post-birth relocation scoring to remove the frozen
  control's free centroid-placement advantage.
- Changed-subgraph AUC, sphere-friendly graph families, and local kNN recall
  instead of global end-of-stream AUC alone.
- A simple decayed-attraction + context-centroid-birth baseline compared
  against sleep/hysteresis arms (isolate whether complexity adds value).
- Judge on downstream region metrics (region formation, decision quality,
  lifecycle stability), not synthetic AUC alone.

## Landed opt-in online fixes (not adoption)

The stopped S1b-2 implementation includes the following corrected bugs as
opt-in behavior under `holon.spatial.online`; they do not make it validated
for spatial-layout superiority and do not change defaults:

- displaced-feature raw-valid/occ-version trap fixed; snapshot/restore
  includes complete occ-version/raw-valid/need-* state;
- immutable geometry tables shared per resolution with per-thread BFS
  scratch; primitive `:occ` occupancy array maintained alongside `addr-idxs`;
- canonical `add-affinity`/singleton pair ordering;
- `:exclude-pairs` filtered from batch-affinity/consolidation targets;
- birth/repulsion RNG states derived from `:seed` and `seed+1`.

## Relationship to frozen C0/C1/C2

- C0 artifacts, frozen targets, and Revision 3 scaling are unchanged by this
  scope change.
- C1/C2 proceed with direct-affinity region formation; no spatial-layout
  superiority claim is made or gated.
- P-S1b2 remains paused until one of the reopening criteria is demonstrated
  and a new amendment is reviewed/frozen.
