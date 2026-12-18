# bnm-compat: a bnm.core-compatible facade over the Holon lattice

Phase 3 design note. Goal: newsroom can replace its `bnm.core` dependency with this
project without changing its logic, while all inference, learning and forecasting runs
through the generic Holon lattice engine. `bnm`, newsroom and `src/holon` are not
modified to make this work: domain/ontology/workflow code belongs here, in the adapter
project.

## Scope and constraints

- Drop-in API: the project exposes namespace `bnm.core` with the functions newsroom
  calls (`create`, `load`, `save!`, `add-events`, `add-coverage`, `outlook`, `record`,
  `drivers`, `label`) plus the rest of the small public surface (`restructure`,
  `flush-bins`, `register`, `period-eve?`, `risks`, `connections`).
- Model math is Holon: `holon.lattice.model` observe/forecast/restructure,
  `holon.lattice.track` for live period scoring/record, `holon.lattice.eval` and
  `holon.lattice.calibrate` for outlook/widening/calibration, `holon.lattice.store`
  codecs. `bnm-compat` owns the bnm-specific translation: ontology channel/kind
  options, geo label/kind rules, event normalization and exposure/volume routing,
  snapshot conversion, storage layout and the facade wrapper.
- Reuse bnm's domain data/utilities outside the engine where they define the input
  contract (`bnm.geo`, `bnm.events`, `bnm.ontology`, `bnm.time`, `bnm.extract`,
  `bnm.series` normalization and `bnm.structure/build`). No `bnm.model` inference or
  learning is used by the facade. Parity tests import `bnm.core` directly as the oracle.
- Engine invariance: `src/holon` stays free of bnm/ontology/domain literals and keeps
  generic defaults. All bnm config mapping and evaluation options live in
  `projects/bnm-compat`.
- Storage interoperability: uses the same parts/nodes `ModelStore` protocol shape as
  bnm (`bnm.store/ModelStore` in newsroom) so newsroom's `world-model-store` SQLite
  implementation works unchanged, including save-what-changed and reading a bnm seed
  snapshot.
- Newsroom and bnm repositories remain untouched. The actual newsroom dependency swap
  is a later follow-up after the facade and parity matrix here pass.

## Project layout

```
projects/bnm-compat/
  DESIGN.md
  deps.edn                  ; project aliases :test, :run, maybe :slice
  src/bnm/core.clj          ; thin newsroom-compatible facade (namespace bnm.core)
  src/bnm_compat/adapter.clj    ; config translation, kinds, eval options, label
  src/bnm_compat/state.clj      ; wrapper model state, exposure/volumes/pending,
                                ; event/coverage ingestion, bin learning, restructure
  src/bnm_compat/outlook.clj    ; outlook/register/record/drivers/connections
  src/bnm_compat/store.clj      ; compat store format, save-what-changed, SQLite interop
  src/bnm_compat/snapshot.clj   ; bnm file/model snapshot -> Holon model/store conversion
  src/bnm_compat/slice.clj      ; synthetic daily/weekly newsroom-like slice generator
  test/bnm_compat/*_test.clj    ; parity, store, snapshot, slice tests
  results/                      ; committed deterministic slice/parity reports
```

Tests run from the project with a dedicated test runner (`jolt -M:test` or a small
task alias) and do not require the newsroom checkout. `BNM_DIR` can point at the
read-only external bnm checkout for parity tests, or the pinned dependency is used.

## Facade model state

`create`, `load`, `add-events`, etc. operate on an opaque wrapper map. It keeps the
bnm-visible fields used by callers and tests, plus the Holon model and adapter state:

```clojure
{:config      <merged bnm-style config incl. structure-opts, restructure-every,
               min-coverage-days, spread-mode, period-bins, register-sims, scale>
 :structure   <bnm.structure/build result>
 :bin         <last learned bin or nil>
 :pending     <normalized events/coverage buffered by bin>
 :exposure    {source exposure}
 :volumes     {:epoch bin :units HashMap}
 :stats       {...}
 :calibration <augur-style probability table>
 :spread      <spread calibration map>
 :track       <track state (hist/clim/actual/forecasts/record), plain data shape>
 :lattice     <holon.lattice.model model>
 :saved       {:bin ... :ids ... :track ... :pending ... :legacy? ...}
 :compat/...  ; adapter-only keys, kept out of user-facing behavior}
```

Config mapping (`bnm_compat.adapter/holon-config`): take the merged bnm defaults and
user config and set Holon options to the same posterior-predictive semantics
(`:alpha-l1 0.0`, `:prior-normalize :total`, `:disp-update :constant-rate`,
`:disp-rate`, `:forecast-mode :posterior-nb`, `:param-uncertainty`, `:shock`,
`:bottom-up`, decays/forget/level-discount/share/scale-split/prior-weight/
max-growth/max-branching/pooling/blend-forget/level-noise/scale-split, channel names,
`period-bins`, etc.). Node kinds are annotated explicitly with `bnm.geo/kind` so
generic core needs no id regexes. Evaluation/track options use the adapter option
bundle (channels, escalation channels, scored kinds, kind order, outcome exclusions,
level names/levels, thresholds/history length/top-k).

## Ingestion and learning parity

`add-events` and `add-coverage` mirror `bnm.core` semantics exactly:

- Events are normalized maps (`:date :a1 :s1 :a2 :s2 :adm :type :mode :n`). Bin is
  `bnm.time/bin-of` with `:bin-days` (7), channel via `bnm.events/channel`; invalid
  channels, missing `a1`, and events at/before the last learned bin are ignored.
- Pending state stores raw normalized records per `[bin source]` as bnm does, with
  coverage sets and the legacy rule: a week that already holds a source's events with
  no coverage keeps the legacy reading; a covered week given an event for an
  uncovered day drops that source's coverage for that bin; a day in an already learned
  bin is ignored.
- Every new pending bin `< newest` closes and learns in order, including empty bins:
  - Compute `by-source` with bnm's coverage scaling (`min-coverage-days` default 3:
    a source covering fewer days is absent; partial coverage scales record counts by
    `bin-days / covered-days`).
  - Normalize with `bnm.series/observations` using the same exposure EMA (rate 0.08,
    scale 1000) and source-active averaging, keeping exposure/volumes/routes in sync
    with the wrapper (or a lightweight routing mirror). Pass
    `{:unit scale / sum(exposure)}` (after exposure update, same as `bnm.model/unit`)
    into `holon.lattice.model/observe!` with the observation map.
  - Update the Holon track with the same observations at bin `b`; on a period eve,
    forecast and register the period outlook using Holon forecast and adapter options
    (`horizon = period-bins`, `sims = :register-sims` default 100, `seed = b`,
    `min-rate = 0.0`, all levels) exactly as bnm's `forecast-on-eve`.
  - Every `:restructure-every` learned bins (default 4), rebuild the structure from
    wrapper volumes with `bnm.structure/build` and restructure the Holon model,
    preserving pending/track/eval state like `bnm.core/restructure`.
- `flush-bins` learns every buffered bin through newest inclusive.

## Outlook, record, drivers, label

- `outlook` calls Holon forecast (`:samples? true`, posterior-predictive mode) with
  the wrapper's Holon model and maps samples through Holon calibrate/eval/track using
  adapter options to produce the exact bnm row fields:
  `:node :name :kind :level :channel :recent :last :expected :low :median :high
  :stratum :p-escalate :sims :p-cal :p-clim :p-hist :bin :horizon` (defaults horizon
  13, sims 50, seed 1, levels excluding leaves, min-rate 0.5). `register`,
  `period-eve?`, `record`, `risks` map to Holon track helpers with the same input and
  output shapes. `label` reproduces bnm's readable names from `bnm.geo`.
- `drivers` reads from the store without loading the whole model where possible.
  For compat-format stores it reads the header plus the target and source node rows
  and recomputes the node's priors/alpha with Holon sufficient statistics/connection
  formula; for an unconverted bnm snapshot it applies the snapshot translator to the
  same rows (or falls back to full translation for that query). Output is sorted
  `{:source :kind :scale :channel :alpha :share}` rows truncated by `:n` (default 10).
- Optional self-tuning options (CUSUM, adaptive dispersion, prior/calibration modes,
  future sequence experts) pass through config/flags with parity defaults unchanged,
  so the newsroom-like slice can evaluate them later without changing the facade.

## Storage and snapshot import

Two store formats share the `ModelStore` parts/nodes layout (newsroom's
`world_parts`/`world_nodes` tables already store arbitrary named parts, node id/level/
links/data):

- Compat format `:format :bnm-compat/v1` (Jolt's EDN reader cannot read a
  keyword token whose name starts with a digit after `/`, so the header uses
  a readable version keyword; the spec's intent is unchanged):
  - `:header` = `{:format :bnm-compat/1 :lattice-version 1 :config ... :tracked ...
    :bin ... :exposure ... :stats ... :calibration ... :spread ... :pool ...
    :unit ...}`
  - `:volumes` = `{:epoch :units}`; `:pending` = normalized pending; `:track` =
    `holon.lattice.track/->part`
  - node rows: `{:id :level :links <EDN kind/parents/neighbors/children/sources/order>
    :data <holon.lattice.store encode-node bytes>}`.
- `save!` preserves bnm save-what-changed behavior via a `:saved` marker:
  - never saved, bin changed, node id/structure set changed, or loaded from legacy bnm
    snapshot: write `:header`, `:volumes`, `:pending`, `:track`, all node rows, and
    delete ids no longer present.
  - same bin and ids: write only `:pending`, plus `:track` when the track changed
    since load/save; no header/node writes. Returns the model with fresh `:saved`.
- `load` reads `:header` and returns nil when empty; compat headers reassemble through
  the Holon store codec and wrapper state; legacy bnm headers (`:format 3`) are
  translated by `snapshot` on load and marked legacy so their first `save!` rewrites
  the compat header/rows.
- Snapshot conversion (`bnm-compat.snapshot`):
  - reads bnm file/model store parts (`:header :volumes :pending :track`) and node
    rows (`BNM3` array payload `:h :last :ybar :smu :tmu :sa :ta :kappa :sk :tk
    :loss-own :loss-ch :disp` + links/sources);
  - builds the Holon model over the same structure/config/kind annotation, copies all
    shared learned/sufficient arrays per node and surviving source block, converts
    pool data and refresh priors/alpha/mu via Holon's refresh, initializes Holon-only
    fields (`:obs`, calibration/CUSUM fields) to neutral zero/default values;
  - converts exposure, volumes, pending, track, calibration, spread and header bin/
    stats; validates node source compatibility and format version;
  - exposes `import!` for converting a bnm file store directly into a compat store and
    is also used transparently by `load` for a seeded bnm snapshot.
- SQLite test fixture implements `bnm.store/ModelStore` over tables shaped like
  newsroom's `world_parts`/`world_nodes` (with write instrumentation) and/or wraps
  the Holon SQLite store, proving save-what-changed row/part counts, snapshot import,
  and bit-exact load/save round-trips.

## Acceptance matrix

1. **Synthetic daily stream parity** (vs `bnm.core` on identical event maps, source
   `"newsroom"` or test source, weekly bins):
   - create and initial structure parity;
   - interleaved `add-coverage` / `add-events` with daily dates, late events, duplicate
     coverage, partial coverage weeks, empty bins, and `flush-bins`; compare after each
     call: `:bin`, pending, exposure, volumes, node/links structure, and Holon forecast
     outlook totals against bnm forecast/outlook;
   - `outlook` rows exact fields/values within float tolerance; `record`,
     `drivers`, `label`, `register`, `period-eve?`, `risks`, `connections` parity;
   - save/load at each stage with a store fixture, continuing from restored state
     parity; SQLite save-what-changed counts (between bins only pending; after bin
     close all node rows; track-only registration; restructure deletes/inserts) and
     exact continuation.
2. **Snapshot seed import**: build a small bnm model, save to a bnm file store
   snapshot, import into compat store/model, verify structure/config/exposure/
   calibration/spread/track/volumes/pending parity and that forecasts/outlook/record
   from the imported model match bnm.core loading the same snapshot (within MC/float
   tolerance), then save/reload and continue learning parity. Test both explicit
   `import!` and transparent legacy-store load.
3. **Newsroom-like evaluation slice**: deterministic daily coded-event generator with
   newsroom source, tiny volumes, many zero days/weeks, coverage gaps, occasional
   regime shifts, multi-year weekly progression and quarterly eves; drive both
   bnm.core and compat facade with identical daily events/coverage; verify facade/
   bnm parity on every quarterly outlook/record and report calibration/PIT/coverage/
   Brier metrics on the slice (including after regime shifts and on quiet weeks).
   Artifact committed under `projects/bnm-compat/results/`.
4. **Generality/layout**: layout test remains green; engine `src/holon` has no bnm or
   domain imports/tokens; bnm and newsroom repos untouched.

## Risks and decisions

- **Namespace shadowing**: `bnm-compat` provides `src/bnm/core.clj` while depending on
  bnm for domain namespaces (`bnm.geo`, `bnm.events`, `bnm.time`, `bnm.store`, etc.).
  Decision: project `:paths ["src" ...]` precede dependency paths in Jolt, so the
  compat `bnm.core` wins in this project; a test asserts the `compat-facade` marker var
  and the two-phase oracle runner uses a bnm-only temp classpath without `src`. No
  namespace shim is needed.
- **Snapshot state gaps**: Holon-only fields have no bnm snapshot equivalent; neutral
  initialization must not alter posterior-predictive forecasts/learning. Tests compare
  imported snapshot forecasts vs bnm on the same snapshot; if an old field materially
  affects defaults, map it explicitly rather than approximate.
- **Forecast parity from snapshot**: conversion must preserve enough statistics for
  parameter-uncertainty forecast draws (same shapes/pool/priors); parity tests cover
  horizon-13 samples/moments on imported snapshots, not just point rates.
- **Performance**: outlook at 200 sims is expected to become the newsroom pain point;
  C1 parallel forecast (`:workers`) is next phase and slots into the Holon forecast
  call without changing facade semantics.
- **No engine changes for compatibility**: if parity exposes a generic engine gap,
  fix it in `src/holon` generically with tests and keep bnm-domain mapping here.

## Implementation status

Implemented under `projects/bnm-compat`:

- `src/bnm/core.clj` is the loaded facade (`compat-facade` marker); `bnm-compat.adapter`,
  `state`, `outlook`, `store`, `snapshot` and `slice` hold the domain mapping,
  ingestion/learning, forecast/outlook/track, persistence and evaluation code.
- Config `:kind-fn` is set to the adapter's bnm kind rule as the generic Holon track
  fallback for ids of nodes dropped by a restructure (their live registered forecasts
  still score under their bnm kind; the stored `:lattice-config` strips the function
  and `load` reattaches it).
- Compat header format is `:bnm-compat/v1` (see storage section for why).
- Oracle artifacts committed under `fixtures/` (`synthetic-parity.edn`,
  `slice-parity.edn`, `synthetic-seed.bnm`, `synthetic-seed-expected.edn`) are
  regenerated with `oracle/run.sh {synthetic|slice|snapshot}` on a bnm-only classpath.
- `jolt -M:test` from `projects/bnm-compat` runs 11 tests / 174 assertions: synthetic
  daily-stream parity (0 diffs; max numeric diff ~7e-12), newsroom-like slice parity
  (8 quarters, 0 diffs; max numeric diff ~2.3e-12) plus committed metrics report in
  `results/slice-report.edn` / `.txt`, legacy snapshot deep/sample-level parity,
  continuation, transparent load/first-save rewrite, explicit `import!`, drivers
  subset-read checks, and SQLite save-what-changed transition counts.
- `run-forecast` passes `:workers` through from opts or config when supplied; Phase 4
  C1 now provides Holon's core-count/JOLT_WORKERS default, chunk/sim cap, inline
  small-job threshold, shared bounded pool and nested-worker guard without changing
  facade semantics or outputs.
