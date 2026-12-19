# Helper reuse and anti-handrolling checklist

Review/fix workflow for duplication and hand-rolled copies of existing helpers.
The quality gate catches new duplicate *function families* and new duplicate
*top-level definitions*; helper reuse itself still requires a search before
writing code and before/after metrics evidence in the fix report.

## Before/after metrics workflow

Run on a clean tree (or a clean archive/worktree) that does not include parked
files or unrelated uncommitted edits, so duplicate families and cleanup
findings reflect only the change under review.

Before a fix group:

1. `jolt quality` — static gate against `quality/metrics-baseline.edn`: queue,
   warning/error lints, duplicate function families, duplicate top-level defs.
2. `jolt metrics-report` (or `--fast` / `--no-git --no-abstractions` when git
   history is not needed) — full report to `target/metrics/`, including the
   `cleanup` section (unused requires, unused private defs, unreferenced public
   defs) and the full `:duplicates` list.
3. Record the duplicate family list/count, cleanup candidates, and
   warning/error lints.

After the fix group, run both again and record the same numbers plus what
changed (families removed/merged, cleanup items removed, lints fixed, tests
run). Keep intentional duplicate families only with a written justification
(e.g. pure/native performance twins or a standalone tool boundary) and list
them in the report.

Baseline refresh is explicit and deliberate: `jolt metrics-baseline` writes
schema version 2 (queue, lints, canonical duplicate function families). Never
refresh a baseline to hide a new finding. The old committed schema 1 baseline
(at the time this check landed) lacks `:duplicates` and will be refreshed on a
clean reviewed commit; the gate reports a schema-version mismatch until then.

## Canonical helper-reuse rules

Before hand-building a vector, prediction, aggregation, hash, or codec, search
the local namespace/module (and shared utility namespaces) for an existing
tested helper and call it. Extend or consolidate an existing helper instead of
copying it.

- **Binary predictive probabilities** — use
  `holon.region.belief/predictive-probs` (returns ordered probabilities
  `[P(outcome 0) P(outcome 1)]`, i.e. `[(- 1 p) p]`). Do not hand-build
  `[(:mean pred) (- 1.0 (:mean pred))]` or reorder/invert the pair; the
  binary calibration path must use the node's predictive probabilities in
  outcome order. See `holon.region.state` update-channel and the regression
  test in `test/holon/region/state_test.clj`
  (`binary-channel-calibration-uses-predictive-probs`).
- **Canonical EDN and SHA-256** — use
  `holon.region.schema/canonical-edn`, `sha256`, and `digest` for deterministic
  canonical text/hashing rather than writing another sorter/hash inline. Note:
  `holon.quality` currently carries its own standalone `canonical-edn`/`sha256`
  for the opt-in metrics tool; that duplicate is known and tracked under
  holon-3sh.22 / holon-85q.28, not a license to add more copies.
- **Serialization/store codecs** — use the shared codec in `holon.store`
  (`encode-arrays`, `encode-arrays-mixed`, `decode-arrays`,
  `decode-arrays-typed`) and the existing typed/value serialization helpers in
  `holon.region.schema` / `holon.agent.state` as appropriate. Do not copy
  `serialize-value`/`serialize-array`/decode loops into another subsystem; see
  holon-85q.28 for the consolidation of columns/agent/region/spatial/scope/
  experts persistence and single-owner mutation contracts.
- **Statistics and aggregation** — reuse existing helpers: median/quantile
  (`holon.region.calibration/quantile-edges`, existing median helpers),
  paired bootstrap/CI (`holon.region.calibration/paired-bootstrap`), argmax
  and softmax (`holon.readout/softmax`, `holon.region.calibration/softmax`,
  `holon.agent.policy/softmax!`/`softmax-pure!`, existing argmax helpers),
  rather than adding a local copy. Where pure/native twins are required for
  performance, share their inner definition/generator or document the
  intentional parallel implementation.
- **Boundary rule** — shared engine helpers stay generic: `src/holon` must not
  import domain/bench/demo tokens or modules. Put a helper in the lowest
  appropriate shared namespace, add/adjust tests, and update call sites.

## Known handrolling audit links

- **holon-85q.2 / holon-1l7.3** — region/state binary channel calibration
  probabilities inverted in update-channel; fix uses
  `belief/predictive-probs` instead of a hand-rolled binary probability pair
  (regression coverage in `test/holon/region/state_test.clj`).
- **holon-3sh.22** — repo-wide duplicate helper inventory/consolidation
  (median/quantile/bootstrap copies, parse-args, argmax, softmax/logits,
  pure/native twins, etc.); record intentional retained twins there.
- **holon-85q.28** — array serialization and single-owner mutation model
  consolidation; includes the duplicate pure-Clojure SHA-256 canonical-edn
  copy between `holon.quality` and `holon.region.schema` and
  `serialize-value`/store codec duplication across subsystems.
- **holon-3sh.24** — this checklist plus the duplicate-family quality ratchet
  and shared duplicate-top-level-def scanner.

## Automated guards

- `test/holon/source_hygiene.clj` (`holon.source-hygiene`) is the shared scanner
  for duplicate top-level definitions in one file (forward `declare`s and
  `defmethod` entries allowed; parked S1b-2 files excluded). It runs in the
  default test suite via `test/holon/source_hygiene_test.clj` and in `jolt
  quality`; duplicate definitions fail the gate and print the file and names.
- `quality/metrics-baseline.edn` schema 2 stores canonical duplicate function
  families keyed only by sorted endpoint maps `[{:path .. :name ..} {:path ..
  :name ..}]` (line numbers and NCD distance ignored). The gate fails on any
  new family, allows fixed families, and prints the new families.
- Patterns not reliably automatable (semantic helper misuse such as using a
  hand-built probability pair where a helper exists, or whether a codec copy is
  intentional) must be checked in review and documented in the fix report.

## Review evidence requirements

Every fix/review report must include:

- before/after `jolt quality` results (gate checks for metadata/errors/queue/
  lints/duplicates/duplicate-defs) and duplicate family counts/list;
- before/after full `jolt metrics-report` summary: duplicate family list,
  cleanup findings (unused helpers), warning/error lints;
- any intentionally kept duplicate families or parallel helpers with reasons;
- commands/tests run (including `jolt -M:quality selftest` when quality tooling
  changes) and clean-tree/archive state;
- confirmation that no guards were weakened, skipped, or hardcoded.
