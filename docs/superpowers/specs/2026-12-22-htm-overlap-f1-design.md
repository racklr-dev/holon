# HTM Action-SDR F1 Scoring

## Intent

Issue #16 removes the tie between a one-cell match and a much larger correct match while preserving penalties for over-broad predictions.

## Change

In `holon.columns.temporal-memory/action-score`, replace `|intersection| / |predicted|` with the F1 score `2|intersection| / (|predicted| + |goal|)`.

- Empty predictions and empty goal sets score zero.
- Complete matches score one.
- A one-cell hit scores below a larger correct match under otherwise equal conditions.
- No configuration, dependencies, domain rules, RNG, or runtime wiring changes.

The user selected F1 over Jaccard. The alternative of retaining precision-only scoring was rejected because it does not measure coverage.

## Verification

Add focused tests for empty inputs, single hits, multi-cell matches, and over-broad predictions. Run `holon.columns.temporal-memory-test` and `jolt test`.
