# C0 scaling fixture pre-registration amendment (RESOLVED: Option 1, Revision 3)

Status: **ACCEPTED by user decision (2026-12-19) — Option 1 frozen in
`docs/S1C-C0-PREREG.md` Revision 3.** No hidden changes: dimensions, edges,
channels, candidate features/rewards, seeds, timing targets, artifact schemas
except `:c0-prereg-revision 3`, and the no-structural-transition assertion are
unchanged. Freeze commit: `8559b9b` (Revision 3 docs + generator + summary
revision + regression test; artifacts regenerated in the following clean
runner/artifact commit).

## Original contradiction (preserved for audit)

Frozen Revision 2 §5.2 required scaling active region `(t-1) mod R` with
`R=256` and no structural transitions over 300 events. Revisit gap is 256
committed events, exceeding column/region death patience 200, so columns and
regions die mathematically for R=256; clean evidence at R=256/C=16 seed802:
after 205 events cols=1560 regions=195 epochs=6/6 deaths=549; after 300 events
cols=800 regions=100 epochs=101/101. The scaling pass check was corrected to
inspect final state and honestly returned false for affected cases rather than
a false PASS.

## Accepted remedy (Option 1)

For scaling fixtures with `R>25`, active regions per event are
`{(t-1) mod R, ((t-1)+128) mod R}` (deduplicated); `R<=25` keeps
`{(t-1) mod R}`. Every active region's 8 columns are observed (all C channel
outcomes unchanged). Revisit gap is at most 128 events < death patience 200,
so R=256 preserves exact final counts columns=8R, regions=R, edges=32R,
slots=R+C and epochs 0 across warmup100+timed200 while retaining the frozen
zero-transition assertion. R=64 has offset 128 mod64=0 and deduplicates to the
existing single active region.

Rejected alternatives: Option 2 (drop zero-transition assertion and replace
with death accounting) and Option 3 (shrink R<=25) were not selected.
