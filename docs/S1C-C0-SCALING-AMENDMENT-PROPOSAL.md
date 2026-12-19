# C0 scaling fixture pre-registration amendment proposal (docs-only, for review)

Frozen §5.2 requires scaling active region `(t-1) mod R` with `R=256` and no
structural transitions over 300 events. Revisit gap is 256 committed events,
which exceeds column/region death patience 200, so columns and regions die
mathematically for R=256; clean evidence: at R=256/C=16 seed802 after 205
events cols=1560 regions=195 epochs=6/6 deaths=549; after300 cols=800
regions=100 epochs=101/101. Current scaling `:pass?` has been corrected to
inspect final state and now returns false for affected cases rather than a
false PASS.

Proposed remedies for review (choose one, then freeze updated pre-reg):
1. For scaling fixtures with `R>25` (revisit gap >200), activate each region's
   columns on a schedule within death patience (e.g., active region set
   `{t mod R, (t+128) mod R}` or keep anchor activity every <=200 events)
   while preserving dimensions/edge/channel/candidate formulas; or
2. Drop the zero-structural-transition assertion for scaling fixtures and
   replace it with explicit final-state bounds/death accounting (report
   transitions and keep linear-memory/degree/no-M^2 checks); or
3. Reduce scaling R test sizes to `<=25` (would change frozen dimensions,
   not recommended).

No frozen value or tolerance has been changed silently; this proposal awaits
explicit review/freeze before altering the scaling generator expectation.
