# Manuscript v4.11 — prepared, not submitted

This revision incorporates supported suggestions from two manuscript reviews.
It uses existing artifacts only; no training or model inference was performed.

- Added CRTR (Ziarko et al., NeurIPS 2025) and Sub-Goal Trees (Jurgenson et al.,
  ICML 2020), distinguishing full cube solving and recursive planning from this
  paper's exact midpoint evaluation.
- Shortened the abstract, clarified the empirical contribution, defined D8/D9
  on first use, and reduced repeated qualifications.
- Replaced an overbroad minimum-distance description with the diagnostics
  actually measured: legality, legal-output depths, constrained decoding and
  repair edits.
- Added explicit endpoint/displacement bucket definitions and exact bucket-9
  pool sizes, distinguished from sampled distinct-displacement counts.
- Added the existing D9 results to the width table; all original table values
  remain unchanged.
- Reported an existing post-hoc inverse-bucket stratification: on 48 D8 pairs
  where both directed displacements lie in bucket 9, width-1024 seeds 0 and 1
  solve 36 and 32, while both ordinary width-512 checkpoints solve zero. Small
  denominators, Wilson intervals, and the exploratory status are explicit.
- Reproduced all saved D7-D9 stratum counts from cached logits. Published a
  summary/verification script and input hashes.
- Replaced the five-pass/canonical versus eight-pass/any-path probe comparison
  with eight-pass any-path models. Sample pairing is specified per panel.
- Added a saved-training-history figure, with D8 unlock timing, in Appendix A.
- Moved the detailed sampler audit to Appendix A; retained its main-text summary.
- Renamed the unmatched puzzle comparison section; retained its recipe caveat.
- Checked the two disputed citation titles against current arXiv pages. Existing
  Chen and Sesodia titles are correct and were retained.
- Retained the short end-of-text AI disclosure. Only the anonymous TMLR build
  also has the first-page pointer required by the TMLR FAQ.

Original checkpoints, training code, reported measurements and scientific
release v0.4.0 are unchanged. Derived presentation additions are in the current
repository, not retroactively included in the immutable Zenodo snapshot.
Nothing has been submitted to arXiv or TMLR. Suggested new training experiments
remain possible follow-up work, not newly scheduled experiments.
