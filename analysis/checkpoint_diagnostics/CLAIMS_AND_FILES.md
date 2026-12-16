# Manuscript evidence index

The stable LaTeX labels identify tables/figures despite editorial renumbering.
All paths start at analysis/checkpoint_diagnostics/ unless stated otherwise.

| Claim/label | Data | Computation |
|---|---|---|
| tab:legal-map, D7-D9 raw/MAP counts | six *_fresh_n512.json/NPZ; fresh_n512.npz | checkpoint_diagnostics.py; verify_cached_results.py |
| fig:recurrent-readout | same pass trajectories; confirm_D1_results.json; additional_inspections/antigravity_D1_logit_inspection.json | figures/make_revision_figures.py |
| tab:decoder-hierarchy | decoder_ablation_results.json | decoder_ablations.py |
| Legal decoder proof checks | decoder_validation.json | checkpoint_diagnostics.py --validate-only |
| Correct supervised intermediate depths | extended_cached_results.json | extended_cached_analysis.py |
| D1 corner localisation | additional_inspections/antigravity_D1_logit_inspection.json; D1_key_findings_verified.json | same-stem script; verify_D1_key_findings.py |
| Pass-3 screen and confirmation, tab:ablation-confirm | additional_inspections/causal_pass3_results.json; confirm_pass3_results.json; saved predictions and samples | causal_pass3_interventions.py; confirm_pass3_feedforward.py; summarize_causal_inspection.py |
| Copy-A/proximity control on D8 | review_followup/ablation_D8_proximity.json; original screen predictions | review_followup/inspect_review_confounds.py |
| D2-D4 follow-up | review_followup/low_distance_results.json; sample and two prediction NPZs | review_followup/inspect_review_confounds.py --infer; verify_review_results.py |
| Hamming/MAP overlap and each rescued output's corner/sticker edits | review_followup/rescued_output_geometry.json, including rescued_pairs | review_followup/inspect_review_confounds.py |
| Inverse-displacement caveat; tab:inverse-strata | reversal_split_audit.json; ../manuscript_checks/D8_inverse_stratification.json | ../manuscript_checks/summarize_existing_evidence.py (optional cache verification) |
| Original path multiplicity | package analysis/path_multiplicity/correlate.json | original correlate.py provenance copy |

The follow-up changes no weights or main benchmark counts. D2, D3 and D4 contain
only 3, 37 and 91 distinct displacements in their 128-pair samples. Reported corner
edits are to the selected correct MAP answer, not minimum distance to every
valid midpoint. The follow-up rules out a literal constant-A output on these
samples, not every input-conditioned bias or off-distribution effect.

Additional presentation figures use the saved histories and probe results;
`figures/plot_manuscript_evidence.py` records all input hashes and plotted values
in `figures/manuscript_evidence_data.json`. Exact displacement-pool sizes are in
`analysis/manuscript_checks/displacement_pool_counts.json`. These derived
summaries and the plotting script are in the current repository, and postdate
the immutable v0.4.0 snapshot. The underlying caches and original results have
not changed. No model inference or new training was used for this revision.
