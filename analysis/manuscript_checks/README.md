# Saved-evidence summaries and presentation figures

This directory summarizes existing results for the manuscript. It does not add
training runs, model inference, independently collected samples or checkpoints.
The inverse-bucket source counts were already present in
`analysis/checkpoint_diagnostics/reversal_split_audit.json`.

- `D8_inverse_stratification.json`: D8 raw forward accuracy in the three
  inverse-bucket strata, with denominators and Wilson intervals. These are
  post-hoc subsets of the same 512 examples; they are not separate replications.
- `displacement_pool_counts.json`: exact available hash-pool sizes by distance,
  not the number of distinct displacements observed in any test sample.
- `cache_verification.json`: cached-logit and sample hashes from an independent
  recomputation of the existing D7-D9 forward/reverse counts in every stratum.

To reproduce the D8 summary from the public JSONs, from the repository root:

```bash
python analysis/manuscript_checks/summarize_existing_evidence.py
```

For full verification, first unpack the separately checksummed diagnostic cache
supplement attached to GitHub release v0.4.0, then supply its paths:

```bash
python analysis/manuscript_checks/summarize_existing_evidence.py --cache-dir PATH_TO_DIAGNOSTIC_CACHES --table PATH_TO_CUBE_TABLE_NPZ
```

This mode reads cached scores and the exact table; it does not load weights or
run the model. The diagnostic environment requirements are documented in
`analysis/checkpoint_diagnostics/requirements.txt`.

Generate the two presentation figures using only saved repository JSONs:

```bash
python figures/plot_manuscript_evidence.py
```

The plotter needs NumPy and Matplotlib. It records exact plotted values and input
hashes in `figures/manuscript_evidence_data.json`. The probe plot uses only
eight-pass any-path models, and its caption distinguishes paired from unpaired
evaluation samples. The training plot shows aggregate validation scores, not
distance-8-only accuracy; dotted lines are exact D8 unlock steps.

The underlying caches and training histories remain in the original archives.
These summaries, the plotting script and the revised manuscript postdate the
immutable v0.4.0 snapshot. No new Zenodo version is implied by their addition to
the current repository.
