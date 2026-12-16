# midcube2x2 v4.10.1 diagnostic reproducibility package

This version is distributed with GitHub source release v0.4.0. It is not an
arXiv submission or a journal acceptance. It accompanies the revised named manuscript and includes no new trained
weights. Original training code and numerical cached arrays are preserved.

## Contents

- `analysis/checkpoint_diagnostics/`: actual scripts, fixed samples, cached model
  scores, results, plans and verification records, including sublayer ablations.
- `code/cube2mid_v12/`: unchanged released cube implementation and training code,
  supplied here as an import dependency, not a new training-code version.
- `data/cube_table.npz`: the exact 3,674,160-state BFS cache used for scoring.
- `data/shared_eval.npz`: the existing evaluation pool used for the initial subset.
- `figures/`: figure generators, source counts, new PDF and PNG plots.
- `CLAIMS_AND_FILES.md`: each new paper claim mapped to code and saved evidence.
- `PACKAGING_CHANGES.json`: path-only analysis-script edits and metadata redactions.
- `SHA256SUMS.txt`: checksums for the packaged files.

Scripts run against the packaged paths by default. For another repository/table or
your downloaded weights, set MIDCUBE_REPO, MIDCUBE_TABLE,
MIDCUBE_SHARED_EVAL or MIDCUBE_CHECKPOINT_DIR respectively. The code reads only
the six trusted author-generated checkpoints if inference is explicitly requested;
no checkpoint download or training is automatic.

## Verify saved results without training or neural inference

From this package root, after installing requirements:

```console
python analysis/checkpoint_diagnostics/verify_cached_results.py
python analysis/checkpoint_diagnostics/additional_inspections/summarize_causal_inspection.py
python analysis/checkpoint_diagnostics/additional_inspections/verify_D1_key_findings.py
python figures/make_revision_figures.py
```

The second verifier also writes a human-readable local report. Score arrays are
ordinary NumPy NPZ files. Float64 decoding is deterministic except score ties;
cached logits came from fp16 forward calls. The intervention screen/confirmation
used fp32, validated against the original forward implementation. Details and
sampling seeds are in the manuscript appendix. These diagnostics are exploratory,
not preregistered studies. The 256-pair confirmation is disjoint from screening
indices but shares the same displacement and trained checkpoint.

## Optional inference reproduction

Existing samples and scores suffice for manuscript verification. To regenerate
scores, obtain the six `_best.pt` files named in the paper from the existing
checkpoint dataset and set MIDCUBE_CHECKPOINT_DIR. Check their SHA-256 values
against checkpoints_manifest.json. Read the scripts before running them: some
write result files in their directory. For a fresh evaluation, use a copy of the
package or a separate output location; do not overwrite the archived caches.

```console
python analysis/checkpoint_diagnostics/checkpoint_diagnostics.py --validate-only
python analysis/checkpoint_diagnostics/checkpoint_diagnostics.py --fresh --n 512 --distances 7 8 9
```

Other fixed-sample scripts document their own seeds. CUDA is required by the
provided pass-3 intervention scripts; the verifier/decoder can run on CPU.
No model retraining command is needed for this supplement. Full bitwise replay
across GPU types or PyTorch versions is not guaranteed.

## Availability and licenses

Code, small results and samples are in GitHub source release v0.4.0:
https://github.com/patel-uday/midcube2x2/releases/tag/v0.4.0
This complete cached-logit/BFS package is a release asset, not a large Git commit.
No new trained weights are included; the existing 40-checkpoint dataset is unchanged.
The working manuscript is v4.10.1. This release does not imply arXiv submission
or journal acceptance. The anonymous submission files are not public assets.

Licenses follow the existing project choices: MIT code and CC BY 4.0 original
results/checkpoints. The paper license is unchanged. Third-party LaTeX styles
retain their original notices in the manuscript source package.
