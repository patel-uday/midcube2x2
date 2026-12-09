# Trained checkpoints

**Zenodo archive:** [10.5281/zenodo.25026270](https://doi.org/10.5281/zenodo.25026270) contains all 36 original checkpoints as individual downloads, with SHA-256 hashes, provenance and CC BY 4.0 license. This archive excludes E1/E2; later checkpoints can be added through a new Zenodo version.

Stable link to the latest checkpoint version: [all versions](https://doi.org/10.5281/zenodo.25025578). Each published version also has its own DOI.

Checkpoint binaries are published as assets of the [v0.2.2 checkpoint snapshot](https://github.com/patel-uday/midcube2x2/releases/tag/v0.2.2), rather than in Git history. `checkpoints_manifest.json` lists sizes, SHA-256 checksums, original relative locations, and direct download links.

All 36 original `.pt` assets are published, not draft-only. The current manifest uses v0.2.2 filenames. The historical v0.1.0 release is retained unchanged, so previously shared download URLs still work. The original result/checkpoint artifacts are now [CC BY 4.0](LICENSE-RESULTS-CHECKPOINTS.md), as approved by the author, while the software is MIT-licensed. No model bytes or hashes were changed by licensing or metadata updates.

The ordinary paper runs use `<run>_best.pt`. The 1024 and waypoint final checkpoints are also included for their documented best/final comparisons. Early notebook/control/memorisation checkpoints use the author-supplied descriptive names; original source paths remain in the manifest for provenance. The intermediate width-512 handoff checkpoint is omitted because it is not a final reported model.

Download only the files you need. For example:

```bash
gh release download v0.2.2 --repo patel-uday/midcube2x2 --pattern frontier8_xwide_anypath_seed0_best.pt --dir checkpoints
```

`SHA256SUMS.txt` uses exactly the current 36 filenames. Run `python scripts/verify_artifact_naming.py --zenodo` to check the public archive metadata.

Use `python scripts/verify_checkpoints.py checkpoints` to check downloaded assets. These are PyTorch research checkpoints, including training metadata and usually optimizer state; load only trusted checkpoint files. Metadata was inspected without executing pickle payloads during release preparation. Existing checkpoint bytes have not been rewritten.

E1 (second width-1024 seed) and E2 (fixed-schedule width-512 intervention) results are not included in this initial snapshot. Their configurations are provided; do not interpret absence as failure or as a completed experiment.
