# Trained checkpoints

**Current Zenodo checkpoint archive:** [10.5281/zenodo.25300387](https://doi.org/10.5281/zenodo.25300387), version 1.2.0,
contains **40 checkpoints**, including all four completed frontier8_xwide_anypath_seed1/frontier8_wide_anypath_sched1024_seed0 best/last artifacts.
The stable [all-versions link](https://doi.org/10.5281/zenodo.25025578) follows later versions.

GitHub model downloads are split by release: the 36 unchanged earlier models remain
in [v0.2.2](https://github.com/patel-uday/midcube2x2/releases/tag/v0.2.2), and the four
new frontier8_xwide_anypath_seed1/frontier8_wide_anypath_sched1024_seed0 models are in [v0.3.0](https://github.com/patel-uday/midcube2x2/releases/tag/v0.3.0).
`checkpoints_manifest.json` supplies the exact download URL, size and SHA-256 for
every file. `SHA256SUMS.txt` contains all 40 filenames. Binaries are release assets,
not files in Git history. Historical release links remain available.

| Experiment | New artifacts |
|---|---|
| frontier8_xwide_anypath_seed1: width 1024, seed 1 | `frontier8_xwide_anypath_seed1_best.pt`, `frontier8_xwide_anypath_seed1_last.pt` |
| frontier8_wide_anypath_sched1024_seed0: width 512, fixed schedule | `frontier8_wide_anypath_sched1024_seed0_best.pt`, `frontier8_wide_anypath_sched1024_seed0_last.pt` |

Example:

```bash
gh release download v0.3.0 --repo patel-uday/midcube2x2 --pattern frontier8_xwide_anypath_seed1_best.pt --dir checkpoints
python scripts/verify_checkpoints.py checkpoints
python scripts/verify_artifact_naming.py --zenodo
```

The original results/checkpoints are [CC BY 4.0](LICENSE-RESULTS-CHECKPOINTS.md).
Checkpoint bytes were not rewritten. Some .pt files include optimizer state;
load only trusted PyTorch checkpoint files. Best and last are retained as distinct
original artifacts even when their selected step is the same (60,000 for frontier8_xwide_anypath_seed1/frontier8_wide_anypath_sched1024_seed0).
Original source-directory paths are retained as provenance; early experiments use
the descriptive public filenames. The verifier also recognizes historical names.

Exact counts and scope: [frontier8_xwide_anypath_seed1/frontier8_wide_anypath_sched1024_seed0 completion](docs/width_replication_and_schedule_replay.md).
The paper files are unchanged while the author prepares the next manuscript revision.
Use the current artifact manifests and completion summary for the final-run results.
