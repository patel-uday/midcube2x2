# Current artifact release

The v0.3.0 update adds the four completed frontier8_xwide_anypath_seed1/frontier8_wide_anypath_sched1024_seed0 checkpoint artifacts plus their
results, histories, analyses and updated figures. The previously published paper files are unchanged.
The current checkpoint manifest contains 40 files: 36 unchanged v0.2.2 assets and
four new v0.3.0 assets. The new checkpoint archive is Zenodo version 1.2.0,
[10.5281/zenodo.25300387](https://doi.org/10.5281/zenodo.25300387). No checkpoint binary was rewritten during packaging.

All canonical model names, byte counts and SHA-256 values are recorded in
`checkpoints_manifest.json` and `SHA256SUMS.txt`. The publication workflow checks
GitHub asset digests, Zenodo file checksums and an anonymous download before completion.
Run `python scripts/verify_artifact_naming.py --zenodo` to repeat metadata checks.

## Historical snapshots

v0.1.0 is the original 36-model GitHub release; v0.2.2 publishes those same model
bytes with descriptive early-experiment filenames. Source/catalog releases
v0.2.0–v0.2.3 explain the earlier organization/licensing/paper-link updates.
The initial Zenodo versions 1.0.0 and 1.1.0 contain the preceding 36-model snapshot.
Those versions remain historical rather than being silently rewritten to include
results that did not exist at their release time.

The stable checkpoint DOI https://doi.org/10.5281/zenodo.25025578 follows the latest
dataset version. The separate GitHub-integrated Zenodo record archives source ZIPs.
Neither artifact DOI is a DOI for the paper.

Source patch v0.3.1 restores the original v12 training module byte-for-byte, adds the author-supplied single-move diagnostic transcript and distinguishes parsing success from exact legality in the standalone diagnostic script. Checkpoint downloads remain in v0.2.2/v0.3.0 and Zenodo dataset version 1.2.0; no checkpoint binary or manuscript file is changed by this patch.
