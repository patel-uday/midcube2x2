# Checkpoint-release verification

Checked on 9 December 2026 using the GitHub API and an anonymous checkpoint download:

- `v0.1.0` is a **published, non-draft release** containing **36 `.pt` files**.
- All 36 checkpoint sizes and GitHub-provided SHA-256 digests matched the local original files and `checkpoints_manifest.json`.
- An anonymous download of a checkpoint succeeded and matched its expected SHA-256.
- `v0.2.0` is a separate published source/catalog correction release. Its lack of checkpoint assets is intentional; model URLs continue to point to v0.1.0.
- `v0.2.1` contains licensing/metadata/availability updates. It does not introduce new experimental outcomes or change the model bytes.

Links: [all releases](https://github.com/patel-uday/midcube2x2/releases), [model assets](https://github.com/patel-uday/midcube2x2/releases/tag/v0.1.0), [manifest](../checkpoints_manifest.json).

Some page summaries omit release details. Use the actual release/API and a checksum rather than inferring a broken download from the absence of sidebar text.

The author-approved CC BY 4.0 notice applies to the original model assets; the license notice may appear alongside the 36 model files without changing the model count. The original hashes are preserved.

## Current filenames (v0.2.2)

The current v0.2.2 release contains the same 36 model artifacts, with nine author-supplied descriptive filenames. All 36 server SHA-256 digests and sizes were checked against the originals. The current manifest and experiment catalog link to v0.2.2. Historical v0.1.0 downloads remain unchanged and available.

## Naming audit and v4.5 availability links

The current Zenodo version 1.1.0 checksum file was downloaded and compared with
all 36 model names and hashes. It matches exactly. Its manifest no longer includes
obsolete compatibility-name fields. All five current Zenodo support files and
the current repository text files were checked for obsolete flattened download
filenames. Historical run-directory paths remain factual provenance.

The original Zenodo version 1.0.0 preserves its original filenames and matching
checksum file. Use the current archive or stable all-versions link for downloads.
The current v4.5 PDF/source in this repository link to the stable archive DOI,
checkpoint version 1.1.0 and GitHub model release v0.2.2. Previous manuscript and
source snapshots are historical, not current download instructions.

Run `python scripts/verify_artifact_naming.py --zenodo` to repeat the metadata checks.
