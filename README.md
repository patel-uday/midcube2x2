# Geodesic Midpoints Without Search

Research code and archived results for **Width-Dependent Frontiers of Looped Transformers on the 2Ãƒâ€”2Ãƒâ€”2 Rubik's Cube**, by Uday Kiranbhai Patel, an undergraduate student at Arizona State University.

**Independent research:** The author conducted this work independently and paid for the compute. ASU is listed as the author's student affiliation; it did not fund or sponsor this project, and this repository does not represent an official ASU publication or endorsement.

**Find the work:** [Start here](START_HERE.md) Ã‚Â· [Completed experiments and activities](experiments/COMPLETED.md) Ã‚Â· [All tracker entries](experiments/README.md) Ã‚Â· [Code-version guide](code/README.md) Ã‚Â· [Notebook history](notebooks/README.md)

The repository is organized around the author's experiment tracker. Each entry links its question to the retained code/notebook, results, analyses, and model downloads. **frontier8_xwide_anypath_seed1 and frontier8_wide_anypath_sched1024_seed0 are complete, and their results and artifacts are included. No training follow-ups remain for this paper.** Other unchecked ideas are historical or not pursued, not a future-work checklist.

Given two cube positions A and B, a model predicts a position C halfway along a shortest path. It outputs stickers directly, without explicit search at inference. Labels and predictions are verified with the exact distance table over all 3,674,160 reduced cube states.

**Status:** manuscript v4.10.3 and saved-checkpoint diagnostic source release v0.4.0. Original training results and all 40 checkpoint weights are unchanged. This is a working paper, not an arXiv submission or journal acceptance.

## Main observation

On the shared held-out-displacement distance-8 sample, both ordinary width-512 runs score 0/1,821. The two width-1024 runs score 1,538/1,821 (84.5%) and 1,336/1,821 (73.4%). A width-512 run replaying the first width-1024 run's full unlock schedule scores 38/1,821 (2.1%): above zero, but still below the paper's 5% wall threshold. The wider-run result repeats across two runs; this timing control does not reproduce it at width 512. Compute and other optimization differences remain, so these runs do not isolate a pure width effect or establish a scaling law. Test-sample uncertainty is distinct from training-run variation. Full per-distance results, including the second 1024 run's D1 weakness, are linked in [the completion summary](docs/width_replication_and_schedule_replay.md).

![Valid midpoints by distance and width](figures/fig1_accuracy_by_distance_width.png)

The task uses an exact answer key, not an exact neural solver for every input pair. Held-out positions are excluded as **input endpoints**, but may appear as supervised targets. Search is used to construct the exact training labels; only model inference is search-free.

## Start here

```bash
git clone https://github.com/patel-uday/midcube2x2.git
cd midcube2x2
python scripts/verify_results.py
```

That check reads archived JSON files and verifies the principal counts without installing ML libraries, loading models, using a GPU, or starting training.

To check the experiment catalog, its completion flags and its file links, also run `python scripts/verify_catalog.py`. Run `python scripts/verify_artifact_naming.py --zenodo` to compare every current checkpoint filename and checksum entry with the public archive. Source tracker IDs use the prefix `T` in the catalog (for example T067); this distinguishes them from the follow-up names frontier8_xwide_anypath_seed1 and frontier8_wide_anypath_sched1024_seed0.

For execution, install the requirements in a Python 3.10+ environment. The release was locally checked with Python 3.12; the earlier checkpoint audit used PyTorch 2.5.1+cu121. The requirements are not a reconstruction of every historical cloud environment.

```bash
python -m pip install -r requirements.txt
```

See [REPRODUCE.md](REPRODUCE.md) for tests, checkpoint evaluation, and training. Building the full distance table is memory-intensive even with a training quick-test flag. A bounded-memory table utility is provided separately; it does not alter the archived training implementation.

## Repository layout

| Location | Contents |
|---|---|
| `code/cube2mid_v11/` | Main completed-paper training and evaluation presets |
| `code/cube2mid_v12/` | v11 plus the completed fixed-unlock-schedule intervention for frontier8_wide_anypath_sched1024_seed0 |
| `code/README.md` | Version-by-version history and expanded source from the code archives |
| `code/cube2mid_v2/` Ã¢â‚¬Â¦ `v10/` | Earlier research modules, notebook builders and historical support files |
| `notebooks/` | Five top-level historical notebooks, plus three additional archived source revisions; outputs and nonessential runtime metadata removed |
| `experiments/` | All 85 tracker entries, separated by completion/activity type, with linked evidence and models |
| `results/` | Archived results, curriculum histories, and compact per-pair arrays |
| `results/legacy/` | Early notebook and explanation-experiment results |
| `analysis/` | Scientific analysis scripts and archived JSON/NPZ outputs |
| `figures/` | Figure assets and the original figure-data summary |
| `paper/` | Current v4.10.1 named manuscript/source; older snapshots preserved |
| `MANIFEST_runs.csv` | Original per-run settings, provenance, and checkpoint hashes |
| `checkpoints_manifest.json` | Download links, sizes, and SHA-256 checksums for checkpoint release assets |
| `docs/` | Notebook cleanup notes, public-release scope, and follow-up protocol |

Large checkpoints are **release assets**, not files in the Git clone. See [CHECKPOINTS.md](CHECKPOINTS.md). The public checkpoint manifest includes the completed paper models and available early experiment models. Private operational metadata, credentials, raw session logs, duplicated caches, and assistant conversations are excluded. Generic historical source wrappers and setup documents are retained with private paths and example webhook URLs generalized.

The complete current manifest contains 40 checkpoints: the 36 existing models in v0.2.2 plus four frontier8_xwide_anypath_seed1/frontier8_wide_anypath_sched1024_seed0 best/last artifacts in v0.3.0. The early experiment models use the descriptive filenames established in v0.2.2. The model bytes and hashes are unchanged. Historical v0.1.0 GitHub downloads and Zenodo version 1.0.0 remain available, so existing links still work. The checkpoint verifier accepts either the current names or their original names.

The initial snapshot inspected only the four loose notebook files and missed archive-contained revisions, including run 3. The corrective archive audit recovered all eight distinct notebook source versions found in the specified release folder. See [archive provenance](docs/NOTEBOOK_ARCHIVE_PROVENANCE.json) and [artifact availability notes](experiments/ARTIFACT_GAPS.md); this is a bounded inventory of the supplied files, not a claim that every historical cloud workspace still exists.

## Naming and interpretation

The `frontier` prefix is a historical preset name. In `frontier8_anypath`, **8 denotes recurrent passes**, not a measured distance boundary. Keep these identifiers when matching results to checkpoints. The paper separately defines wall W as the first tested distance below 5% validity and frontier F as the last with at least 50% validity. These are model-specific, threshold-dependent summaries.

Read [code/KNOWN_ISSUES.md](code/KNOWN_ISSUES.md) before interpreting results. In particular, the historical sampler does not produce its nominal 50/50 final mixture. Its behavior is intentionally preserved for reproducibility. The archived research modules may retain old explanatory comments; the current documentation and paper qualify the claims.

## Citation and licensing

Author-owned code/software documentation is [MIT-licensed](LICENSE). Original results and checkpoints are [CC BY 4.0](LICENSE-RESULTS-CHECKPOINTS.md). The paper's licensing status is unchanged, and third-party LaTeX styles retain their notices; see [LICENSING.md](LICENSING.md) for scope.

Citation metadata is in [CITATION.cff](CITATION.cff). There is no arXiv identifier yet. The [checkpoint archive DOI](https://doi.org/10.5281/zenodo.25300387) identifies the model artifacts, not the paper or the complete source repository. See [artifact hosting and archival guidance](docs/ARTIFACT_HOSTING.md) for the GitHub/Zenodo/Hugging Face plan and [release verification](docs/RELEASE_VERIFICATION.md) for the model download checks.

The author's AI-assistance disclosure is in the working draft. Public-release checks are documented in [docs/PUBLIC_RELEASE.md](docs/PUBLIC_RELEASE.md); they are not an independent human peer review.


## Current manuscript and diagnostic evidence

- [Working paper v4.10.3](paper/midcube2x2_paper_v4.10.3.pdf)
- [Editable source](paper/source_v4.10.3.zip) and [arXiv source](paper/arxiv_source_v4.10.3.zip)
- [Methods and claim-to-file index](analysis/checkpoint_diagnostics/CLAIMS_AND_FILES.md)
- [Full diagnostic cache/BFS supplement](https://github.com/patel-uday/midcube2x2/releases/download/v0.4.0/diagnostic_supplement_v4.10.1.zip)
- [Release v0.4.0](https://github.com/patel-uday/midcube2x2/releases/tag/v0.4.0)
- [Completed analysis tracker](experiments/checkpoint_analysis_tracker.json) and [research-log entry](research_log/checkpoint_diagnostics_2026-12-16.md)

The supplement includes cached scores, fixed samples, per-pair predictions,
decoder validation, copy-A controls, Hamming/MAP overlap and individual rescue
geometry. It is a release asset because the full caches/BFS data do not belong
in Git history. It contains no new trained weights. External constrained decoding
is separated from direct search-free network accuracy throughout the paper.


The [Zenodo v0.4.0 source archive](https://doi.org/10.5281/zenodo.25307596)
preserves the repository snapshot. It contains the named manuscript, code and
small results. The large cached-logit/BFS supplement is the separately checksummed
GitHub release asset linked above; it is not inside the Zenodo source ZIP. The
existing checkpoint dataset and its DOI are separate and unchanged.


Manuscript text patch v4.10.2 shortens AI disclosure to a first-page footnote,
corrects the follow-up wording and references, and moves the probe plot to
Appendix F. The numerical results and diagnostic supplement remain exactly those
of source/data release v0.4.0. That immutable release retains its original paper
snapshot; the links above point to the current manuscript text.


Manuscript text patch v4.10.3 corrects cross-references and places a short AI assistance disclosure at the end. Scientific results and release v0.4.0 remain unchanged. Prepared for submission; not submitted.
