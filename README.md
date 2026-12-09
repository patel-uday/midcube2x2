# Geodesic Midpoints Without Search

Research code and archived results for **Width-Dependent Frontiers of Looped Transformers on the 2×2×2 Rubik's Cube**, by Uday Kiranbhai Patel, an undergraduate student at Arizona State University.

**Independent research:** The author conducted this work independently and paid for the compute. ASU is listed as the author's student affiliation; it did not fund or sponsor this project, and this repository does not represent an official ASU publication or endorsement.

**Find the work:** [Start here](START_HERE.md) · [Completed experiments and activities](experiments/COMPLETED.md) · [All tracker entries](experiments/README.md) · [Code-version guide](code/README.md) · [Notebook history](notebooks/README.md)

The repository is organized around the author's experiment tracker. Each entry links its question to the retained code/notebook, results, analyses, and model downloads. **Only E1 and E2 remain as experimental follow-ups for this paper.** Other unchecked ideas are historical or not pursued, not a future-work checklist.

Given two cube positions A and B, a model predicts a position C halfway along a shortest path. It outputs stickers directly, without explicit search at inference. Labels and predictions are verified with the exact distance table over all 3,674,160 reduced cube states.

**Status:** public research snapshot accompanying the [v4.5 working draft](paper/midcube2x2_paper_v4.5.pdf). This is not a peer-reviewed publication or an arXiv acceptance. The second width-1024 seed (E1) and width-512 curriculum replay (E2) are follow-up experiments; no outcomes from them are included here. The named draft's availability paragraph links to this repository and its model release. The current 36-checkpoint snapshot is archived on [Zenodo](https://doi.org/10.5281/zenodo.25026270); E1/E2 are not included in that archive.

## Main observation

On the shared held-out-displacement distance-8 sample, both ordinary width-512 runs score 0/1,821, while one width-1024 run scores 1,538/1,821 (84.5%). This demonstrates that the apparent smaller-model plateau is not an absolute task or architecture limit. The larger run also received earlier curriculum exposure and more compute per update; these experiments do not isolate a minimum width or establish a universal scaling law. Test-sample uncertainty is distinct from variation across training runs.

![Valid midpoints by distance and width](figures/fig1_accuracy_by_distance_width.png)

The task uses an exact answer key, not an exact neural solver for every input pair. Held-out positions are excluded as **input endpoints**, but may appear as supervised targets. Search is used to construct the exact training labels; only model inference is search-free.

## Start here

```bash
git clone https://github.com/patel-uday/midcube2x2.git
cd midcube2x2
python scripts/verify_results.py
```

That check reads archived JSON files and verifies the principal counts without installing ML libraries, loading models, using a GPU, or starting training.

To check the experiment catalog, its completion flags and its file links, also run `python scripts/verify_catalog.py`. Run `python scripts/verify_artifact_naming.py --zenodo` to compare every current checkpoint filename and checksum entry with the public archive. Source tracker IDs use the prefix `T` in the catalog (for example T067); this distinguishes them from the follow-up names E1 and E2.

For execution, install the requirements in a Python 3.10+ environment. The release was locally checked with Python 3.12; the earlier checkpoint audit used PyTorch 2.5.1+cu121. The requirements are not a reconstruction of every historical cloud environment.

```bash
python -m pip install -r requirements.txt
```

See [REPRODUCE.md](REPRODUCE.md) for tests, checkpoint evaluation, and training. Building the full distance table is memory-intensive even with a training quick-test flag. A bounded-memory table utility is provided separately; it does not alter the archived training implementation.

## Repository layout

| Location | Contents |
|---|---|
| `code/cube2mid_v11/` | Main completed-paper training and evaluation presets |
| `code/cube2mid_v12/` | v11 plus the fixed-unlock-schedule intervention for E2 |
| `code/README.md` | Version-by-version history and expanded source from the code archives |
| `code/cube2mid_v2/` … `v10/` | Earlier research modules, notebook builders and historical support files |
| `notebooks/` | Five top-level historical notebooks, plus three additional archived source revisions; outputs and nonessential runtime metadata removed |
| `experiments/` | All 85 tracker entries, separated by completion/activity type, with linked evidence and models |
| `results/` | Archived results, curriculum histories, and compact per-pair arrays |
| `results/legacy/` | Early notebook and explanation-experiment results |
| `analysis/` | Scientific analysis scripts and archived JSON/NPZ outputs |
| `figures/` | Figure assets and the original figure-data summary |
| `paper/` | Named v4.5 draft, editable LaTeX, bibliography, and figure assets |
| `MANIFEST_runs.csv` | Original per-run settings, provenance, and checkpoint hashes |
| `checkpoints_manifest.json` | Download links, sizes, and SHA-256 checksums for checkpoint release assets |
| `docs/` | Notebook cleanup notes, public-release scope, and follow-up protocol |

Large checkpoints are **release assets**, not files in the Git clone. See [CHECKPOINTS.md](CHECKPOINTS.md). The public checkpoint manifest includes the completed paper models and available early experiment models. Private operational metadata, credentials, raw session logs, duplicated caches, and assistant conversations are excluded. Generic historical source wrappers and setup documents are retained with private paths and example webhook URLs generalized.

The current v0.2.2 checkpoint snapshot uses nine descriptive names for early experiment models. The model bytes and hashes are unchanged. Historical v0.1.0 GitHub downloads and Zenodo version 1.0.0 remain available, so existing links still work. The checkpoint verifier accepts either the current names or their original names.

The initial snapshot inspected only the four loose notebook files and missed archive-contained revisions, including run 3. The corrective archive audit recovered all eight distinct notebook source versions found in the specified release folder. See [archive provenance](docs/NOTEBOOK_ARCHIVE_PROVENANCE.json) and [artifact availability notes](experiments/ARTIFACT_GAPS.md); this is a bounded inventory of the supplied files, not a claim that every historical cloud workspace still exists.

## Naming and interpretation

The `frontier` prefix is a historical preset name. In `frontier8_anypath`, **8 denotes recurrent passes**, not a measured distance boundary. Keep these identifiers when matching results to checkpoints. The paper separately defines wall W as the first tested distance below 5% validity and frontier F as the last with at least 50% validity. These are model-specific, threshold-dependent summaries.

Read [code/KNOWN_ISSUES.md](code/KNOWN_ISSUES.md) before interpreting results. In particular, the historical sampler does not produce its nominal 50/50 final mixture. Its behavior is intentionally preserved for reproducibility. The archived research modules may retain old explanatory comments; the current documentation and paper qualify the claims.

## Citation and licensing

Author-owned code/software documentation is [MIT-licensed](LICENSE). Original results and checkpoints are [CC BY 4.0](LICENSE-RESULTS-CHECKPOINTS.md). The paper's licensing status is unchanged, and third-party LaTeX styles retain their notices; see [LICENSING.md](LICENSING.md) for scope.

Citation metadata is in [CITATION.cff](CITATION.cff). There is no arXiv identifier yet. The [checkpoint archive DOI](https://doi.org/10.5281/zenodo.25026270) identifies the model artifacts, not the paper or the complete source repository. See [artifact hosting and archival guidance](docs/ARTIFACT_HOSTING.md) for the GitHub/Zenodo/Hugging Face plan and [release verification](docs/RELEASE_VERIFICATION.md) for the model download checks.

The author's AI-assistance disclosure is in the working draft. Public-release checks are documented in [docs/PUBLIC_RELEASE.md](docs/PUBLIC_RELEASE.md); they are not an independent human peer review.
