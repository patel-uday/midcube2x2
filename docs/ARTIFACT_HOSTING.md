# Where the paper's artifacts live

## Current public locations

- **GitHub:** source, notebook history, experiment catalog, results and analysis outputs.
- **GitHub v0.2.2 release:** 36 original `.pt` checkpoint assets using the current filenames, with direct URLs and SHA-256 hashes in `checkpoints_manifest.json`.
- **Zenodo:** [36-checkpoint archive](https://doi.org/10.5281/zenodo.25025579), version 1.0.0, published 9 December 2026 under CC BY 4.0. E1/E2 are not included. This DOI does not identify the paper or a complete source-code archive.
- **Hugging Face:** no mirror has been created by this repository update.

Source/documentation release numbers can differ from the model-asset release number. A model URL explicitly pointing to v0.1.0 remains correct when the latest source release is newer. The v0.1.0 assets remain available for compatibility. The current v0.2.2 manifest/catalog use nine cleaned filenames with byte-identical checkpoint content.

## Recommendation for this study

Keep GitHub as the active, readable research repository. The current checkpoints are already preserved in the Zenodo record above. After E1/E2 and the final manuscript updates, publish a new linked version of that checkpoint record and preserve a versioned source snapshot with its exact manifests. Use a Hugging Face mirror only if convenient model distribution/discovery becomes useful; it is not necessary to complete this paper.

One clear archival arrangement is:

1. A **software record** containing a source-code ZIP with its MIT license, provenance and reproduction instructions. Connect the GitHub repository through the Zenodo account's GitHub settings if using automatic release ingestion.
2. A linked **data/model-artifact record** containing the original checkpoint files, numerical results and manifests under CC BY 4.0. A single checkpoint ZIP plus its checksum manifest is easier to handle than dozens of uploads. The paper itself is not automatically relicensed as part of this package.

These are archival/bookkeeping steps, not additional experiments. Existing GitHub model downloads already make the current checkpoints accessible. Keep the checkpoint that underlies each reported run/seed and the final checkpoints used in explicit best/final comparisons. There is no need to publish every intermediate recovery checkpoint or duplicate export.

### Do not assume model assets were archived automatically

Enabling a GitHub integration and obtaining a source-release DOI does not by itself establish that your separate `.pt` release assets are present in the resulting archival record. Inspect the actual Zenodo file list and compare its manifest/checksums. Upload a dedicated model-artifact ZIP when needed. Do not claim that model weights are archived on Zenodo merely because the source repository received a DOI.

Zenodo's current standard record limit is 50 GB and 100 files, comfortably above the approximately 1.4 GB of current checkpoints. Zenodo recommends packaging 20+ files in an archive. See [manage files](https://help.zenodo.org/docs/deposit/manage-files/).

### DOI and citation bookkeeping

The software/archive DOI is not the paper DOI. Cite the appropriate object and version. Do not put a software DOI into metadata as if it identified the article. Zenodo permits reserving a DOI for a draft record; add it to manuscript/citation metadata only when its status and target are clear. See [new upload guidance](https://help.zenodo.org/docs/deposit/create-new-upload/).

To enable integration, link your account and enable the repository **in Zenodo**, then create a new GitHub release and inspect the resulting record: [enable a repository](https://help.zenodo.org/docs/vcs/enable-repository/) and [archive a release](https://help.zenodo.org/docs/vcs/archive-software/vcs-upload/). Existing releases should not be assumed to have been ingested retroactively. The author enabled the GitHub integration. The checkpoint record above was uploaded and published separately using the author-authorized API access; verify any automatically generated source archive independently.

## Hugging Face's role

Hugging Face supports custom PyTorch checkpoints, configuration files, model cards, versioning and discovery; Transformers `AutoModel` compatibility is not required just to host a custom model. See [uploading models](https://huggingface.co/docs/hub/en/models-uploading).

Hugging Face **also supports DOIs**, including new DOIs for later revisions; the recommendation of Zenodo here is about the study's combined archival organization, not exclusive DOI availability. See [Hugging Face DOI documentation](https://huggingface.co/docs/hub/en/doi).

For a later convenience mirror, include the architecture/config, inference example, exact run/seed identity, limitations and CC BY 4.0 license in a model card. A weights-only `state_dict` or safetensors export can reduce download size relative to a full optimizer checkpoint, but it is a derived export: retain the original checkpoint and record the new file's own hash. No conversion, new training or mirror upload was performed in this update.

## Public sharing before arXiv

arXiv submission is not a prerequisite to sharing research code or a working draft. For the intended TMLR venue, the official FAQ permits an already-online preprint, and its author guide allows preprints while requiring the submitted manuscript and supplements to remain anonymous. Do not link the identifying public repository from the anonymous submission; use an appropriately anonymous review artifact if sharing code during review.

TMLR's current author guide also states that its submissions are CC BY 4.0. The current project decision leaves the paper's license unchanged; choose/apply the required paper license when actually submitting, separately from the code/data licenses. No TMLR submission has been made here.

Sources: [TMLR FAQ](https://www.jmlr.org/tmlr/faq.html), [author guide](https://www.jmlr.org/tmlr/author-guide.html). Other venues can have different policies.
