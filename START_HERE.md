# Start here

This repository contains a sequence of experiments, not one notebook per run. The early experiments used Colab notebooks; most later training used named Python presets, and many tracker rows record analyses or writing rather than new models.

## Find what was done

1. Open the [completed experiment/activity index](experiments/COMPLETED.md).
2. Choose an experiment by its original tracker ID and question.
3. Its page links to the notebook or code version, archived numerical results, analyses, and trained-model download where available.

The [full catalog](experiments/README.md) preserves all 85 tracker entries. The 68 checked entries are not 68 independently trained models. Checkboxes describe reported completion; the catalog separately explains which artifacts are public, related rather than identical, private working notes, or missing.

## Find a particular scientific question

- **Does larger width move the boundary?** [First 512 run, T015](experiments/entries/T015.md), [second 512 run, T061](experiments/entries/T061.md), [1024 seed 0, T067](experiments/entries/T067.md), [1024 seed 1, T076](experiments/entries/T076.md), [512 schedule replay, T081](experiments/entries/T081.md).
- **Do more passes help?** [Five-pass comparison, T016](experiments/entries/T016.md), [12 passes, T031](experiments/entries/T031.md).
- **Does supervision or the loss matter?** [Last-pass-only supervision, T022](experiments/entries/T022.md), [any-path labels, T034](experiments/entries/T034.md), [no distance loss, T058](experiments/entries/T058.md).
- **Is the answer's position relative to A important?** [Ceiling labels, T057](experiments/entries/T057.md), [replication, T065](experiments/entries/T065.md), [blank start, T066](experiments/entries/T066.md), [waypoints, T068](experiments/entries/T068.md).
- **What is represented internally?** [Probes, T013](experiments/entries/T013.md), [activation patching, T048](experiments/entries/T048.md), [matched intervention controls, T063](experiments/entries/T063.md).
- **What happens on other puzzles?** [Adjacent swaps, T005](experiments/entries/T005.md), [direct pancake, T021](experiments/entries/T021.md), [looped pancake, T041](experiments/entries/T041.md).

## Understand the code history

See [the version guide](code/README.md), [notebook guide](notebooks/README.md), and [archive provenance](docs/CODE_ARCHIVE_INDEX.json). Historical names such as `frontier8_anypath` are preserved: the number is recurrent passes, not the measured frontier.

## Run or verify something

Use [REPRODUCE.md](REPRODUCE.md) and [CHECKPOINTS.md](CHECKPOINTS.md). The [original per-run manifest](MANIFEST_runs.csv) and [model-download manifest](checkpoints_manifest.json) retain the connection to the archived files.

## Remaining work versus old ideas

**[frontier8_xwide_anypath_seed1 and frontier8_wide_anypath_sched1024_seed0 are complete](experiments/FOLLOWUPS.md).** Their results, analyses, histories and four new checkpoints are included. No training follow-ups remain for this paper. Manuscript revisions can continue. Other unchecked tracker entries are [historical, abandoned, superseded or not pursued](experiments/NOT_PURSUED.md).

Historical tracker interpretations can differ from the [previously published working draft, pending revision](paper/midcube2x2_paper_v4.5.pdf). Read the exact result JSONs and the [availability notes](experiments/ARTIFACT_GAPS.md), rather than treating old notes as established current claims.
