# Historical Colab notebooks

The corrected inventory contains **eight distinct notebook source versions**: five top-level notebook files and three additional revisions recovered from the code archives. The first publication inspected only the four loose files and missed archive-contained notebooks, including run 3. That inventory was incomplete and has been corrected. Corresponding loose Downloads copies have identical cell source to the original four loose files. All eight retained source versions were format/syntax checked; public copies explicitly clear outputs, execution counts, Colab identifiers and other nonessential metadata.

| Notebook | Role |
|---|---|
| `cube2_midpoint_colab.ipynb` | Early direct-model baseline |
| `midcube2x2_run2_colab.ipynb` | Early gated/looped model, including the 5-pass experiment |
| `midcube2x2_run3_colab.ipynb` | Recovered run-3 notebook: patient curriculum, 5/8-pass presets, widths 128/256/512, speed test and projection |
| `midcube2x2_explain_colab.ipynb` | Early explanation/control experiments |
| `midcube2x2_explain_colab(2ndversion).ipynb` | Expanded explanation experiments; retained as a distinct historical version |
| `archived_revisions/from_v2/` | Distinct archive revisions of run 1, run 2 and the explanation notebook; retained without replacing the loose-file versions |

See [NOTEBOOK_ARCHIVE_PROVENANCE.json](../docs/NOTEBOOK_ARCHIVE_PROVENANCE.json) for all eight source hashes and archive locations. The [experiment index](../experiments/README.md) explains which notebook/preset relates to each recorded activity. Many later experiments used Python presets rather than additional `.ipynb` files.

The notebooks write their own Python modules into their runtime. Use a separate working directory/runtime from the packaged code. Standard `/content/drive/MyDrive/...` locations are example Colab storage paths, not embedded access to the author's Drive. Google Drive mounting requires the user's own authorization. Export/upload examples are optional; no credentials are bundled.

Early prose about a D6/D7 boundary is contextualized by a historical banner. A stale claim that the paper used three seeds per setting was removed; consult the actual run manifest. The obsolete GitHub-publishing utility in the first notebook was removed; it was not part of training or scoring. Original notebook hashes and cell-level cleanup notes are in `docs/NOTEBOOK_CLEANUP.json`.

Full training and complete BFS construction were not rerun as part of public notebook preparation. Syntax/format checks do not certify GPU memory sufficiency or reproduce historical training.
