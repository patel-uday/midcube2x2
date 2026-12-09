# Historical Colab notebooks

All four supplied notebooks were inspected before this public copy was prepared. Their corresponding Downloads copies have identical cell source, so they are not separate scientific notebook versions. None of the four supplied notebooks contained saved cell outputs. Public copies nevertheless explicitly clear outputs/execution counts and remove Colab identifiers and other nonessential metadata.

| Notebook | Role |
|---|---|
| `cube2_midpoint_colab.ipynb` | Early direct-model baseline |
| `midcube2x2_run2_colab.ipynb` | Early gated/looped model, including the 5-pass experiment |
| `midcube2x2_explain_colab.ipynb` | Early explanation/control experiments |
| `midcube2x2_explain_colab(2ndversion).ipynb` | Expanded explanation experiments; retained as a distinct historical version |

The notebooks write their own Python modules into their runtime. Use a separate working directory/runtime from the packaged code. Standard `/content/drive/MyDrive/...` locations are example Colab storage paths, not embedded access to the author's Drive. Google Drive mounting requires the user's own authorization. Export/upload examples are optional; no credentials are bundled.

Early prose about a D6/D7 boundary is contextualized by a historical banner. A stale claim that the paper used three seeds per setting was removed; consult the actual run manifest. The obsolete GitHub-publishing utility in the first notebook was removed; it was not part of training or scoring. Original notebook hashes and cell-level cleanup notes are in `docs/NOTEBOOK_CLEANUP.json`.

Full training and complete BFS construction were not rerun as part of public notebook preparation. Syntax/format checks do not certify GPU memory sufficiency or reproduce historical training.
