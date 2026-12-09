# Reproduction guide

## 1. Inspect archived results without training

From the repository root:

```bash
python scripts/verify_results.py
```

The script checks JSON validity and principal exact counts. `results/<run>/results.json` contains the per-distance scores and settings; `history.json` contains validation and curriculum history. See `MANIFEST_runs.csv` for the original code-version mapping. Some historical hardware/session details were not logged; blank or uncertain manifest entries are not fabricated.

## 2. Download and check models

See [CHECKPOINTS.md](CHECKPOINTS.md). Download the model you need, then run:

```bash
python scripts/verify_checkpoints.py checkpoints
```

This verifies only files present in the supplied directory against `checkpoints_manifest.json`; absent models are reported as not downloaded, rather than corruption. To reconstruct the original archive layout, place ordinary `<run>_best.pt` files under `checkpoints/`, as the original manifest specifies.

## 3. Check the cube implementation

```bash
python -m pip install -r requirements.txt
python scripts/check_core.py
```

The wrapper creates/loads `generated/distance_table.npz` using a bounded-memory exact enumeration and BFS, checks the published distance counts, and executes the original v11 `test_cube2.py` against that table. It tests move orders, rotations, midpoint labels, brute-force midpoint enumeration, illegal-state rejection, and per-pass label paths. It does not train a model. The stored table is about 120 MB; building it requires more working RAM and can take minutes. No precomputed private cache is required.

The original unmodified table builder can instead be tested directly:

```bash
cd code/cube2mid_v11
python test_cube2.py
```

That builder expands whole BFS frontiers and has a substantially larger peak RAM requirement. A `--quick` training run still constructs the complete table. Insufficient RAM during a quick test is not evidence about model learning.

## 4. Evaluate a saved checkpoint without training

From the repository root:

```bash
python scripts/evaluate_checkpoint.py checkpoints/frontier8_xwide_anypath_seed0_best.pt --distance 8 --batch-size 64 --output generated/xwide_d8.json
```

The helper regenerates the original shared held-out-displacement sample by generating the complete fixed evaluation-set sequence with seed 12345 before selecting the requested distance. It restores the checkpoint's output-initialization and label/waypoint convention. It explicitly reports legal counts, true midpoint counts, and waypoint counts, so waypoint accuracy is not confused with midpoint accuracy. It uses the bounded-memory table helper and never calls training.

On a small GPU, reduce inference batch size. fp16, GPU, and batch changes can alter a few predictions; the archived 1024 D8 count is 1,538/1,821 and a different-GPU audit obtained 1,537/1,821. The helper does not claim bitwise equivalence across devices. CPU inference is possible but slower.

Other original analysis entry points:

```bash
cd code/cube2mid_v11
python analyze_checkpoint.py --ckpt ../../checkpoints/frontier8_anypath_seed0_best.pt --out ../../generated/probe --what probe
```

The archived `analysis/` scripts include historical one-off analyses. Their evidence JSONs are included. Private workspace paths in the selected scripts were converted to repository-relative paths, but some scripts still have historical layout assumptions or fixed output names. Inspect those paths and use a working copy if rerunning: an archival script may overwrite its own archived output. Their original table builders also retain the higher RAM requirement. They are not all portable one-command pipelines.

## 5. Train a principal run

Training consumes substantial compute; these commands are not part of the lightweight verification.

```bash
cd code/cube2mid_v11
python run_experiment.py --preset frontier8_anypath --seed 0 --base ../../generated/training
```

Use a new output directory for new experiments. Choose the original version in the manifest when strict provenance is needed. Default training is 60,000 optimizer updates for the main presets. Checkpoints are selected by in-distribution validation; held-out test scores must not be used to select a seed. Resumption restores model/optimizer/curriculum state, but historically reseeds the data stream and resets the mixed-precision scaler; it is not a bit-exact replay.

For E1/E2, see [docs/FOLLOWUP_EXPERIMENTS.md](docs/FOLLOWUP_EXPERIMENTS.md). Cloud account orchestration, notification hooks, and the author's operational scripts are intentionally outside this release; run the ordinary Python command in your own compute environment.

## 6. Notebook and paper provenance

The notebook collection contains five top-level historical notebooks and three additional source revisions recovered from the code archives. The initial four-loose-file inventory was incomplete. Notebooks do not implement all later presets and should not be used as substitutes for the current code versions. Their metadata/outputs were cleared; cleanup and source hashes are documented in `docs/NOTEBOOK_CLEANUP.json` and `docs/NOTEBOOK_ARCHIVE_PROVENANCE.json`. Scientific training logic was retained. Follow `START_HERE.md` and the tracker-linked experiment pages to identify the relevant version.

The v4.5 scientific manuscript is retained, with an availability-only update replacing the named version's pending GitHub placeholder with the real repository/model-release information. Experimental outcomes and numerical claims were not changed. The source uses `PREPRINT` to include public links; without it, the anonymous build withholds identifying links. A local anonymous PDF is prepared separately and is not published in this identifying repository. No Zenodo DOI is claimed. Historical private chat transcripts and earlier draft PDFs are not included.
