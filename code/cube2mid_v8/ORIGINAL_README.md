> Historical version documentation. See the root README and code/KNOWN_ISSUES.md for current claim scope and corrections. Account setup examples require your own credentials.

# midcube2x2: learning exact geodesic midpoints on the 2×2×2 Rubik's Cube

A Transformer reads two legal 2×2×2 states as 24-character sticker strings and outputs the
sticker string of a state **C** with `d(A,C) + d(C,B) = d(A,B)` and `|d(A,C) − d(C,B)| ≤ 1`
(half-turn metric). No moves are predicted and no search is used at inference.
Every label and every prediction is checked exactly against a complete distance table.

## Files

| File | What it does |
| --- | --- |
| `cube2.py` | Cube model (moves derived from 3-D rotations), BFS distance table for all 3,674,160 states, exact midpoint labels and verifier, all-midpoint enumeration, orientation normalisation |
| `midpoint_data.py` | On-the-fly sampling with hash-bucket splits: iid, held-out displacements `A⁻¹B`, held-out states; natural and distance-balanced test sets |
| `midpoint_model.py` | From-scratch Transformer (~4.8M params), training with checkpoints/resume, exact evaluation with Clopper–Pearson intervals, exhaustive A = solved slice, Hugging Face export |
| `test_cube2.py` | Correctness tests (published distance distribution, move orders, rotations, labels vs brute force, illegal-state rejection) |
| `midcube2x2_run2_colab.ipynb` | Current experiment notebook (presets: `looped_deep`, `gated`, `looped`, `baseline`); writes the modules itself and saves all results to Drive |
| `midcube2x2_run3_colab.ipynb` | Run 3 notebook: more passes and a patient curriculum (presets `frontier8`, `frontier8_wide`, `frontier5`, `frontier8_small`), built-in speed test, legal-output projection; `build_run3_notebook.py` regenerates it |
| `run_experiment.py`, `watchdog.sh`, `SETUP_VPS.md` | Run any preset without a notebook: from a Linux server through the Colab CLI, unattended, with phone/Slack progress messages and automatic restart/resume. Presets: `frontier8`, `frontier5`, `frontier8_wide`, `frontier8_small`, and `long_d8` (focused distance-8 training starting from run 3a's model) |
| `analyze_checkpoint.py` | Free CPU analyses of a trained model: linear distance probe after every pass, and sticker errors against the nearest valid midpoint |
| `cube2_midpoint_colab.ipynb` | Run 1 notebook (kept for reproducibility) |
| `build_notebook.py` | Regenerates the run 2 notebook from the module sources |
| `experiments.py`, `midcube2x2_explain_colab.ipynb` | Explanation experiments: sticker-error analysis, distance-only prediction, distance-7 memorisation, permutation control puzzle (`build_explain_notebook.py` regenerates the notebook) |

## Quick start

```bash
pip install -r requirements.txt
python test_cube2.py      # builds the table (~10 s) and runs all checks
```

Open `cube2_midpoint_colab.ipynb` in Colab with a T4 GPU. Set `QUICK = True` for a smoke test.

## Conventions

* Colours are named after their solved face: the solved cube is `UUUURRRRFFFFDDDDLLLLBBBB`.
  Facelet order is documented at the top of `cube2.py`.
* The DBL corner is kept fixed and only U, R, F are turned (9 HTM moves); inputs in any
  whole-cube orientation are rotated into this frame first.
* Distances: `d(A,B) = dist(A⁻¹B)`, using one table from the solved state.
  Distribution (0–11): 1, 9, 54, 321, 1847, 9992, 50136, 227536, 870072, 1887748, 623800, 2644.

## What the numbers mean

Test accuracy is reported per split and per distance as the fraction of predictions that are
legal, exact midpoints, with 95% confidence intervals. These are estimates on samples, except
the exhaustive slice (all 3,674,160 pairs with A = solved). A claim of 100% on the full task
would require checking all ≈1.35×10¹³ ordered pairs or a provably left-equivariant model.
