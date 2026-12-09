"""Builds midcube2x2_explain_colab.ipynb.  python build_explain_notebook.py"""
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__)) + "/"
src = lambda n: open(ROOT + n).read()
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# midcube2x2 — explanation experiments: why exact midpoint learning stops at distance 6–7

Runs 1 and 2 learned exact 2×2×2 midpoints up to distance 5–6, then 0% from distance 7 — even on training displacements. These experiments test **why**. Pick one with `EXPERIMENT` in the first cell; each saves `results.json` and `summary.txt` to `MyDrive/midcube2x2/explain_<EXPERIMENT>/`.

| `EXPERIMENT` | Question | T4 time (estimate) |
| --- | --- | --- |
| `"sticker_errors"` | Are the far-distance answers near misses? (wrong stickers vs the *nearest* valid midpoint, against copy-A and random baselines) | ~10–20 min |
| `"distance_only"` | Does predicting just d(A,B) hit the same wall? | ~2–2.5 h |
| `"control_sn"` | Same kind of model on permutations of 10 (3.6M states, like the 2×2×2) with adjacent swaps, where distance = number of inversions: is there a wall? | ~1.5–2 h |
| `"memorize_d7"` | Fine-tune the run-2 model on distance-7 pairs from 1k / 10k / 100k / all displacements: can it even fit D = 7? | ~2.5–3 h |
| `"long_d7"` | Follow-up: 20,000 steps on all distance-7 displacements (25% replay of distances 0–6). Does distance-7 generalisation keep rising past 9%, and are shorter distances kept? | ~4.5 h |
| `"probe"` | Linear probes on run 2's hidden state after each of its 5 passes: where is d(A,B) still readable, and where does it vanish? | ~10 min |
| `"legal_projection"` | Snap run 2's outputs to the best-scoring *legal* cube (no retraining): does it repair near misses, and how many extra moves are the wrong answers? | ~10 min |

Recommended order: `sticker_errors` → `distance_only` → `control_sn` → `memorize_d7`.
`sticker_errors`, `memorize_d7`, `long_d7`, `probe` and `legal_projection` need run 2's checkpoint (`MyDrive/midcube2x2/looped_deep_seed0/checkpoints/best.pt`).
Runtime → Change runtime type → **T4 GPU**. After any restart or disconnect use **Run all** (it resumes).
""")

code(r"""
QUICK = False                 # True = tiny smoke test of the chosen experiment
EXPERIMENT = "long_d7"        # "sticker_errors" | "distance_only" | "control_sn" | "memorize_d7" | "long_d7" | "probe" | "legal_projection"
SAVE_TO_DRIVE = True
RUN2_CKPT = "/content/drive/MyDrive/midcube2x2/looped_deep_seed0/checkpoints/best.pt"

!pip -q install safetensors scipy
import os, sys, json, time, numpy as np, torch
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    BASE = "/content/drive/MyDrive/midcube2x2"
else:
    BASE = "/content/midcube2x2"
WORK = os.path.join(BASE, f"explain_{EXPERIMENT}" + ("_quick" if QUICK else ""))
CODE = "/content/midcube2x2_code"
os.makedirs(WORK, exist_ok=True); os.makedirs(CODE, exist_ok=True)
os.chdir(CODE); sys.path.insert(0, CODE)
if EXPERIMENT in ("sticker_errors", "memorize_d7", "long_d7", "probe", "legal_projection"):
    assert os.path.exists(RUN2_CKPT), f"run 2 checkpoint not found at {RUN2_CKPT} — check the path"
print("results go to:", WORK)
""")

md("## 1. Code")
for f in ("cube2.py", "midpoint_data.py", "midpoint_model.py", "experiments.py"):
    code(f"%%writefile {f}\n" + src(f))

md("## 2. Exact 2×2×2 distance table and test sets (identical to runs 1 and 2)")
code(r"""
import importlib, cube2, midpoint_data as md_, midpoint_model as mm, experiments as ex
for m in (cube2, md_, mm, ex): importlib.reload(m)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
table = cube2.DistanceTable(verbose=False); table.check()
sampler = md_.PairSampler(table)
eval_sets = md_.make_eval_sets(sampler, 2000 if QUICK else 20000, seed=12345) if EXPERIMENT != "control_sn" else None
print("table OK:", table.counts)
""")

md("## 3. Run the experiment (results saved to Drive when it finishes; training checkpoints saved as it goes)")
code(r"""
t0 = time.time()
RES = os.path.join(WORK, "results.json")
if EXPERIMENT == "sticker_errors":
    ck = torch.load(RUN2_CKPT, map_location=device, weights_only=False)
    model = mm.MidpointTransformer(mm.ModelConfig(**ck["model_cfg"])).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    results = {"experiment": "sticker_errors", "checkpoint": RUN2_CKPT,
               "by_distance": ex.sticker_errors(model, table, eval_sets, device, per_d=60, quick=QUICK)}
elif EXPERIMENT == "distance_only":
    results = ex.distance_only(table, sampler, eval_sets, device, WORK, steps=300 if QUICK else 15000, quick=QUICK)
elif EXPERIMENT == "control_sn":
    results = ex.control_sn(device, WORK, n=10, steps=300 if QUICK else 30000, quick=QUICK)
elif EXPERIMENT == "memorize_d7":
    prev = json.load(open(RES)) if os.path.exists(RES) else {}
    results = ex.memorize_d7(table, sampler, device, WORK, RUN2_CKPT,
                             ks=(1000, 10000) if QUICK else (1000, 10000, 100000, None),
                             steps=200 if QUICK else 4000, quick=QUICK, results=prev)
elif EXPERIMENT == "long_d7":
    results = ex.long_d7(table, sampler, eval_sets, device, WORK, RUN2_CKPT,
                         steps=300 if QUICK else 20000, replay_frac=0.25, quick=QUICK)
elif EXPERIMENT in ("probe", "legal_projection"):
    ck = torch.load(RUN2_CKPT, map_location=device, weights_only=False)
    model = mm.MidpointTransformer(mm.ModelConfig(**ck["model_cfg"])).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    results = {"experiment": EXPERIMENT, "checkpoint": RUN2_CKPT}
    if EXPERIMENT == "probe":
        results.update(ex.probe(model, table, sampler, device, quick=QUICK))
    else:
        results["by_split"] = ex.legal_projection(model, table, eval_sets, device, quick=QUICK)
else:
    raise ValueError(EXPERIMENT)
results["minutes"] = (time.time() - t0) / 60
ex._save_json(results, RES)
print(f"done in {results['minutes']:.1f} min; saved {RES}")
""")

md("## 4. Summary (also saved as `summary.txt` — send this file plus `results.json`)")
code(r"""
L = [f"experiment {EXPERIMENT}  quick={QUICK}  minutes={results['minutes']:.1f}"]
if EXPERIMENT == "sticker_errors":
    L.append("D | wrong stickers vs nearest valid midpoint (of 24): model / copy-A / random | model within 1 sticker | model legal")
    for d, v in results["by_distance"].items():
        L.append(f"{int(d):2d} | {v['model_mean_wrong_stickers']:.2f} / {v['copy_A_mean_wrong_stickers']:.2f} / "
                 f"{v['random_state_mean_wrong_stickers']:.2f} | {v['model_within_1_sticker']:.3f} | {v['model_legal']:.3f}")
elif EXPERIMENT == "distance_only":
    L.append(f"params {results['n_params']:,}")
    L.append("D | exact distance accuracy: iid / heldout_G / heldout_states | within 1 (iid)")
    for d in range(1, 12):
        r = [results[s].get(d, {}) for s in ("test_iid/uniform", "test_heldout_G/uniform", "test_heldout_states/uniform")]
        L.append(f"{d:2d} | " + " / ".join(f"{x.get('exact', float('nan')):.3f}" for x in r) + f" | {r[0].get('within_1', float('nan')):.3f}")
elif EXPERIMENT == "control_sn":
    L.append(f"permutations of {results['n']} ({results['states']:,} states), max distance {results['max_d']}, params {results['n_params']:,}")
    for k in ("test_iid/uniform", "test_heldout_G/uniform", "test_heldout_states/uniform", "test_iid/natural"):
        L.append(f"{k:28s} valid midpoint {results[k]['valid']:.4f}  exact distance {results[k]['dist_exact']:.4f}")
    L.append("distance range | valid midpoint iid / heldout_G (uniform)")
    for b in results["test_iid/uniform"]["by_distance"]:
        a = results["test_iid/uniform"]["by_distance"][b]["valid"]
        g = results["test_heldout_G/uniform"]["by_distance"].get(b, {}).get("valid", float("nan"))
        L.append(f"  {b:>6s} | {a:.3f} / {g:.3f}")
elif EXPERIMENT == "memorize_d7":
    L.append("K displacements | D=7 valid on own displacements (fit) | on held-out displacements")
    for k, v in results.items():
        if isinstance(v, dict) and "final" in v and v["final"]:
            L.append(f"  {k:10s} | {v['final']['fit']:.4f} | {v['final']['heldout']:.4f}")
elif EXPERIMENT == "long_d7":
    L.append("step | D=7 fit | D=7 unseen displacements | D=4-6 unseen (retention)")
    for e in results["evals"]:
        L.append(f"{e['step']:6d} | {e['fit7']:.4f} | {e['heldout7']:.4f} | {e['retention_4_6']:.4f}")
    L.append("final valid midpoint by D (iid / heldout_G): " + " ".join(
        f"{d}:{results['test_iid/uniform'][d]:.3f}/{results['test_heldout_G/uniform'][d]:.3f}" for d in sorted(results['test_iid/uniform'])))
elif EXPERIMENT == "probe":
    L.append("pass | probe accuracy for d(A,B), unseen displacements: overall | by D 1..11")
    for row in results["by_pass"]:
        bd = row["test_heldout_G"]["by_distance"]
        L.append(f"{row['pass']} | {row['test_heldout_G']['overall']:.3f} | " + " ".join(f"{bd[d]:.2f}" for d in range(1, 12)))
elif EXPERIMENT == "legal_projection":
    for split, per in results["by_split"].items():
        L.append(f"{split}: D | valid raw -> projected | legal after | mean extra moves")
        for d, v in per.items():
            L.append(f"  {int(d):2d} | {v['valid_raw']:.3f} -> {v['valid_projected']:.3f} | {v['legal_projected']:.3f} | {v['mean_excess_moves_projected']}")
summary = "\n".join(L)
open(os.path.join(WORK, "summary.txt"), "w").write(summary)
print(summary)
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
for c in cells:
    lines = c["source"].split("\n")
    c["source"] = [l + "\n" for l in lines[:-1]] + [lines[-1]]
json.dump(nb, open(ROOT + "midcube2x2_explain_colab.ipynb", "w"), indent=1)
print("cells:", len(cells))
