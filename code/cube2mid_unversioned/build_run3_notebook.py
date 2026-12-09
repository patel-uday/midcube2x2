"""Builds midcube2x2_run3_colab.ipynb from the module sources.  python build_run3_notebook.py"""
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__)) + "/"


def src(name):
    return open(ROOT + name).read()


cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                           "outputs": [], "source": s.strip("\n")})

md(r"""
# midcube2x2 — run 3: pushing the frontier with more passes and a patient curriculum

**Task (unchanged).** Two legal 2×2×2 sticker strings in, one sticker string **C** out, with `d(A,C)+d(C,B)=d(A,B)` and `|d(A,C)−d(C,B)| ≤ 1` (half-turn metric). One forward pass, no moves, no search.

**Why run 3.** Run 2 (5 passes) was exact to distance 5 and 0% from 7. Three later findings point here:
* a long focused distance-7 run lifted distance 7 from 0% to 43% on **unseen** displacements, so the limit is a frontier, not a wall;
* learning at distance 7 only starts after ~3,000 steps, exactly when run 2's curriculum gave up and moved on;
* probes show each pass extends the distance the model can recognise by about one; gains stop after pass 4–5.

**What run 3 changes.** More passes (8 instead of 5; passes after the midpoint is reached are trained to keep it), and a **patient** gated curriculum (8,000 steps per distance instead of 3,000), over 60,000 steps. Held-out displacements and held-out states are tracked throughout, so any gain is checked as generalisation, not lookup.

| `RUN` | Model | Question |
| --- | --- | --- |
| `"frontier8"` (main) | 8 passes, width 256, ~1.6M params | Do more passes push the frontier past 7? |
| `"frontier8_wide"` | 8 passes, width 512, ~6.3M params | Does capacity move it further and reduce interference? |
| `"frontier5"` | 5 passes, width 256 | Ablation: is it the passes or the patient curriculum? |
| `"frontier8_small"` | 8 passes, width 128, ~0.4M params | Low end of the size trend |

`SPEED_TEST = True` first times 200 real training steps and prints the estimated hours and credits for the full run, then continues. Results compare against run 2 on identical test pairs and include the legal-output projection.

**Runtime:** Runtime → Change runtime type → **T4 GPU** (or a faster GPU for `frontier8_wide`). After any disconnect use **Run all**; it resumes.
""")

code(r"""
QUICK = False           # True = smoke test (few hundred steps, tiny model, small test sets)
SAVE_TO_DRIVE = True    # keep everything in Google Drive (needed to resume after a disconnect)
RUN = "frontier8"       # "frontier8" | "frontier8_wide" | "frontier5" | "frontier8_small" (older: "looped_deep", "gated", ...)
SPEED_TEST = True       # time 200 real steps first and print the estimated cost of the full run
SEED = 0                # change for repeat runs (paper: 3 seeds per setting)

!pip -q install safetensors huggingface_hub scipy
import os, sys, json, time, numpy as np, torch
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
RUN_NAME = f"{RUN}_seed{SEED}" + ("_quick" if QUICK else "")
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    BASE = "/content/drive/MyDrive/midcube2x2"
else:
    BASE = "/content/midcube2x2"
WORK = os.path.join(BASE, RUN_NAME)
CODE = "/content/midcube2x2_code"          # code lives outside Drive; results inside
os.makedirs(WORK, exist_ok=True); os.makedirs(CODE, exist_ok=True)
os.chdir(CODE); sys.path.insert(0, CODE)
PREV_RESULTS = "/content/drive/MyDrive/midcube2x2/looped_deep_seed0/results.json"   # run 2, for the comparison cell
print("results for this run go to:", WORK)
""")

md("## 1. Code (cube model, data, model/training) and tests")
code("%%writefile cube2.py\n" + src("cube2.py"))
code("%%writefile midpoint_data.py\n" + src("midpoint_data.py"))
code("%%writefile midpoint_model.py\n" + src("midpoint_model.py"))
code("%%writefile test_cube2.py\n" + src("test_cube2.py"))
code("%%writefile experiments.py\n" + src("experiments.py"))

md("## 2. Build and verify the complete distance table (must match the published distribution)")
code(r"""
import importlib, cube2, midpoint_data as md_, midpoint_model as mm, experiments as xp
for m in (cube2, md_, mm, xp): importlib.reload(m)
t0 = time.time()
table = cube2.DistanceTable(verbose=True)
table.check()
print(f"table OK in {time.time()-t0:.1f}s")
!python test_cube2.py
""")

md("## 3. Test sets (identical to run 1: same seed) and label re-verification")
code(r"""
sampler = md_.PairSampler(table)
N_EVAL = 2000 if QUICK else 20000
eval_sets = md_.make_eval_sets(sampler, N_EVAL, seed=12345)
for k, v in eval_sets.items():
    md_.verify_dataset(table, {kk: vv for kk, vv in v.items() if kk != "moves"})
    print(f"{k:32s} n={len(v['D']):6d}  D-histogram {np.bincount(v['D'], minlength=12).tolist()}")
""")

md("## 4. Model and training settings for the chosen preset")
code(r"""
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PRESETS = {
    #              model settings                                                 training settings
    "baseline":    (dict(d_model=256, n_layers=6, n_heads=8, d_ff=1024),
                    dict(curriculum="linear", min_train_d=1)),
    "gated":       (dict(d_model=256, n_layers=6, n_heads=8, d_ff=1024),
                    dict(curriculum="gated", min_train_d=0)),
    "looped":      (dict(d_model=256, n_layers=2, n_heads=8, d_ff=1024, n_loops=5),
                    dict(curriculum="gated", min_train_d=0)),
    "looped_deep": (dict(d_model=256, n_layers=2, n_heads=8, d_ff=1024, n_loops=5, deep_supervision=True),
                    dict(curriculum="gated", min_train_d=0)),
    "looped_deep_small": (dict(d_model=128, n_layers=2, n_heads=4, d_ff=512, n_loops=5, deep_supervision=True),
                    dict(curriculum="gated", min_train_d=0)),   # ~0.4M params: model-size trend
    # run 3: patient curriculum (8,000 steps per distance), 60,000 steps
    "frontier8":       (dict(d_model=256, n_layers=2, n_heads=8, d_ff=1024, n_loops=8, deep_supervision=True),
                        dict(curriculum="gated", min_train_d=0, gate_patience=8000, steps=60000)),
    "frontier8_wide":  (dict(d_model=512, n_layers=2, n_heads=8, d_ff=2048, n_loops=8, deep_supervision=True),
                        dict(curriculum="gated", min_train_d=0, gate_patience=8000, steps=60000)),
    "frontier5":       (dict(d_model=256, n_layers=2, n_heads=8, d_ff=1024, n_loops=5, deep_supervision=True),
                        dict(curriculum="gated", min_train_d=0, gate_patience=8000, steps=60000)),
    "frontier8_small": (dict(d_model=128, n_layers=2, n_heads=4, d_ff=512, n_loops=8, deep_supervision=True),
                        dict(curriculum="gated", min_train_d=0, gate_patience=8000, steps=60000)),
}
mkw, tkw = PRESETS[RUN]
tkw = dict(tkw); STEPS = tkw.pop("steps", 30000); PATIENCE = tkw.pop("gate_patience", 3000)
if QUICK:
    mkw = {**mkw, "d_model": 128, "n_heads": 4, "d_ff": 512, "n_layers": min(mkw["n_layers"], 4)}
mcfg = mm.ModelConfig(**mkw)
torch.manual_seed(SEED)
model = mm.MidpointTransformer(mcfg).to(device)
tcfg = mm.TrainConfig(steps=300 if QUICK else STEPS, batch_size=1024, seed=SEED,
                      eval_every=100 if QUICK else 2000, gate_every=50 if QUICK else 500,
                      gate_patience=100 if QUICK else PATIENCE,
                      ckpt_dir=os.path.join(WORK, "checkpoints"), **tkw)
print(f"RUN={RUN_NAME}  parameters: {model.n_params():,}  "
      f"(layer applications per forward pass: {mcfg.n_layers * mcfg.n_loops})")
print(mcfg); print(tcfg)
""")

md(r"""
## 4b. Speed test (skipped when resuming or in QUICK mode)
Trains a throwaway copy for 200 real steps and prints the time per step, the estimated hours for the full run, and credits at your GPU's rate.
""")
code(r"""
if SPEED_TEST and not QUICK and not os.path.exists(os.path.join(tcfg.ckpt_dir, "last.pt")):
    import copy, shutil
    probe_model = mm.MidpointTransformer(mcfg).to(device)
    sp_dir = "/content/speedtest_ckpt"; shutil.rmtree(sp_dir, ignore_errors=True)
    sp_cfg = mm.TrainConfig(**{**tcfg.__dict__, "steps": 220, "eval_every": 10**9, "gate_every": 10**9,
                               "log_every": 10**9, "ckpt_dir": sp_dir + "/checkpoints"})
    t0 = time.time(); mm.train(probe_model, table, sampler, {"val/uniform": {k: v[:256] for k, v in eval_sets["val/uniform"].items()}}, sp_cfg, device)
    sec = (time.time() - t0) / 220
    hours = sec * tcfg.steps / 3600 * 1.08          # +8% for evaluations
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    rate = {"T4": 1.8, "L4": 4.8, "A100": 11.8}.get(next((g for g in ("T4", "L4", "A100") if g in gpu), ""), None)
    print(f"SPEED TEST on {gpu}: {sec:.3f} s/step -> full run of {tcfg.steps:,} steps = about {hours:.1f} h"
          + (f" = about {hours*rate:.0f} credits (at ~{rate}/h; check Colab's Resources panel for the real rate)" if rate else ""))
    del probe_model; shutil.rmtree(sp_dir, ignore_errors=True)
    if torch.cuda.is_available(): torch.cuda.empty_cache()
else:
    print("speed test skipped")
""")

md(r"""
## 5. Train
Re-running this cell (or Run all) resumes from `checkpoints/last.pt` in Drive. If training already finished, it skips straight on.
Watch the `[gate]` lines (a distance was learned and the next one unlocked) and `val/uniform valid` on the `[eval]` lines (share correct over distances 1–11; each fully learned distance adds about 0.09).
""")
code(r"""
t_train = time.time()
history = mm.train(model, table, sampler, eval_sets, tcfg, device,
                   resume=os.path.join(tcfg.ckpt_dir, "last.pt"))
print(f"training cell finished in {(time.time()-t_train)/60:.1f} min")
""")

md("## 6. Test every prediction exactly (saved to Drive immediately)")
code(r"""
ck = torch.load(os.path.join(tcfg.ckpt_dir, "best.pt"), map_location=device, weights_only=False)
model.load_state_dict(ck["model"]); model.eval()
results = {"run": RUN_NAME, "best_step": ck["step"], "model_cfg": ck["model_cfg"],
           "train_cfg": ck["train_cfg"], "curriculum": ck.get("train_state", {}),
           "n_params": model.n_params()}
masks = {}
for k, data in eval_sets.items():
    if k.startswith("val/"): continue
    r, ok = mm.evaluate(model, table, data, device, return_ok=True)
    results[k], masks[k] = r, ok
    lo, hi = r["valid_midpoint_ci95"]
    print(f"{k:32s} legal {r['legal']:.4f}  VALID MIDPOINT {r['valid_midpoint']:.4f} [{lo:.4f},{hi:.4f}]")
def save_results():
    json.dump(results, open(os.path.join(WORK, "results.json"), "w"), indent=1)
save_results()
np.savez_compressed(os.path.join(WORK, "per_pair_correct.npz"), **masks)   # for paired tests between runs
print("\nlegal-output projection (no retraining):")
results["legal_projection"] = xp.legal_projection(model, table, eval_sets, device, quick=QUICK)
save_results()
for split in ("test_iid/uniform", "test_heldout_G/uniform", "test_heldout_states/uniform"):
    print(f"\n{split} by distance:")
    for d, v in results[split]["per_distance"].items():
        print(f"  D={d:2d}  n={v['n']:5d}  valid={v['valid_midpoint']:.4f}  CI95=[{v['ci95'][0]:.4f},{v['ci95'][1]:.4f}]")
""")

md("## 7. Compare with run 2 (same test pairs)")
code(r"""
if os.path.exists(PREV_RESULTS):
    r1 = json.load(open(PREV_RESULTS))
    results["vs_run2"] = {}
    for split in ("test_iid/uniform", "test_heldout_G/uniform", "test_heldout_states/uniform"):
        print(f"\n{split}:  D   run2   this run")
        rows = {}
        for d in range(1, 12):
            a = r1[split]["per_distance"].get(str(d), {}).get("valid_midpoint")
            b = results[split]["per_distance"].get(d, {}).get("valid_midpoint")
            rows[d] = [a, b]
            if a is not None and b is not None:
                print(f"{'':30s}{d:2d}  {a:.3f}  {b:.3f}")
        results["vs_run2"][split] = rows
    save_results()
else:
    print("run 2 results not found at", PREV_RESULTS, "- skipping (set PREV_RESULTS in the first cell)")
""")

md("## 8. Baselines and speed")
code(r"""
data = eval_sets["test_iid/natural"]
t0 = time.time(); C_or, _, _ = cube2.canonical_midpoints(table, data["A"], data["B"]); t_or = time.time() - t0
A_c, B_c = cube2.perms_to_color_ids(data["A"]), cube2.perms_to_color_ids(data["B"])
if device.type == "cuda": torch.cuda.synchronize()
t0 = time.time(); _ = mm.predict_colors(model, A_c, B_c, device)
if device.type == "cuda": torch.cuda.synchronize()
t_nn = time.time() - t0
rng = np.random.default_rng(7)
base = {name: float(cube2.verify_midpoints(table, data["A"], data["B"], C)["midpoint"].mean())
        for name, C in [("return_A", data["A"]), ("return_B", data["B"]),
                        ("random_legal_state", cube2.random_states(table, len(data["A"]), rng))]}
results["speed"] = {"oracle_pairs_per_s_cpu": len(C_or) / t_or, "model_pairs_per_s": len(A_c) / t_nn,
                    "device": str(device), "table_MB": (table.perms.nbytes + table.keys.nbytes + table.dist.nbytes) / 1e6,
                    "weights_MB_fp32": model.n_params() * 4 / 1e6}
results["baselines_test_iid_natural"] = base
save_results()
print(json.dumps(results["speed"], indent=1)); print(base)
""")

md(r"""
## 9. Exhaustive slice: A = solved, every legal B (3,674,160 pairs)
Covers every displacement `A⁻¹B` once, including training ones, so it is a complete sweep of one starting state, **not** a generalisation test.
""")
code(r"""
t0 = time.time()
ex = mm.exhaustive_slice(model, table, device, batch_size=8192)
results["exhaustive_slice_A_solved"] = ex
save_results()
print(f"{ex['failures']:,} failures out of {ex['total']:,} pairs ({time.time()-t0:.0f}s)")
for d, (f, n) in enumerate(zip(ex["failures_by_distance"], ex["pairs_by_distance"])):
    if n: print(f"  D={d:2d}: correct {1 - f/n:.4f}  ({n-f:,} / {n:,})")
""")

md("## 10. One-page summary (also saved as `summary.txt` in Drive — this is the file to send)")
code(r"""
L = [f"run {RUN_NAME}  params {model.n_params():,}  best checkpoint step {results['best_step']}",
     f"curriculum unlocks: {results['curriculum'].get('unlocks', 'n/a')}"]
for k in ("test_iid/uniform", "test_heldout_G/uniform", "test_heldout_states/uniform",
          "test_iid/natural", "test_heldout_G/natural", "test_heldout_states/natural"):
    L.append(f"{k:30s} valid {results[k]['valid_midpoint']:.4f}  legal {results[k]['legal']:.4f}")
L.append("by distance (iid / heldout_G / heldout_states, uniform):")
for d in range(1, 12):
    L.append(f"  D={d:2d}  " + "  ".join(f"{results[s]['per_distance'].get(d, {}).get('valid_midpoint', float('nan')):.3f}"
                                    for s in ("test_iid/uniform", "test_heldout_G/uniform", "test_heldout_states/uniform")))
lp = results.get("legal_projection", {})
for split in ("test_iid/uniform", "test_heldout_G/uniform"):
    if split in lp:
        L.append(f"projected valid by D ({split}): " + " ".join(f"{int(d)}:{v['valid_projected']:.3f}" for d, v in lp[split].items()))
ex = results.get("exhaustive_slice_A_solved")
if ex:
    L.append("exhaustive A=solved, correct by D: " +
             " ".join(f"{d}:{1-f/n:.3f}" for d, (f, n) in enumerate(zip(ex['failures_by_distance'], ex['pairs_by_distance'])) if n))
summary = "\n".join(L)
open(os.path.join(WORK, "summary.txt"), "w").write(summary)
print(summary)
""")

md("## 11. Try it on sticker strings")
code(r"""
rng = np.random.default_rng(2026)
A, B = cube2.random_states(table, 2, rng)
print(mm.predict_midpoint_string(model, cube2.perm_to_string(A), cube2.perm_to_string(B), device, table=table))
solved = "UUUURRRRFFFFDDDDLLLLBBBB"
ru = cube2.perm_to_string(cube2.compose(cube2.MOVES_ARR[0][None], cube2.MOVES_ARR[3][None])[0])
print(mm.predict_midpoint_string(model, solved, ru, device, table=table))
print(mm.predict_midpoint_string(model, solved, solved, device, table=table))   # D = 0 (failed in run 1)
""")

md(r"""
## 12. Export as `midcube2x2` (Hugging Face format, saved in Drive)
Publish only the run you will report as the main model. The cell prepares files; uploading is commented out.
""")
code(r"""
EXPORT = os.path.join(WORK, "midcube2x2")
mm.export_hf(model, EXPORT, metrics=results)
open(os.path.join(EXPORT, "README.md"), "w").write(f'''---
license: mit
tags: [rubiks-cube, group-theory, algorithmic-reasoning, geodesic, midpoint]
---
# midcube2x2
Two 2x2x2 sticker strings in (colours URFDLB, DBL corner fixed), one sticker string out: a geodesic midpoint C with
d(A,C)+d(C,B)=d(A,B), |d(A,C)-d(C,B)|<=1 in the half-turn metric. One forward pass; no moves or search.
Run: {RUN_NAME}. Parameters: {model.n_params():,}. Exact verified results by split and distance: `eval_results.json`.
Load: `from midpoint_model import load_hf; model = load_hf(".")`
''')
m2 = mm.load_hf(EXPORT, device)
assert (mm.predict_colors(m2, A_c[:256], B_c[:256], device) == mm.predict_colors(model, A_c[:256], B_c[:256], device)).all()
print("exported to", EXPORT, os.listdir(EXPORT))
# from huggingface_hub import login, HfApi; login()
# HfApi().create_repo("YOUR_USERNAME/midcube2x2", exist_ok=True)
# HfApi().upload_folder(folder_path=EXPORT, repo_id="YOUR_USERNAME/midcube2x2")
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
for c in cells:
    lines = c["source"].split("\n")
    c["source"] = [l + "\n" for l in lines[:-1]] + [lines[-1]]
json.dump(nb, open(ROOT + "midcube2x2_run3_colab.ipynb", "w"), indent=1)
print("cells:", len(cells))
