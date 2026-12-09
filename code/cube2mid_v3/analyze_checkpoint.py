"""
analyze_checkpoint.py -- free, CPU-friendly analyses of a trained midcube2x2 checkpoint.

  probe    : a linear probe on the hidden state after every pass -- how far can the model
             tell B is from A after pass 0, 1, ..., n?  (same method as run 2's probe)
  sticker  : for each distance, wrong stickers of the model's answer against the NEAREST
             valid midpoint, compared with copying A and with a random legal cube.

Usage:
    python analyze_checkpoint.py --ckpt best.pt --out analysis_frontier8
    python analyze_checkpoint.py --ckpt best.pt --out analysis_frontier8 --what probe
    python analyze_checkpoint.py --ckpt best.pt --out test --quick       # 1-minute check

Writes <out>/results.json and <out>/summary.txt after each part, so a part that finished
is kept even if a later one is interrupted.  Uses the GPU if there is one, else the CPU.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cube2                      # noqa: E402
import experiments as xp          # noqa: E402
import midpoint_data as md_       # noqa: E402
import midpoint_model as mm       # noqa: E402

# run 2's probe on unseen displacements (research log), for the comparison in the summary
RUN2_PROBE_LAST = {1: 1.00, 2: 1.00, 3: 1.00, 4: 1.00, 5: 1.00, 6: 0.99, 7: 0.80, 8: 0.38, 9: 0.27, 10: 0.36, 11: 1.00}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="path to best.pt")
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--what", default="probe,sticker", help="comma list: probe, sticker")
    ap.add_argument("--per-d", type=int, default=500, help="pairs per distance for the sticker analysis")
    ap.add_argument("--quick", action="store_true", help="tiny version to check that everything runs")
    args = ap.parse_args()
    what = {w.strip() for w in args.what.split(",")}

    os.makedirs(args.out, exist_ok=True)
    res_path = os.path.join(args.out, "results.json")
    results = json.load(open(res_path)) if os.path.exists(res_path) else {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(os.cpu_count() or 1)
    t0 = time.time()
    print(f"device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else f'CPU, {os.cpu_count()} threads'}", flush=True)

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = mm.MidpointTransformer(mm.ModelConfig(**ck["model_cfg"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    results["checkpoint"] = {"path": os.path.abspath(args.ckpt), "step": ck.get("step"),
                             "model_cfg": ck["model_cfg"], "n_params": model.n_params()}
    print(f"model: {model.n_params():,} parameters, {model.cfg.n_loops} passes, checkpoint step {ck.get('step')}", flush=True)

    print("building the exact distance table (about 10-60 s) ...", flush=True)
    table = cube2.DistanceTable(verbose=False)
    table.check()
    sampler = md_.PairSampler(table)

    def save():
        xp._save_json(results, res_path)
        write_summary(results, os.path.join(args.out, "summary.txt"))

    if "probe" in what:
        print("\n== probe: distance readable after each pass ==", flush=True)
        t = time.time()
        results["probe"] = xp.probe(model, table, sampler, device, quick=args.quick)
        results["probe"]["minutes"] = (time.time() - t) / 60
        save()

    if "sticker" in what:
        print("\n== sticker errors against the nearest valid midpoint ==", flush=True)
        t = time.time()
        n = 2000 if args.quick else 20000
        eval_sets = {"test_iid/uniform": md_.make_eval_sets(sampler, n, seed=12345)["test_iid/uniform"]}
        results["sticker_errors"] = {"per_d": args.per_d if not args.quick else 20,
                                     "by_distance": xp.sticker_errors(model, table, eval_sets, device,
                                                                      per_d=args.per_d, quick=args.quick)}
        results["sticker_errors"]["minutes"] = (time.time() - t) / 60
        save()

    results["total_minutes"] = (time.time() - t0) / 60
    save()
    print(f"\ndone in {results['total_minutes']:.1f} min; results in {os.path.abspath(args.out)}", flush=True)
    print(open(os.path.join(args.out, "summary.txt")).read())


def write_summary(results, path):
    L = []
    c = results.get("checkpoint", {})
    L.append(f"checkpoint {c.get('path')}  step {c.get('step')}  params {c.get('n_params')}  "
             f"passes {c.get('model_cfg', {}).get('n_loops')}")
    if "probe" in results:
        L.append("\nPROBE: accuracy of a linear read-out of d(A,B), unseen displacements")
        L.append("pass | overall | by distance 1..11")
        for row in results["probe"]["by_pass"]:
            g = row["test_heldout_G"]
            bd = {int(k): v for k, v in g["by_distance"].items()}
            L.append(f"{row['pass']:4d} | {g['overall']:.3f} | " + " ".join(f"{d}:{bd[d]:.2f}" for d in range(1, 12)))
        L.append("run 2 (5 passes), last pass: " + " ".join(f"{d}:{v:.2f}" for d, v in RUN2_PROBE_LAST.items()))
    if "sticker_errors" in results:
        L.append(f"\nSTICKER ERRORS ({results['sticker_errors']['per_d']} pairs per distance, iid test set)")
        L.append(" D | wrong stickers vs nearest valid midpoint: model / copy-A / random | model within 1 sticker | model legal")
        for d, v in sorted(results["sticker_errors"]["by_distance"].items(), key=lambda kv: int(kv[0])):
            L.append(f"{int(d):2d} | {v['model_mean_wrong_stickers']:.2f} / {v['copy_A_mean_wrong_stickers']:.2f} / "
                     f"{v['random_state_mean_wrong_stickers']:.2f} | {v['model_within_1_sticker']:.3f} | {v['model_legal']:.3f}")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
