"""
analyze_passes.py -- where along the path does the model's answer break?

With step supervision, pass t of the looped model is trained to output the state
min(t+1, k) moves along a shortest path from A towards B (k = moves to the midpoint).
For every test pair and every pass this script checks the pass's output exactly:

  legal     : a real 2x2x2 position
  geodesic  : on SOME shortest path between A and B   (d(A,X) + d(X,B) = d(A,B))
  on_track  : geodesic AND exactly min(t+1, k) moves from A  (what pass t is trained for;
              in practice the trained models run about one pass behind this schedule)

and, per pass, the share of outputs that have moved at least one move from A along a
shortest path, with how many moves they have made.  This shows how far along a correct
path each pass gets, and whether at long distances the model even starts moving.

Usage:
    python analyze_passes.py --ckpt best.pt --out passes_frontier8 [--split test_heldout_G/uniform] [--quick]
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
import midpoint_data as md_       # noqa: E402
import midpoint_model as mm       # noqa: E402


@torch.no_grad()
def per_pass_colors(model, A_c, B_c, device, batch_size=512):
    model.eval()
    outs = []
    for i in range(0, len(A_c), batch_size):
        x = torch.from_numpy(mm.encode_inputs(A_c[i:i + batch_size], B_c[i:i + batch_size])).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits, _ = model(x, all_loops=True)
        outs.append(np.stack([l.argmax(-1).cpu().numpy().astype(np.uint8) for l in logits]))  # (L, b, 24)
    return np.concatenate(outs, axis=1)                                                          # (L, n, 24)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="passes")
    ap.add_argument("--split", default="test_heldout_G/uniform")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(os.cpu_count() or 1)
    t0 = time.time()

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = mm.MidpointTransformer(mm.ModelConfig(**ck["model_cfg"])).to(device)
    model.load_state_dict(ck["model"])
    L = model.cfg.n_loops
    print(f"model: {model.n_params():,} parameters, {L} passes, checkpoint step {ck.get('step')}", flush=True)

    table = cube2.DistanceTable(verbose=False)
    table.check()
    sampler = md_.PairSampler(table)
    data = md_.make_eval_sets(sampler, 2000 if args.quick else 20000, seed=12345)[args.split]
    A, B, D = data["A"], data["B"], data["D"].astype(int)
    k = (data["moves"] >= 0).sum(1) if data["moves"].ndim == 2 else np.full(len(A), -1)
    # k must equal d(A, canonical midpoint); recompute it exactly to be safe
    k = table.pair_distance(A, data["C"]).astype(int)

    cols = per_pass_colors(model, cube2.perms_to_color_ids(A), cube2.perms_to_color_ids(B), device)
    n = len(A)
    legal = np.zeros((L, n), bool)
    geod = np.zeros((L, n), bool)
    track = np.zeros((L, n), bool)
    dAX = np.full((L, n), -1)
    for t in range(L):
        P, ok = mm.colors_to_perms(cols[t])
        member = ok & (table.index_of(P) >= 0)
        legal[t] = member
        if member.any():
            idx = np.flatnonzero(member)
            a = table.pair_distance(A[idx], P[idx]).astype(int)
            b = table.pair_distance(P[idx], B[idx]).astype(int)
            dAX[t, idx] = a
            g = (a + b) == D[idx]
            geod[t, idx] = g
            track[t, idx] = g & (a == np.minimum(t + 1, k[idx]))
    # progress: an output on a shortest path that has moved at least one step away from A
    prog = geod & (dAX >= 1)
    sameA = (cols == cube2.perms_to_color_ids(A)[None]).all(-1)        # (L, n): output still a copy of A
    # first pass at which the output is a valid midpoint (and the share that ever gets there)
    first_mid = np.full(n, -1)
    for t in range(L - 1, -1, -1):
        hit = track[t] & (dAX[t] == k)
        first_mid[hit] = t
    res = {"checkpoint": os.path.abspath(args.ckpt), "step": ck.get("step"), "split": args.split,
           "passes": L, "by_distance": {}}
    for d in range(1, 12):
        m = D == d
        if not m.any():
            continue
        kd = int(np.median(k[m]))
        mean_steps = []
        for t in range(L):
            g = prog[t, m]
            mean_steps.append(float(dAX[t, m][g].mean()) if g.any() else 0.0)
        fm = first_mid[m]
        res["by_distance"][d] = {
            "n": int(m.sum()), "k_midpoint": kd,
            "legal_by_pass": [float(legal[t, m].mean()) for t in range(L)],
            "copy_of_A_by_pass": [float(sameA[t, m].mean()) for t in range(L)],
            "on_shortest_path_moved_by_pass": [float(prog[t, m].mean()) for t in range(L)],
            "mean_moves_from_A_when_on_path": mean_steps,
            "on_track_by_pass": [float(track[t, m].mean()) for t in range(L)],
            "first_pass_with_midpoint_hist": np.bincount(fm[fm >= 0], minlength=L).tolist(),
            "final_valid_midpoint": float((track[L - 1, m] & (dAX[L - 1, m] == k[m])).mean()),
        }
    res["minutes"] = (time.time() - t0) / 60
    json.dump(res, open(os.path.join(args.out, "results.json"), "w"), indent=1)

    S = [f"checkpoint {res['checkpoint']} step {res['step']} | split {args.split} | {L} passes",
         "Per pass 1..L. 'on path' = output is a real position on a shortest A->B path and has moved >= 1 move from A;",
         "'moves' = mean moves from A of those outputs (the midpoint is k moves from A).",
         "D | k | on path after pass 1..L | mean moves from A after pass 1..L | output still = A after pass 1..L | legal after pass 1..L | final valid midpoint"]
    for d, v in res["by_distance"].items():
        S.append(f"{d:2d} | {v['k_midpoint']} | "
                 + " ".join(f"{x:.2f}" for x in v["on_shortest_path_moved_by_pass"]) + " | "
                 + " ".join(f"{x:.1f}" for x in v["mean_moves_from_A_when_on_path"]) + " | "
                 + " ".join(f"{x:.2f}" for x in v["copy_of_A_by_pass"]) + " | "
                 + " ".join(f"{x:.2f}" for x in v["legal_by_pass"]) + " | "
                 + f"{v['final_valid_midpoint']:.3f}")
    S.append(f"({res['minutes']:.1f} min)")
    open(os.path.join(args.out, "summary.txt"), "w").write("\n".join(S) + "\n")
    print("\n".join(S))


if __name__ == "__main__":
    main()
