"""Causal test: does the looped model USE the distance it reads?

For each distance d we average the hidden state (all 73 positions) after pass t over
training-split pairs at distance d.  On never-seen pairs at source distance ds we add
mu[dt] - mu[ds] after pass t and let the remaining passes run.  If the model computes the
answer from its internal distance, the output should move to the halfway point of a
distance-dt problem: d(A, C) = floor(dt / 2), and still lie on a shortest path A -> B when
dt <= ds.  Controls: the same intervention at the separator token only, and a random
direction of the same size.
Usage: python analysis_steering.py CKPT OUT.json"""
import json
import sys

import numpy as np
import torch

import cube2
import midpoint_data as md_
import midpoint_model as mm

torch.set_num_threads(8)
dev = torch.device("cpu")
ckpt, out_path = sys.argv[1], sys.argv[2]
ck = torch.load(ckpt, map_location=dev, weights_only=False)
model = mm.MidpointTransformer(mm.ModelConfig(**ck["model_cfg"])).to(dev)
model.load_state_dict(ck["model"]); model.eval()
L = model.cfg.n_loops
table = cube2.DistanceTable(verbose=False)
S = md_.PairSampler(table)
rng = np.random.default_rng(4242)


def x_of(b):
    return torch.from_numpy(mm.encode_inputs(cube2.perms_to_color_ids(b["A"]), cube2.perms_to_color_ids(b["B"])))


@torch.no_grad()
def run(x, t_int=None, delta=None, sep_only=False):
    h = model.tok(x) + (model.facelet(model.fac_ids) + model.segment(model.seg_ids))[None]
    hs = []
    for t in range(L):
        if L > 1:
            h = h + model.loop_emb.weight[t][None, None]
        h = model.enc(h)
        if t == t_int and delta is not None:
            if sep_only:
                h[:, 24] = h[:, 24] + delta[24]
            else:
                h = h + delta[None]
        hs.append(h)
    return model.head(model.norm(h)[:, 49:]).argmax(-1).numpy(), hs


def by_d(split, n_per, dmax=11):
    b = S.sample(n_per * 14, split, rng, dist_mode="uniform")
    out = {}
    for d in range(1, dmax + 1):
        idx = np.flatnonzero(b["D"] == d)[:n_per]
        out[d] = {k: v[idx] for k, v in b.items() if isinstance(v, np.ndarray) and len(v) == len(b["D"])}
    return out


train = by_d("train", 600)
test = by_d("test_heldout_G", 400)

# class means of the hidden state after each pass
mu = {t: {} for t in range(L)}
for d, b in train.items():
    _, hs = run(x_of(b))
    for t in range(L):
        mu[t][d] = hs[t].mean(0)


def score(b, C_col):
    P, ok = mm.colors_to_perms(C_col)
    v = cube2.verify_midpoints(table, b["A"], b["B"], P)
    legal = ok & v["legal"]
    Pz = np.where(legal[:, None], P, b["A"])
    dac = table.pair_distance(b["A"], Pz); dcb = table.pair_distance(Pz, b["B"])
    geo = legal & (dac + dcb == b["D"])
    return legal, dac, geo


res = {"ckpt": ckpt, "n_loops": L, "results": []}
sources = [6, 7, 8] if L == 8 else [5, 6]
for ds in sources:
    b = test[ds]; x = x_of(b)
    C0, _ = run(x)
    lg0, dac0, geo0 = score(b, C0)
    base = {"ds": ds, "baseline_valid": float((geo0 & (np.abs(dac0 - (ds - dac0)) <= 1)).mean()),
            "baseline_legal": float(lg0.mean())}
    for t_int in (1, 2, 3):
        for dt in (2, 4, 6, 8):
            if dt == ds:
                continue
            for mode in ("all", "sep", "random"):
                delta = mu[t_int][dt] - mu[t_int][ds]
                if mode == "random":
                    g = torch.from_numpy(np.random.default_rng(dt * 10 + t_int).standard_normal(delta.shape).astype(np.float32))
                    delta = g * (delta.norm() / g.norm())
                C, _ = run(x, t_int, delta, sep_only=(mode == "sep"))
                lg, dac, geo = score(b, C)
                row = {**base, "pass": t_int + 1, "target": dt, "mode": mode,
                       "legal": float(lg.mean()),
                       "on_shortest_path_A_to_B": float(geo.mean()),
                       "d_AC_eq_target_half": float((lg & (dac == dt // 2)).mean()),
                       "mean_d_AC_legal": float(dac[lg].mean()) if lg.any() else None,
                       "changed_output": float((C != C0).any(1).mean())}
                res["results"].append(row)
                print(f"ds {ds} pass {t_int+1} -> dt {dt} {mode:6s}: legal {row['legal']:.2f} "
                      f"d(A,C)=dt/2 {row['d_AC_eq_target_half']:.2f} on-path {row['on_shortest_path_A_to_B']:.2f} "
                      f"mean d(A,C) {row['mean_d_AC_legal']} changed {row['changed_output']:.2f}", flush=True)
    json.dump(res, open(out_path, "w"), indent=1)
