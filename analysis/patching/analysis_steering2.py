"""Causal test, finer version: intervene only in the small subspace that carries distance.

Model: a looped cube model. Positions used: the separator (24) and the 24 output slots (49-72),
the same positions the distance probe reads. For pass t we find the distance subspace: the top-4
principal directions of the 11 distance-class means of the hidden state at those positions
(training pairs). Two interventions on never-seen pairs at source distance ds, after pass t:
  * mean shift:   h += alpha * P (mu[dt] - mu[ds])                     (P = projection on the subspace)
  * interchange:  h  = h - P h + P h_donor, donor = a real pair at distance dt (same A)
Controls: the same with a random 4-dim subspace (same size of change).
Read out after the last pass: (1) the distance a probe trained on unmodified states now reads,
(2) the output: legal, on a shortest path A->B, d(A,C), and whether d(A,C) = floor(dt/2).
Usage: python analysis_steering2.py CKPT OUT.json"""
import json
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

import cube2
import midpoint_data as md_
import midpoint_model as mm

import os
torch.set_num_threads(int(os.environ.get("THREADS", "8")))
FAST = os.environ.get("FAST") == "1"   # passes 3-4 only, alpha 2 only
dev = torch.device("cpu")
ck = torch.load(sys.argv[1], map_location=dev, weights_only=False)
model = mm.MidpointTransformer(mm.ModelConfig(**ck["model_cfg"])).to(dev)
model.load_state_dict(ck["model"]); model.eval()
L = model.cfg.n_loops
table = cube2.DistanceTable(verbose=False)
S = md_.PairSampler(table)
rng = np.random.default_rng(777)
POS = torch.tensor([24] + list(range(49, 73)))


def x_of(A, B):
    return torch.from_numpy(mm.encode_inputs(cube2.perms_to_color_ids(A), cube2.perms_to_color_ids(B)))


@torch.no_grad()
def run(x, t_int=None, fn=None):
    h = model.tok(x) + (model.facelet(model.fac_ids) + model.segment(model.seg_ids))[None]
    hs = []
    for t in range(L):
        h = model.enc(h + model.loop_emb.weight[t][None, None])
        if t == t_int and fn is not None:
            h = fn(h)
        hs.append(h)
    z = model.norm(h)
    pooled = torch.cat([z[:, 24], z[:, 49:].mean(1)], 1).numpy()
    return model.head(z[:, 49:]).argmax(-1).numpy(), hs, pooled


def sample_by_d(split, n_per):
    b = S.sample(n_per * 14, split, rng, dist_mode="uniform", min_d=1, max_d=11)
    return {d: {k: v[np.flatnonzero(b["D"] == d)[:n_per]] for k, v in b.items()
                if isinstance(v, np.ndarray) and len(v) == len(b["D"])} for d in range(1, 12)}


train = sample_by_d("train", 500)
test = sample_by_d("test_heldout_G", 300)

# class means at the probe positions after each pass, and the readout probe after the last pass
mu = {t: {} for t in range(L)}
Ptr, ytr = [], []
for d, b in train.items():
    _, hs, pooled = run(x_of(b["A"], b["B"]))
    for t in range(L):
        mu[t][d] = hs[t][:, POS].mean(0)          # (25, width)
    Ptr.append(pooled); ytr.append(np.full(len(pooled), d))
probe = LogisticRegression(max_iter=1000).fit(np.concatenate(Ptr), np.concatenate(ytr))


def subspace(t, k=4, random=False, seed=0):
    M = torch.stack([mu[t][d].reshape(-1) for d in range(1, 12)])   # 11 x (25*width)
    M = M - M.mean(0)
    if random:
        g = torch.from_numpy(np.random.default_rng(seed).standard_normal((M.shape[1], k)).astype(np.float32))
        Q, _ = torch.linalg.qr(g)
        return Q
    _, _, Vh = torch.linalg.svd(M, full_matrices=False)
    return Vh[:k].T                                                  # (25*width) x k, orthonormal


def score(b, C_col, pooled, dt):
    P, ok = mm.colors_to_perms(C_col)
    v = cube2.verify_midpoints(table, b["A"], b["B"], P)
    legal = ok & v["legal"]
    Pz = np.where(legal[:, None], P, b["A"])
    dac = table.pair_distance(b["A"], Pz); dcb = table.pair_distance(Pz, b["B"])
    read = probe.predict(pooled)
    return {"legal": float(legal.mean()), "on_path": float((legal & (dac + dcb == b["D"])).mean()),
            "d_AC_target_half": float((legal & (dac == dt // 2)).mean()),
            "probe_reads_target": float((read == dt).mean()),
            "probe_reads_source": float((read == b["D"]).mean())}


res = {"ckpt": sys.argv[1], "rows": []}
SOURCES = tuple(int(v) for v in sys.argv[3].split(",")) if len(sys.argv) > 3 else (5, 6, 7)
for ds in SOURCES:
    b = test[ds]; x = x_of(b["A"], b["B"]); n = len(b["D"])
    C0, _, pooled0 = run(x)
    base = score(b, C0, pooled0, ds)
    print(f"ds {ds} baseline: valid-ish on_path {base['on_path']:.2f} probe reads source {base['probe_reads_source']:.2f}", flush=True)
    for t_int in ((2, 3) if FAST else (1, 2, 3)):
        Q, Qr = subspace(t_int), subspace(t_int, random=True, seed=t_int)
        for dt in [d for d in (2, 3, 4, 5, 6, 7, 8) if d != ds]:
            # donors: real pairs at distance dt that share A with the test pairs
            donors = S.sample(n, "test_heldout_G", rng, dist_mode="uniform", min_d=dt, max_d=dt)
            G = cube2.relative(donors["A"][:n], donors["B"][:n])      # displacement at distance dt
            Bd = cube2.compose(b["A"], G).astype(np.uint8)
            _, hs_d, _ = run(x_of(b["A"], Bd))
            for kind in ("mean_shift", "interchange"):
                for space, QQ in (("distance", Q), ("random", Qr)):
                    for alpha in (((2.0,) if FAST else (0.5, 1.0, 2.0)) if kind == "mean_shift" else (1.0,)):
                        def fn(h, QQ=QQ, alpha=alpha, kind=kind):
                            hp = h[:, POS].reshape(n, -1)
                            if kind == "mean_shift":
                                dlt = (mu[t_int][dt] - mu[t_int][ds]).reshape(-1)
                                if space == "random":       # same size of change in a random subspace
                                    proj = QQ @ (QQ.T @ torch.randn_like(dlt))
                                    dlt_s = (Q @ (Q.T @ dlt)).norm()
                                    shift = proj / proj.norm() * dlt_s
                                else:
                                    shift = QQ @ (QQ.T @ dlt)
                                hp = hp + alpha * shift[None]
                            else:
                                donor = hs_d[t_int][:, POS].reshape(n, -1)
                                hp = hp - (hp @ QQ) @ QQ.T + (donor @ QQ) @ QQ.T
                            h = h.clone(); h[:, POS] = hp.reshape(n, len(POS), -1)
                            return h
                        C, _, pooled = run(x, t_int, fn)
                        r = score(b, C, pooled, dt)
                        row = {"ds": ds, "pass": t_int + 1, "dt": dt, "kind": kind, "space": space,
                               "alpha": alpha, "changed": float((C != C0).any(1).mean()), **r}
                        res["rows"].append(row)
                        print(f"ds {ds} p{t_int+1} ->{dt} {kind:11s} {space:8s} a{alpha}: changed {row['changed']:.2f} "
                              f"legal {r['legal']:.2f} on_path {r['on_path']:.2f} dAC=dt/2 {r['d_AC_target_half']:.2f} "
                              f"probe->dt {r['probe_reads_target']:.2f} probe->ds {r['probe_reads_source']:.2f}", flush=True)
    json.dump(res, open(sys.argv[2], "w"), indent=1)
