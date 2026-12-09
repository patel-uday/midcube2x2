"""analysis_checks63.py -- free CPU checks asked for by the independent review (tracker #63).

Part A (every model): on never-seen displacements (test_heldout_G), per distance D:
  * valid rate with a 95% bootstrap CI that resamples displacements (cluster bootstrap),
    next to the Wilson interval; number of distinct displacements;
  * legality rate (output is a real cube state) and on-path rate;
  * per-pair probe vs answer: a linear probe on the last pass (trained on training pairs,
    same pooled features as analysis_steering2.py) either reads D correctly or not;
    P(valid | probe right) vs P(valid | probe wrong).
Part B (MODE=B): interchange control matched in size. In analysis_steering2.py the random
  4-dim interchange changes the state far less than the distance-subspace interchange,
  because random directions carry little variance. Two matched controls are added:
  * random_scaled: random-subspace interchange, rescaled per pair to the same norm as the
    distance-subspace interchange;
  * pca_other: interchange in the next 4 principal directions of the activations that are
    orthogonal to the distance subspace (high-variance directions that do not carry distance).
Usage: python analysis_checks63.py CKPT OUT.json   (env: MODE=A|B, N=pairs per D, DS=list)
"""
import json, os, sys, time
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cube2, midpoint_data as md_, midpoint_model as mm  # noqa: E402

torch.set_num_threads(int(os.environ.get("THREADS", "2")))
MODE = os.environ.get("MODE", "A")
N = int(os.environ.get("N", "800"))
t0 = time.time()
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
model = mm.MidpointTransformer(mm.ModelConfig(**ck["model_cfg"])); model.load_state_dict(ck["model"]); model.eval()
L = model.cfg.n_loops
T = cube2.DistanceTable(verbose=False)
S = md_.PairSampler(T)
rng = np.random.default_rng(2026)
POS = torch.tensor([24] + list(range(49, 73)))


def x_of(A, B):
    return torch.from_numpy(mm.encode_inputs(cube2.perms_to_color_ids(A), cube2.perms_to_color_ids(B)))


@torch.no_grad()
def run(A, B, t_int=None, fn=None, keep=False, bs=400):
    outs, pooled, hs_all = [], [], []
    for i in range(0, len(A), bs):
        x = x_of(A[i:i+bs], B[i:i+bs])
        h = model.tok(x) + (model.facelet(model.fac_ids) + model.segment(model.seg_ids))[None]
        hs = []
        for t in range(L):
            h = model.enc(h + model.loop_emb.weight[t][None, None])
            if t == t_int and fn is not None:
                h = fn(h, slice(i, i + bs))
            if keep:
                hs.append(h[:, POS].reshape(len(x), -1))
        z = model.norm(h)
        pooled.append(torch.cat([z[:, 24], z[:, 49:].mean(1)], 1).numpy())
        outs.append(model.head(z[:, 49:]).argmax(-1).numpy())
        if keep:
            hs_all.append(hs)
    hs_cat = [torch.cat([hb[t] for hb in hs_all]) for t in range(L)] if keep else None
    return np.concatenate(outs), np.concatenate(pooled), hs_cat


def score(A, B, D, C):
    P, ok = mm.colors_to_perms(C)
    v = cube2.verify_midpoints(T, A, B, P)
    legal = ok & v["legal"]
    Pz = np.where(legal[:, None], P, A)
    dac, dcb = T.pair_distance(A, Pz), T.pair_distance(Pz, B)
    on = legal & (dac + dcb == D)
    valid = on & (np.abs(dac - dcb) <= 1)
    return legal, on, valid, dac


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


def cluster_boot(vals, keys, B=2000):
    u, inv = np.unique(keys, return_inverse=True)
    s = np.bincount(inv, weights=vals); c = np.bincount(inv)
    br = np.random.default_rng(1)
    est = []
    for _ in range(B):
        idx = br.integers(0, len(u), len(u))
        est.append(s[idx].sum() / c[idx].sum())
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5)), int(len(u))


def by_d(split, n_per, dmax=11):
    out = {}
    for d in range(1, dmax + 1):
        b = S.sample(n_per, split, rng, dist_mode="uniform", min_d=d, max_d=d)
        out[d] = (b["A"], b["B"])
    return out


res = {"ckpt": os.path.basename(sys.argv[1]), "width": ck["model_cfg"].get("d_model"), "passes": L, "mode": MODE}

if MODE == "A":
    DS = [int(v) for v in os.environ.get("DS", "3,4,5,6,7,8,9").split(",")]
    train = by_d("train", 400)
    Ptr, ytr = [], []
    for d, (A, B) in train.items():
        _, pl, _ = run(A, B); Ptr.append(pl); ytr.append(np.full(len(pl), d))
    probe = LogisticRegression(max_iter=2000).fit(np.concatenate(Ptr), np.concatenate(ytr))
    res["rows"] = []
    for D in DS:
        b = S.sample(N, "test_heldout_G", rng, dist_mode="uniform", min_d=D, max_d=D)
        A, B = b["A"], b["B"]
        C, pl, _ = run(A, B)
        legal, on, valid, _ = score(A, B, D, C)
        keys = cube2.perm_keys(cube2.relative(A, B))
        pr = probe.predict(pl) == D
        lo, hi, nu = cluster_boot(valid.astype(float), keys)
        wl, wh = wilson(int(valid.sum()), len(valid))
        row = {"D": D, "n": int(len(A)), "distinct_displacements": nu,
               "valid": float(valid.mean()), "boot95": [lo, hi], "wilson95": [wl, wh],
               "legal": float(legal.mean()), "on_path": float(on.mean()),
               "probe_right": float(pr.mean()),
               "valid_given_probe_right": float(valid[pr].mean()) if pr.any() else None,
               "valid_given_probe_wrong": float(valid[~pr].mean()) if (~pr).any() else None,
               "n_probe_right": int(pr.sum()), "n_probe_wrong": int((~pr).sum())}
        res["rows"].append(row)
        print(f"D{D}: valid {row['valid']:.3f} boot [{lo:.3f},{hi:.3f}] wilson [{wl:.3f},{wh:.3f}] "
              f"distinct {nu}/{len(A)} legal {row['legal']:.3f} probe {row['probe_right']:.2f} "
              f"P(v|probe ok) {row['valid_given_probe_right']} P(v|probe wrong) {row['valid_given_probe_wrong']}",
              flush=True)

else:  # MODE B: size-matched interchange controls
    SOURCES = [int(v) for v in os.environ.get("SRC", "5,6").split(",")]
    PASSES = [int(v) for v in os.environ.get("PASSES", "3,4").split(",")]   # 1-based pass after which we intervene
    TARGETS = [int(v) for v in os.environ.get("DT", "3,4,8").split(",")]
    n = int(os.environ.get("NB", "300"))
    train = by_d("train", 300)
    mu = {t: {} for t in range(L)}; Hcat = {t: [] for t in range(L)}
    for d, (A, B) in train.items():
        _, _, hs = run(A, B, keep=True)
        for t in range(L):
            mu[t][d] = hs[t].mean(0); Hcat[t].append(hs[t])
    subs = {}
    for p in PASSES:
        t = p - 1
        M = torch.stack([mu[t][d] for d in range(1, 12)]); M = M - M.mean(0)
        Q = torch.linalg.svd(M, full_matrices=False)[2][:4].T                     # distance subspace
        H = torch.cat(Hcat[t]); H = H - H.mean(0)
        H_perp = H - (H @ Q) @ Q.T
        Qo = torch.linalg.svd(H_perp, full_matrices=False)[2][:4].T              # top other-variance dirs
        g = torch.from_numpy(np.random.default_rng(p).standard_normal((Q.shape[0], 4)).astype(np.float32))
        Qr = torch.linalg.qr(g)[0]
        var = lambda QQ: float(((H @ QQ) ** 2).sum(1).mean())
        subs[p] = (Q, Qo, Qr)
        res.setdefault("subspace_variance", {})[str(p)] = {"distance": var(Q), "pca_other": var(Qo),
                                                         "random": var(Qr), "total": float((H ** 2).sum(1).mean())}
        print(f"pass {p}: variance in distance {var(Q):.1f}, pca_other {var(Qo):.1f}, random {var(Qr):.2f}, "
              f"total {float((H**2).sum(1).mean()):.1f}", flush=True)
    res["rows"] = []
    for ds in SOURCES:
        b = S.sample(n, "test_heldout_G", rng, dist_mode="uniform", min_d=ds, max_d=ds)
        A, B = b["A"], b["B"]
        C0, _, _ = run(A, B)
        for p in PASSES:
            t = p - 1; Q, Qo, Qr = subs[p]
            for dt in [d for d in TARGETS if d != ds]:
                donors = S.sample(n, "test_heldout_G", rng, dist_mode="uniform", min_d=dt, max_d=dt)
                Bd = cube2.compose(A, cube2.relative(donors["A"][:n], donors["B"][:n])).astype(np.uint8)
                _, _, hs_d = run(A, Bd, keep=True)
                donor = hs_d[t]

                def make(kind):
                    def fn(h, sl):
                        m = h.shape[0]; hp = h[:, POS].reshape(m, -1); dn = donor[sl]
                        d_dist = ((dn - hp) @ Q) @ Q.T
                        if kind == "distance":
                            dl = d_dist
                        elif kind == "random":
                            dl = ((dn - hp) @ Qr) @ Qr.T
                        elif kind == "random_scaled":
                            dr = ((dn - hp) @ Qr) @ Qr.T
                            dl = dr / dr.norm(dim=1, keepdim=True).clamp_min(1e-8) * d_dist.norm(dim=1, keepdim=True)
                        else:  # pca_other
                            dl = ((dn - hp) @ Qo) @ Qo.T
                        h = h.clone(); h[:, POS] = (hp + dl).reshape(m, len(POS), -1)
                        return h
                    return fn
                for kind in ("distance", "random", "random_scaled", "pca_other"):
                    C, _, _ = run(A, B, t_int=t, fn=make(kind))
                    legal, on, valid, dac = score(A, B, ds, C)
                    row = {"ds": ds, "pass": p, "dt": dt, "kind": kind,
                           "changed": float((C != C0).any(1).mean()), "legal": float(legal.mean()),
                           "still_valid": float(valid.mean()),
                           "dAC_eq_target_half": float((legal & (dac == dt // 2)).mean())}
                    res["rows"].append(row)
                    print(f"ds{ds} p{p} ->{dt} {kind:13s} changed {row['changed']:.2f} legal {row['legal']:.2f} "
                          f"still valid {row['still_valid']:.2f} d(A,C)=dt/2 {row['dAC_eq_target_half']:.2f}", flush=True)
                json.dump(res, open(sys.argv[2], "w"), indent=1)

res["minutes"] = (time.time() - t0) / 60
json.dump(res, open(sys.argv[2], "w"), indent=1)
print(f"done in {res['minutes']:.1f} min", flush=True)
