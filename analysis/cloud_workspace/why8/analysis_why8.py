"""
analysis_why8.py -- where do a model's answers land at distances 6-9?  (tracker #53)

For each distance D, on pairs with unseen displacements (bucket 9), records for the
answer after every pass:
  legal      : the 24 stickers form a real cube state
  (a, b)     : a = d(A, X), b = d(X, B) for a legal answer X
  on_geo     : a + b == D   (X lies on some shortest A->B path)
  valid      : on_geo and |a - b| <= 1  (a correct midpoint)
  copyA/copyB: X equals A / equals B
  n_mid      : number of valid midpoints of the pair (exact, from the distance table)
Usage: python analysis_why8.py CKPT OUT.json [n_per_d]
"""
import json, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cube2, midpoint_data as md_, midpoint_model as mm  # noqa: E402

torch.set_num_threads(int(os.environ.get("THREADS", "2")))
ckpt, out = sys.argv[1], sys.argv[2]
n_per = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
t0 = time.time()
ck = torch.load(ckpt, map_location="cpu", weights_only=False)
model = mm.MidpointTransformer(mm.ModelConfig(**ck["model_cfg"]))
model.load_state_dict(ck["model"]); model.eval()
L = model.cfg.n_loops
T = cube2.DistanceTable(verbose=False); T.check()
S = md_.PairSampler(T)
rng = np.random.default_rng(777)
res = {"checkpoint": os.path.basename(ckpt), "step": ck.get("step"), "passes": L,
       "width": ck["model_cfg"].get("d_model"), "by_D": {}}


def per_pass(A, B, bs=256):
    outs = []
    with torch.no_grad():
        for i in range(0, len(A), bs):
            x = torch.from_numpy(mm.encode_inputs(cube2.perms_to_color_ids(A[i:i+bs]),
                                                  cube2.perms_to_color_ids(B[i:i+bs])))
            logits, _ = model(x, all_loops=True)
            outs.append(np.stack([l.argmax(-1).numpy().astype(np.uint8) for l in logits]))
    return np.concatenate(outs, axis=1)          # (L, n, 24)


for D in [int(x) for x in os.environ.get("DS", "6,7,8,9").split(",")]:
    d = S.sample(n_per, "test_heldout_G", rng, dist_mode="uniform", min_d=D, max_d=D)
    A, B = d["A"], d["B"]
    assert (T.pair_distance(A, B) == D).all()
    n = len(A)
    n_mid = np.array([len(cube2.all_midpoints(T, A[i], B[i])[0])
                      + (len(cube2.all_midpoints(T, A[i], B[i], k=D // 2 + 1)[0]) if D % 2 else 0)
                      for i in range(n)])
    cols = per_pass(A, B)
    cA, cB = cube2.perms_to_color_ids(A), cube2.perms_to_color_ids(B)
    passes = []
    for t in range(L):
        P, ok = mm.colors_to_perms(cols[t])
        legal = ok & (T.index_of(P) >= 0)
        a = np.full(n, -1); b = np.full(n, -1)
        ix = np.flatnonzero(legal)
        if len(ix):
            a[ix] = T.pair_distance(A[ix], P[ix]); b[ix] = T.pair_distance(P[ix], B[ix])
        on_geo = legal & (a + b == D)
        valid = on_geo & (np.abs(a - b) <= 1)
        copyA = (cols[t] == cA).all(1); copyB = (cols[t] == cB).all(1)
        ab = {}
        for i in ix:
            k = f"{a[i]},{b[i]}"; ab[k] = ab.get(k, 0) + 1
        excess = (a + b - D)[legal]
        passes.append({
            "legal": float(legal.mean()), "valid": float(valid.mean()),
            "on_geodesic": float(on_geo.mean()), "copyA": float(copyA.mean()), "copyB": float(copyB.mean()),
            "mean_a_on_geo": float(a[on_geo].mean()) if on_geo.any() else None,
            "a_hist_on_geo": np.bincount(a[on_geo], minlength=D + 1).tolist(),
            "excess_hist_legal": np.bincount(excess, minlength=5).tolist() if legal.any() else [],
            "ab_top": dict(sorted(ab.items(), key=lambda kv: -kv[1])[:12]),
        })
        if t == L - 1:
            fin = {"valid_by_nmid": {}}
            for lab, m in (("1", n_mid == 1), ("2", n_mid == 2), ("3-5", (n_mid >= 3) & (n_mid <= 5)), ("6+", n_mid >= 6)):
                fin["valid_by_nmid"][lab] = [float(valid[m].mean()) if m.any() else None, int(m.sum())]
    res["by_D"][D] = {"n": n, "n_mid_mean": float(n_mid.mean()), "n_mid_median": float(np.median(n_mid)),
                      "passes": passes, "final": fin}
    f = passes[-1]
    print(f"D{D}: valid {f['valid']:.3f} legal {f['legal']:.3f} on-geo {f['on_geodesic']:.3f} "
          f"copyA {f['copyA']:.2f} | a on geo {f['a_hist_on_geo']} | excess {f['excess_hist_legal']} | "
          f"top (a,b) {list(f['ab_top'].items())[:6]} | {time.time()-t0:.0f}s", flush=True)
    json.dump(res, open(out, "w"), indent=1)
res["minutes"] = (time.time() - t0) / 60
json.dump(res, open(out, "w"), indent=1)
print("done", res["minutes"])
