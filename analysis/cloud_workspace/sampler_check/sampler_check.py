"""Independent check of the training sampler's actual mixture (C1) and held-out roles (C2)."""
from pathlib import Path as _Path
_MIDCUBE_ROOT = next(p for p in _Path(__file__).resolve().parents if (p / "MANIFEST_runs.csv").exists())
import sys, json, numpy as np
sys.path.insert(0, str(_MIDCUBE_ROOT / 'code/cube2mid_v11'))
import cube2, midpoint_data as md
T = cube2.DistanceTable(verbose=False); S = md.PairSampler(T)
out = {}
def tagged_sample(n, rng, min_d=0, max_d=11, uniform_frac=0.5):
    sb = gb = md.TRAIN_BUCKETS
    state_pool = S._pool(sb); g_by_d = S._g_pool_by_d(gb)
    nonempty = np.array([d for d in range(min_d, max_d + 1) if len(g_by_d[d])])
    g_all = np.concatenate([g_by_d[d] for d in nonempty])
    As, Gs, Tags = [], [], []; need = n
    while need > 0:
        m = int(need * 1.6) + 16
        n_uni = int(round(m * uniform_frac))
        ds = rng.choice(nonempty, n_uni)
        gi_u = np.array([g_by_d[d][rng.integers(len(g_by_d[d]))] for d in ds], dtype=np.int64)
        gi_n = g_all[rng.integers(0, len(g_all), m - n_uni)]
        gi = np.concatenate([gi_u, gi_n]); tag = np.r_[np.ones(n_uni), np.zeros(m - n_uni)]
        A = T.perms[state_pool[rng.integers(0, len(state_pool), m)]]; G = T.perms[gi]
        B = cube2.compose(A, G); keep = np.isin(S.bucket[T.index_of(B)], sb)
        As.append(A[keep]); Gs.append(G[keep]); Tags.append(tag[keep]); need -= int(keep.sum())
    A = np.concatenate(As)[:n]; G = np.concatenate(Gs)[:n]; tag = np.concatenate(Tags)[:n]
    D = T.pair_distance(A, cube2.compose(A, G))
    return tag, D, A, G
for mb in (256, 512, 1024):
    rng = np.random.default_rng(7); tags = []; Ds = []
    for _ in range(40):
        t, D, _, _ = tagged_sample(mb, rng); tags.append(t); Ds.append(D)
    t = np.concatenate(tags); D = np.concatenate(Ds)
    out[f"mb{mb}"] = {"n": int(len(t)), "uniform_share": float(t.mean()), "D8_10_share": float(np.isin(D, [8, 9, 10]).mean())}
    print(mb, out[f"mb{mb}"], flush=True)
# C2: where do training targets (midpoints) and inputs fall?
rng = np.random.default_rng(11); b = S.sample(10240, "train", rng, dist_mode="mix", min_d=0, max_d=11)
bA = S.bucket[T.index_of(b["A"])]; bB = S.bucket[T.index_of(b["B"])]; bC = S.bucket[T.index_of(b["C"])]
G = cube2.compose(cube2.inverse(b["A"]) if hasattr(cube2, "inverse") else None, b["B"]) if False else None
out["roles"] = {"n": 10240, "A_in_b8": int((bA == 8).sum()), "B_in_b8": int((bB == 8).sum()), "C_in_b8": int((bC == 8).sum()), "C_in_b9": int((bC == 9).sum())}
print(out["roles"]); json.dump(out, open(str(_MIDCUBE_ROOT / 'analysis/cloud_workspace/sampler_check/sampler_check.json'), "w"), indent=1)
