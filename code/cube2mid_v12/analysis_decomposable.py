"""Is distance a sum of simple pieces?  For each puzzle, fit d(e, G) by least squares on
(a) pairwise order indicators [G[i] > G[j]] (inversions are exactly their sum) and
(b) those plus first-order one-hot features (which value sits where).
Samples are uniform over distance; reported on held-out samples: R^2 and the share whose
rounded prediction is the exact distance, overall and per distance.
Usage: python analysis_decomposable.py [n_train] [n_test]"""
import json
import sys

import numpy as np

import cube2
import experiments as xp

rng = np.random.default_rng(0)
N_TR = int(sys.argv[1]) if len(sys.argv) > 1 else 120000
N_TE = int(sys.argv[2]) if len(sys.argv) > 2 else 30000


def feats(P, first_order):
    n = P.shape[1]
    iu = np.triu_indices(n, 1)
    f = [(P[:, iu[0]] > P[:, iu[1]]).astype(np.float32)]
    if first_order:
        oh = np.zeros((len(P), n * n), np.float32)
        oh[np.arange(len(P))[:, None], np.arange(n)[None] * n + P] = 1
        f.append(oh)
    f.append(np.ones((len(P), 1), np.float32))
    return np.concatenate(f, 1)


def fit(P_tr, d_tr, P_te, d_te, first_order):
    X = feats(P_tr, first_order)
    w = np.linalg.lstsq(X, d_tr.astype(np.float64), rcond=None)[0]
    p = feats(P_te, first_order) @ w
    r2 = 1 - ((p - d_te) ** 2).sum() / ((d_te - d_te.mean()) ** 2).sum()
    ex = np.rint(p) == d_te
    return {"r2": float(r2), "exact": float(ex.mean()),
            "exact_by_d": {int(d): float(ex[d_te == d].mean()) for d in np.unique(d_te)}}


def uniform_by_d(pools, n):
    ds = rng.integers(1, len(pools), n)
    return ds, ds


out = {}
# cube: displacements uniform over distance 1..11
t = cube2.DistanceTable(verbose=False)
dist = t.dist_of(t.perms).astype(np.int64) if not hasattr(t, "dists") else t.dists
by_d = [np.flatnonzero(dist == d) for d in range(12)]


def cube_sample(n):
    d = rng.integers(1, 12, n)
    idx = np.array([by_d[k][rng.integers(0, len(by_d[k]))] for k in d])
    return t.perms[idx].astype(np.int64), d


# pancake and adjacent swaps on permutations of 10
pk = xp.PancakePuzzle(10, cache="./analysis-workspace/pancake10_dist.npy", verbose=False)
sw = xp.PermPuzzle(10)


def perm_sample(P, n, maxd):
    d = rng.integers(1, maxd + 1, n)
    G = P.decode(P.random_codes(rng, n, d))
    return G, P.dist(np.tile(np.arange(10), (n, 1)), G)


samples = {"cube": cube_sample, "pancake": lambda n: perm_sample(pk, n, 11),
           "adjacent_swaps": lambda n: perm_sample(sw, n, 45)}
for name, f in samples.items():
    Ptr, dtr = f(N_TR)
    Pte, dte = f(N_TE)
    out[name] = {"pairwise_order": fit(Ptr, dtr, Pte, dte, False),
                 "pairwise_order+first_order": fit(Ptr, dtr, Pte, dte, True)}
    for k, v in out[name].items():
        print(f"{name:15s} {k:28s} R2 {v['r2']:.3f}  exact {v['exact']:.3f}", flush=True)
json.dump(out, open("./analysis-workspace/decomposable.json", "w"), indent=1)
