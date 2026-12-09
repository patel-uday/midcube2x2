"""How many hidden dimensions does each distance take?

For each model: pooled features after the last pass ([separator token, mean of output slots],
the same features as the distance probe). PCA on training-split pairs; a linear probe
(logistic regression) for d(A,B) on the top-k components, scored on never-seen displacements.
Reported: probe accuracy by distance for each k; k90(d) = the smallest k that reads distance d
at 90% or better; the effective dimension (participation ratio) of the 11 distance-class means.
Usage: python analysis_repdim.py OUT.json CKPT [CKPT ...]"""
import json
import sys

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

import cube2
import experiments as xp
import midpoint_data as md_
import midpoint_model as mm

torch.set_num_threads(8)
dev = torch.device("cpu")
table = cube2.DistanceTable(verbose=False)
S = md_.PairSampler(table)
rng = np.random.default_rng(99)
tr = S.sample(16000, "train", rng, dist_mode="uniform", min_d=1, max_d=11)
te = S.sample(8000, "test_heldout_G", rng, dist_mode="uniform", min_d=1, max_d=11)
KS = [1, 2, 4, 8, 16, 32, 64, 128, 256]


@torch.no_grad()
def last_pass_features(model, data):
    out = []
    for i in range(0, len(data["D"]), 2048):
        sub = {k: v[i:i + 2048] for k, v in data.items()}
        x, _, _ = mm.batch_to_tensors(sub, dev)
        out.append(xp._pass_features(model, x)[-1].numpy())
    return np.concatenate(out)


res = {}
for ck_path in sys.argv[2:]:
    name = ck_path.split("/")[-1].replace("_best.pt", "")
    ck = torch.load(ck_path, map_location=dev, weights_only=False)
    model = mm.MidpointTransformer(mm.ModelConfig(**ck["model_cfg"])).to(dev)
    model.load_state_dict(ck["model"]); model.eval()
    Ftr, Fte = last_pass_features(model, tr), last_pass_features(model, te)
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-5
    Ztr, Zte = (Ftr - mu) / sd, (Fte - mu) / sd
    pca = PCA().fit(Ztr)
    Ptr, Pte = pca.transform(Ztr), pca.transform(Zte)
    # effective dimension of the distance-class means (participation ratio)
    M = np.stack([Ztr[tr["D"] == d].mean(0) for d in range(1, 12)])
    ev = np.linalg.svd(M - M.mean(0), compute_uv=False) ** 2
    pr = float(ev.sum() ** 2 / (ev ** 2).sum())
    rows = {}
    for k in [k for k in KS if k <= Ptr.shape[1]] + ([Ptr.shape[1]] if Ptr.shape[1] not in KS else []):
        clf = LogisticRegression(max_iter=600, C=1.0).fit(Ptr[:, :k], tr["D"])
        pred = clf.predict(Pte[:, :k])
        rows[k] = {str(d): float((pred[te["D"] == d] == d).mean()) for d in range(1, 12)}
    k90 = {}
    for d in range(1, 12):
        ok = [k for k in sorted(rows) if rows[k][str(d)] >= 0.90]
        k90[str(d)] = ok[0] if ok else None
    res[name] = {"width": ck["model_cfg"]["d_model"], "n_features": int(Ptr.shape[1]),
                 "class_mean_participation_ratio": pr,
                 "var_explained_top": [float(v) for v in pca.explained_variance_ratio_[:16]],
                 "probe_by_k": {str(k): v for k, v in rows.items()}, "k90": k90}
    print(name, "width", res[name]["width"], "PR", round(pr, 2), "k90:",
          " ".join(f"{d}:{k}" for d, k in k90.items()), flush=True)
    json.dump(res, open(sys.argv[1], "w"), indent=1)
