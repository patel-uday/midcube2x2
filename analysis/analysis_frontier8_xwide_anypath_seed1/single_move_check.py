# Which held-out single-move displacements does a checkpoint fail on, and what does it output?
from pathlib import Path
import sys, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code" / "cube2mid_v12"))
import cube2, midpoint_data as md, midpoint_model as mm
torch.set_num_threads(2)
T = cube2.DistanceTable(verbose=False); S = md.PairSampler(T)
d1 = np.flatnonzero(T.dist == 1)
print("D1 elements:", len(d1), "buckets:", S.bucket[d1].tolist())
pool = S._pool(md.TRAIN_BUCKETS)
for ck_path in sys.argv[1:]:
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    m = mm.MidpointTransformer(mm.ModelConfig(**ck["model_cfg"])); m.load_state_dict(ck["model"]); m.eval()
    rng = np.random.default_rng(5)
    print("==", ck_path.split('/')[-1])
    for gi in d1:
        G = T.perms[gi]
        A = T.perms[pool[rng.integers(0, len(pool), 200)]]
        B = cube2.compose(A, np.broadcast_to(G, A.shape).copy())
        assert (T.pair_distance(A, B) == 1).all()
        with torch.no_grad():
            x = torch.from_numpy(mm.encode_inputs(cube2.perms_to_color_ids(A), cube2.perms_to_color_ids(B)))
            logits, _ = m(x)
        P, ok = mm.colors_to_perms(logits.argmax(-1).numpy().astype(np.uint8))
        okm = np.asarray(ok, bool)
        valid = np.zeros(len(A), bool)
        if okm.any():
            v = cube2.verify_midpoints(T, A[okm], B[okm], P[okm])["midpoint"]
            valid[okm] = np.asarray(v, bool)
        cA = (P == A).all(1) & okm; cB = (P == B).all(1) & okm
        dA = np.full(len(A), -1); 
        if okm.any(): dA[okm] = T.pair_distance(A[okm], P[okm])
        print(f"  move idx {gi} bucket {S.bucket[gi]}: valid {valid.mean():.3f} legal {okm.mean():.3f} =A {cA.mean():.3f} =B {cB.mean():.3f}  dist(A,out) counts {np.bincount(dA+1).tolist()}")
