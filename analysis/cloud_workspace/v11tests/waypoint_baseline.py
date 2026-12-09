"""Protocol section 3: score ordinary (midpoint-trained) checkpoints under the waypoint rule on a fixed sample.
Sample: 800 unseen-displacement pairs per distance 6-11, seed 4242, saved to waypoint_eval_sample.npz
(created once, before any waypoint-model result, and reused for the waypoint model)."""
from pathlib import Path as _Path
_MIDCUBE_ROOT = next(p for p in _Path(__file__).resolve().parents if (p / "MANIFEST_runs.csv").exists())
import sys, os, json, numpy as np, torch
sys.path.insert(0, str(_MIDCUBE_ROOT / 'code/cube2mid_v11'))
import cube2, midpoint_model as mm, midpoint_data as md
torch.set_num_threads(2)
OUTD = str(_MIDCUBE_ROOT / 'analysis/cloud_workspace/v11tests'); SAMPLE = f"{OUTD}/waypoint_eval_sample.npz"
T = cube2.DistanceTable(verbose=False); S = md.PairSampler(T)
if not os.path.exists(SAMPLE):
    rng = np.random.default_rng(4242); parts = {}
    for D in range(6, 12):
        d = S.sample(800, "test_heldout_G", rng, dist_mode="uniform", min_d=D, max_d=D)
        parts[f"A{D}"], parts[f"B{D}"] = d["A"], d["B"]
    np.savez_compressed(SAMPLE, **parts)
Z = np.load(SAMPLE)
cube2.WAYPOINT_K = 3
out = {}
for ck_path in sys.argv[1:]:
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    m = mm.MidpointTransformer(mm.ModelConfig(**ck["model_cfg"])); m.load_state_dict(ck["model"]); m.eval()
    mm.set_out_init((ck.get("train_cfg") or {}).get("out_init", "A"))
    name = os.path.basename(ck_path); out[name] = {}
    for D in range(6, 12):
        A, B = Z[f"A{D}"], Z[f"B{D}"]; assert (T.pair_distance(A, B) == D).all()
        preds = []
        with torch.no_grad():
            for i in range(0, len(A), 200):
                x = torch.from_numpy(mm.encode_inputs(cube2.perms_to_color_ids(A[i:i+200]), cube2.perms_to_color_ids(B[i:i+200])))
                lg, _ = m(x); preds.append(lg.argmax(-1).numpy().astype(np.uint8))
        P, pok = mm.colors_to_perms(np.concatenate(preds))
        v = cube2.verify_midpoints(T, A, B, P); legal = pok & v["legal"]
        way3 = legal & v["geodesic"] & (v["dAC"] == 3)            # (3, D-3), scored at every D
        ab = {}
        for a, b in zip(v["dAC"][legal], v["dCB"][legal]): ab[f"{a},{b}"] = ab.get(f"{a},{b}", 0) + 1
        out[name][D] = {"n": len(A), "legal": int(legal.sum()), "true_midpoint": int((legal & v["true_midpoint"]).sum()),
                        "waypoint3": int(way3.sum()), "top_ab": sorted(ab.items(), key=lambda kv: -kv[1])[:4]}
        r = out[name][D]
        print(f"{name} D{D}: legal {r['legal']}/800  midpoint {r['true_midpoint']}  waypoint(3,{D-3}) {r['waypoint3']}  top {r['top_ab']}", flush=True)
json.dump(out, open(f"{OUTD}/waypoint_baseline.json", "w"), indent=1)
# how many valid targets per pair at D8: midpoints (4,4) vs 3-from-A waypoints (3,5), first 150 pairs
A, B = Z["A8"][:150], Z["B8"][:150]
nm = [len(cube2.all_midpoints(T, A[i], B[i])[0]) for i in range(150)]
nw = [len(cube2.all_midpoints(T, A[i], B[i], k=3)[0]) for i in range(150)]
print(f"D8 valid targets per pair (150 pairs): midpoints median {np.median(nm):.0f} (mean {np.mean(nm):.1f}), 3-from-A waypoints median {np.median(nw):.0f} (mean {np.mean(nw):.1f})")
