"""Waypoint protocol section 2 checks for code v11 (CPU, small batches)."""
from pathlib import Path as _Path
_MIDCUBE_ROOT = next(p for p in _Path(__file__).resolve().parents if (p / "MANIFEST_runs.csv").exists())
import sys, os, numpy as np, torch
sys.path.insert(0, str(_MIDCUBE_ROOT / 'code/cube2mid_v11'))
import cube2, midpoint_model as mm, midpoint_data as md
OUT = "/tmp/claude-0/-home-claude/314018dc-d24b-546e-afec-9289b03465a4/scratchpad/v11ck"
T = cube2.DistanceTable(verbose=False); S = md.PairSampler(T)
ok = lambda c, msg: print(("PASS " if c else "FAIL ") + msg) or c
res = []
cube2.WAYPOINT_K = 3
# 1-2 labels at D8-11: legal, (3, D-3)
for D in (8, 9, 10, 11):
    b = S.sample(200, "train", np.random.default_rng(D), dist_mode="uniform", min_d=D, max_d=D)
    v = cube2.verify_midpoints(T, b["A"], b["B"], b["C"])
    res.append(ok(v["legal"].all() and (v["dAC"] == 3).all() and (v["dCB"] == D - 3).all() and (v["D"] == D).all(),
                  f"D{D} labels legal with (dAC, dCB) = (3, {D-3})"))
    # 3 intermediate targets: pass t -> min(t,3) moves, on a shortest path (all 4 sampled paths)
    yr = mm._path_targets(T, b, 8, 4, np.random.default_rng(1), torch.device("cpu"))
    good = True
    for t in range(8):
        for r in range(4):
            P, pok = mm.colors_to_perms(yr[t, r, :, :24].numpy().astype(np.uint8))
            vv = cube2.verify_midpoints(T, b["A"], b["B"], P)
            good &= bool(pok.all() and (vv["dAC"] == min(t + 1, 3)).all() and vv["geodesic"].all())
    res.append(ok(good, f"D{D} pass targets: pass t (1..8) at min(t,3) moves from A, on a shortest path, all 4 paths"))
# 4 D<=7 labels and scoring unchanged
same = True
for D in range(1, 8):
    rA, rB = np.random.default_rng(100 + D), np.random.default_rng(100 + D)
    cube2.WAYPOINT_K = 0; b0 = S.sample(150, "train", rA, dist_mode="uniform", min_d=D, max_d=D)
    cube2.WAYPOINT_K = 3; b3 = S.sample(150, "train", rB, dist_mode="uniform", min_d=D, max_d=D)
    same &= all(np.array_equal(b0[k], b3[k]) for k in ("A", "B", "C", "moves"))
    v3 = cube2.verify_midpoints(T, b3["A"], b3["B"], b3["C"]); same &= bool((v3["midpoint"] == v3["true_midpoint"]).all())
res.append(ok(same, "D1-7: identical pairs, labels, moves and scoring with and without the waypoint setting"))
# 5-6 scoring: (4,4) midpoint rejected by waypoint; (3,5) waypoint accepted, and not a true midpoint
b = S.sample(100, "train", np.random.default_rng(7), dist_mode="uniform", min_d=8, max_d=8)
cube2.WAYPOINT_K = 0; Cm, _, _ = cube2.canonical_midpoints(T, b["A"], b["B"]); cube2.WAYPOINT_K = 3
vm = cube2.verify_midpoints(T, b["A"], b["B"], Cm); vw = cube2.verify_midpoints(T, b["A"], b["B"], b["C"])
res.append(ok((~vm["waypoint"]).all() and (~vm["midpoint"]).all() and vm["true_midpoint"].all(), "D8 (4,4) midpoint: rejected by waypoint scoring, accepted as true midpoint"))
res.append(ok(vw["waypoint"].all() and vw["midpoint"].all() and (~vw["true_midpoint"]).all(), "D8 (3,5) waypoint: accepted by waypoint scoring, rejected as true midpoint"))
# 7 dedup + any-path loss on known examples
lg = torch.full((2, 24, 6), -20.0)
y = torch.zeros((3, 2, 25), dtype=torch.long); y[:, :, :24] = torch.randint(0, 6, (2, 24))
for i in range(2): lg[i, torch.arange(24), y[0, i, :24]] = 20.0
y[1, :, 24] = 1; y[2, :, 24] = 1     # paths 2-3 duplicate path 1 -> masked
l_dup = mm._any_path_loss(lg, y).item()
y2 = y.clone(); y2[1:, :, 24] = 0     # unmasked duplicates would add log 3 / 24
l_nomask = mm._any_path_loss(lg, y2).item()
res.append(ok(abs(l_dup) < 1e-3 and abs(l_nomask + np.log(3) / 24) < 1e-3, f"any-path loss: duplicates masked (loss {l_dup:.4f}; unmasked would be {l_nomask:.4f})"))
mark = mm._path_targets(T, S.sample(64, "train", np.random.default_rng(3), dist_mode="uniform", min_d=8, max_d=8), 8, 4, np.random.default_rng(4), torch.device("cpu"))
dupe_ok = True
for t in range(8):
    for r in range(1, 4):
        for q in range(r):
            same_t = (mark[t, r, :, :24] == mark[t, q, :, :24]).all(-1)
            dupe_ok &= bool((mark[t, r, same_t, 24] == 1).all())
res.append(ok(dupe_ok, "_path_targets marks every repeated target as a duplicate"))
# 8 forward/backward/update, save/reload, equal outputs, resume state
mc = mm.ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=256, n_loops=8, deep_supervision=True)
tc = mm.TrainConfig(steps=6, batch_size=32, eval_every=3, gate_every=3, gate_patience=3, gate_n=32, log_every=3,
                    path_samples=4, waypoint=3, curriculum="gated", min_train_d=0, ckpt_dir=OUT)
ev = md.make_eval_sets(S, 200, seed=5); small = {"val/uniform": {k: v[:64] for k, v in ev["val/uniform"].items()}}
torch.manual_seed(0); model = mm.MidpointTransformer(mc)
w0 = [p.detach().clone() for p in model.parameters()]
mm.train(model, T, S, small, tc, torch.device("cpu"))
changed = any(not torch.equal(a, p) for a, p in zip(w0, model.parameters()))
finite = all(torch.isfinite(p).all() for p in model.parameters())
res.append(ok(changed and finite, "optimizer updates applied; all weights finite"))
ck = torch.load(os.path.join(OUT, "last.pt"), map_location="cpu", weights_only=False)
res.append(ok(ck["train_cfg"]["waypoint"] == 3 and ck["train_cfg"]["out_init"] == "A", "checkpoint stores waypoint=3 and out_init=A"))
batch = S.sample(48, "test_heldout_G", np.random.default_rng(9), dist_mode="uniform", min_d=6, max_d=9)
r1 = mm.evaluate(model, T, batch, torch.device("cpu"))
cube2.WAYPOINT_K = 0; mm.set_out_init("blank")             # scramble globals, then restore from the checkpoint
m2 = mm.MidpointTransformer(mm.ModelConfig(**ck["model_cfg"])); m2.load_state_dict(ck["model"])
mm.set_out_init(ck["train_cfg"].get("out_init", "A")); cube2.WAYPOINT_K = ck["train_cfg"].get("waypoint", 0)
r2 = mm.evaluate(m2, T, batch, torch.device("cpu"))
res.append(ok(r1 == r2, "same batch scores identically before and after reload (settings restored from checkpoint)"))
res.append(ok("true_midpoint" in r2["per_distance"][8] and "waypoint" in r2["per_distance"][8], "per-distance results report true_midpoint and waypoint separately"))
st = ck["train_state"]; res.append(ok(ck["step"] == 6 and "cur_max" in st and "unlocks" in st and "state" in ck["opt"], f"resume state saved: step {ck['step']}, curriculum {st.get('cur_max')}, optimizer state"))
print("NOTE resume restores model, optimizer, step, curriculum and history; the fp16 GradScaler and the data RNG are re-initialised (data RNG reseeded as seed+step), so a resumed run is not an exact replay.")
print(f"{sum(res)}/{len(res)} checks passed")
