"""Re-score trained models on a FRESH never-seen test sample (new random seed 20261121, never
used before): unseen displacements and unseen states, 20,000 pairs each, uniform over distance."""
from pathlib import Path as _Path
_MIDCUBE_ROOT = next(p for p in _Path(__file__).resolve().parents if (p / "MANIFEST_runs.csv").exists())
import json, sys, time
import numpy as np, torch
import cube2, midpoint_data as md_, midpoint_model as mm
dev = torch.device("cpu"); torch.set_num_threads(8)
table = cube2.DistanceTable(verbose=False)
S = md_.PairSampler(table); rng = np.random.default_rng(20261121)
sets = {s: S.sample(20000, s, rng, dist_mode="uniform") for s in ("test_heldout_G", "test_heldout_states")}
for v in sets.values():
    md_.verify_dataset(table, {k: x for k, x in v.items() if k != "moves"})
out = {}
for path in sys.argv[1:]:
    name = path.split("/")[-1].replace("_best.pt", "")
    t0 = time.time()
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = mm.MidpointTransformer(mm.ModelConfig(**ck["model_cfg"])).to(dev); m.load_state_dict(ck["model"]); m.eval()
    out[name] = {}
    for s, v in sets.items():
        r = mm.evaluate(m, table, v, dev)
        out[name][s] = {str(d): r["per_distance"][d]["valid_midpoint"] if d in r["per_distance"] else
                        r["per_distance"].get(str(d), {}).get("valid_midpoint") for d in range(1, 12)}
    print(name, f"{time.time()-t0:.0f}s", " ".join(f"{d}:{x:.3f}" for d, x in out[name]["test_heldout_G"].items() if x is not None), flush=True)
    json.dump(out, open(str(_MIDCUBE_ROOT / 'analysis/fresh_test/fresh_test.json'), "w"), indent=1)
