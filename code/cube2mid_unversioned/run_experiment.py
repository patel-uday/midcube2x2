"""
run_experiment.py -- run one midcube2x2 training preset end to end, without a
notebook.  Same steps as midcube2x2_run3_colab.ipynb: build and check the
distance table, make the test sets, train (resuming from the last checkpoint),
test every prediction exactly, legal-output projection, comparison with run 2,
exhaustive slice, summary.  Progress goes to stdout and, if a Slack webhook is
given, to Slack.

Usage (on a Colab GPU runtime, code files in the same folder):
    python run_experiment.py --preset frontier8 --seed 0 \
        --base /content/drive/MyDrive/midcube2x2 --slack-webhook-file /content/slack_webhook
    python run_experiment.py --preset frontier8 --quick      # 10-minute smoke test

The last line printed is RUN COMPLETE <folder> when everything finished.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import urllib.request

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cube2                      # noqa: E402
import experiments as xp          # noqa: E402
import midpoint_data as md_       # noqa: E402
import midpoint_model as mm       # noqa: E402

PRESETS = {
    "baseline":    (dict(d_model=256, n_layers=6, n_heads=8, d_ff=1024),
                    dict(curriculum="linear", min_train_d=1)),
    "gated":       (dict(d_model=256, n_layers=6, n_heads=8, d_ff=1024),
                    dict(curriculum="gated", min_train_d=0)),
    "looped_deep": (dict(d_model=256, n_layers=2, n_heads=8, d_ff=1024, n_loops=5, deep_supervision=True),
                    dict(curriculum="gated", min_train_d=0)),
    "frontier8":       (dict(d_model=256, n_layers=2, n_heads=8, d_ff=1024, n_loops=8, deep_supervision=True),
                        dict(curriculum="gated", min_train_d=0, gate_patience=8000, steps=60000)),
    "frontier8_wide":  (dict(d_model=512, n_layers=2, n_heads=8, d_ff=2048, n_loops=8, deep_supervision=True),
                        dict(curriculum="gated", min_train_d=0, gate_patience=8000, steps=60000)),
    "frontier5":       (dict(d_model=256, n_layers=2, n_heads=8, d_ff=1024, n_loops=5, deep_supervision=True),
                        dict(curriculum="gated", min_train_d=0, gate_patience=8000, steps=60000)),
    "frontier8_small": (dict(d_model=128, n_layers=2, n_heads=4, d_ff=512, n_loops=8, deep_supervision=True),
                        dict(curriculum="gated", min_train_d=0, gate_patience=8000, steps=60000)),
}


class Notifier:
    """Prints every message; also posts it to a phone/chat if a URL is set
    (ntfy.sh topic, Slack incoming webhook or Discord webhook).
    Network failures never stop training."""

    def __init__(self, webhook_file: str | None, tag: str):
        self.url, self.tag = None, tag
        if webhook_file and os.path.exists(webhook_file):
            self.url = open(webhook_file).read().strip() or None

    def __call__(self, msg: str):
        line = f"[{self.tag}] {msg}"
        print(line, flush=True)
        if not self.url:
            return
        try:
            if "hooks.slack.com" in self.url:          # Slack incoming webhook
                body, hdr = json.dumps({"text": line}).encode(), {"Content-Type": "application/json"}
            elif "discord.com/api/webhooks" in self.url:  # Discord webhook
                body, hdr = json.dumps({"content": line}).encode(), {"Content-Type": "application/json"}
            else:                                      # ntfy (https://ntfy.sh/<topic>) or any plain-text endpoint
                body, hdr = line.encode(), {"Title": "midcube2x2"}
            req = urllib.request.Request(self.url, data=body, headers=hdr)
            urllib.request.urlopen(req, timeout=10).read()
        except Exception as e:  # noqa: BLE001
            print(f"(slack post failed: {e})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="frontier8", choices=sorted(PRESETS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base", default="/content/drive/MyDrive/midcube2x2",
                    help="results folder root (a mounted Google Drive path keeps them safe)")
    ap.add_argument("--prev-results", default=None,
                    help="results.json of run 2 for the comparison (default: <base>/looped_deep_seed0/results.json)")
    ap.add_argument("--slack-webhook-file", default=None)
    ap.add_argument("--quick", action="store_true", help="tiny smoke test")
    ap.add_argument("--batch-size", type=int, default=1024, help="only change for CPU testing")
    ap.add_argument("--speed-test", action="store_true", help="only time 220 steps and print the estimate")
    args = ap.parse_args()

    run_name = f"{args.preset}_seed{args.seed}" + ("_quick" if args.quick else "")
    work = os.path.join(args.base, run_name)
    os.makedirs(work, exist_ok=True)
    say = Notifier(args.slack_webhook_file, run_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    table = cube2.DistanceTable(verbose=False)
    table.check()
    sampler = md_.PairSampler(table)
    eval_sets = md_.make_eval_sets(sampler, 2000 if args.quick else 20000, seed=12345)
    for v in eval_sets.values():
        md_.verify_dataset(table, {k: x for k, x in v.items() if k != "moves"})

    mkw, tkw = PRESETS[args.preset]
    tkw = dict(tkw)
    steps = tkw.pop("steps", 30000)
    patience = tkw.pop("gate_patience", 3000)
    if args.quick:
        mkw = {**mkw, "d_model": 128, "n_heads": 4, "d_ff": 512}
    mcfg = mm.ModelConfig(**mkw)
    torch.manual_seed(args.seed)
    model = mm.MidpointTransformer(mcfg).to(device)
    tcfg = mm.TrainConfig(steps=300 if args.quick else steps, batch_size=args.batch_size, seed=args.seed,
                          eval_every=100 if args.quick else 2000, gate_every=50 if args.quick else 500,
                          gate_patience=100 if args.quick else patience,
                          ckpt_dir=os.path.join(work, "checkpoints"), **tkw)
    last = os.path.join(tcfg.ckpt_dir, "last.pt")

    if args.speed_test:
        import shutil
        sp = "/tmp/midcube_speedtest"
        shutil.rmtree(sp, ignore_errors=True)
        cfg = mm.TrainConfig(**{**tcfg.__dict__, "steps": 220, "eval_every": 10 ** 9, "gate_every": 10 ** 9,
                                "log_every": 10 ** 9, "ckpt_dir": sp + "/checkpoints"})
        t0 = time.time()
        mm.train(mm.MidpointTransformer(mcfg).to(device), table, sampler,
                 {"val/uniform": {k: v[:256] for k, v in eval_sets["val/uniform"].items()}}, cfg, device)
        sec = (time.time() - t0) / 220
        say(f"SPEED TEST on {gpu}: {sec:.3f} s/step -> {tcfg.steps:,} steps = about "
            f"{sec * tcfg.steps / 3600 * 1.08:.1f} h ({model.n_params():,} parameters)")
        shutil.rmtree(sp, ignore_errors=True)
        print("RUN COMPLETE speed-test")
        return

    resumed = os.path.exists(last)
    say(f"{'resuming' if resumed else 'starting'} on {gpu}: {model.n_params():,} parameters, "
        f"{mcfg.n_loops} passes, {tcfg.steps:,} steps, patience {tcfg.gate_patience:,}; results in {work}")
    t_train = time.time()
    mm.train(model, table, sampler, eval_sets, tcfg, device, resume=last, notify=say)
    say(f"training finished ({(time.time() - t_train) / 3600:.1f} h this session); testing")

    ck = torch.load(os.path.join(tcfg.ckpt_dir, "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    results = {"run": run_name, "best_step": ck["step"], "model_cfg": ck["model_cfg"],
               "train_cfg": ck["train_cfg"], "curriculum": ck.get("train_state", {}),
               "n_params": model.n_params()}

    def save():
        with open(os.path.join(work, "results.json"), "w") as f:
            json.dump(results, f, indent=1)

    masks = {}
    for k, data in eval_sets.items():
        if k.startswith("val/"):
            continue
        r, ok = mm.evaluate(model, table, data, device, return_ok=True)
        results[k], masks[k] = r, ok
    save()
    np.savez_compressed(os.path.join(work, "per_pair_correct.npz"), **masks)
    results["legal_projection"] = xp.legal_projection(model, table, eval_sets, device, quick=args.quick)
    save()

    prev = args.prev_results or os.path.join(args.base, "looped_deep_seed0", "results.json")
    if os.path.exists(prev):
        r2 = json.load(open(prev))
        results["vs_run2"] = {s: {d: [r2[s]["per_distance"].get(str(d), {}).get("valid_midpoint"),
                                      results[s]["per_distance"].get(d, {}).get("valid_midpoint")]
                                  for d in range(1, 12)}
                              for s in ("test_iid/uniform", "test_heldout_G/uniform", "test_heldout_states/uniform")}
        save()

    if args.quick:
        class _Sub:  # small slice for the smoke test
            pass
        sub = _Sub()
        sub.perms, sub.dist = table.perms[::60], table.dist[::60]
        sub.index_of, sub.pair_distance = table.index_of, table.pair_distance
        ex = mm.exhaustive_slice(model, sub, device, batch_size=8192)
    else:
        ex = mm.exhaustive_slice(model, table, device, batch_size=8192)
    results["exhaustive_slice_A_solved"] = ex
    save()

    L = [f"run {run_name}  params {model.n_params():,}  best checkpoint step {results['best_step']}",
         f"curriculum unlocks: {results['curriculum'].get('unlocks', 'n/a')}"]
    for k in ("test_iid/uniform", "test_heldout_G/uniform", "test_heldout_states/uniform",
              "test_iid/natural", "test_heldout_G/natural", "test_heldout_states/natural"):
        L.append(f"{k:30s} valid {results[k]['valid_midpoint']:.4f}  legal {results[k]['legal']:.4f}")
    L.append("by distance (iid / heldout_G / heldout_states, uniform):")
    for d in range(1, 12):
        L.append(f"  D={d:2d}  " + "  ".join(
            f"{results[s]['per_distance'].get(d, {}).get('valid_midpoint', float('nan')):.3f}"
            for s in ("test_iid/uniform", "test_heldout_G/uniform", "test_heldout_states/uniform")))
    for s in ("test_iid/uniform", "test_heldout_G/uniform"):
        L.append(f"projected valid by D ({s}): " + " ".join(
            f"{int(d)}:{v['valid_projected']:.3f}" for d, v in results["legal_projection"][s].items()))
    L.append("exhaustive A=solved, correct by D: " + " ".join(
        f"{d}:{1 - f / n:.3f}" for d, (f, n) in enumerate(zip(ex["failures_by_distance"], ex["pairs_by_distance"])) if n))
    summary = "\n".join(L)
    with open(os.path.join(work, "summary.txt"), "w") as f:
        f.write(summary)
    print(summary)
    hg = results["test_heldout_G/uniform"]["per_distance"]
    say("FINISHED. Unseen-displacement valid by distance: " +
        " ".join(f"{d}:{hg[d]['valid_midpoint']:.2f}" for d in sorted(hg)) + f" | files in {work}")
    print(f"RUN COMPLETE {work}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        msg = traceback.format_exc()
        print(msg, flush=True)
        try:
            ap_tag = next((a for a in sys.argv if not a.startswith("-")), "run")
            Notifier(next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--slack-webhook-file"), None),
                     "midcube2x2")(f"ERROR: {msg.splitlines()[-1]}")
        except Exception:  # noqa: BLE001
            pass
        sys.exit(1)
