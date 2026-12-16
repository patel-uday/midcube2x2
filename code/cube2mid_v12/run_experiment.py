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
                        dict(curriculum="gated", min_train_d=0, gate_patience=8000, steps=60000,
                             grad_accum=2)),   # a 1,024 batch does not fit a 16 GB T4; same effective batch
    "frontier5":       (dict(d_model=256, n_layers=2, n_heads=8, d_ff=1024, n_loops=5, deep_supervision=True),
                        dict(curriculum="gated", min_train_d=0, gate_patience=8000, steps=60000)),
    "frontier8_small": (dict(d_model=128, n_layers=2, n_heads=4, d_ff=512, n_loops=8, deep_supervision=True),
                        dict(curriculum="gated", min_train_d=0, gate_patience=8000, steps=60000)),
    # step-supervision ablation: run 3a's exact setting, only the final pass supervised
    "frontier8_nosteps": (dict(d_model=256, n_layers=2, n_heads=8, d_ff=1024, n_loops=8, deep_supervision=False),
                          dict(curriculum="gated", min_train_d=0, gate_patience=8000, steps=60000)),
    # "any shortest path" loss: run 3a's setting, but every pass is scored against the closest of
    # up to 4 distinct shortest paths instead of only the canonical (first-move-in-name-order) one
    "frontier8_anypath": (dict(d_model=256, n_layers=2, n_heads=8, d_ff=1024, n_loops=8, deep_supervision=True),
                          dict(curriculum="gated", min_train_d=0, gate_patience=8000, steps=60000,
                               path_samples=4)),
    # v7: 12 passes, otherwise the width-256 any-path setting. Tests whether the wall at 8 is the pass count.
    # grad_accum=2 keeps a 16 GB T4 safe (same effective batch); use EXTRA_ARGS="--grad-accum 1" on L4/A100/H100.
    "frontier12_anypath": (dict(d_model=256, n_layers=2, n_heads=8, d_ff=1024, n_loops=12, deep_supervision=True),
                           dict(curriculum="gated", min_train_d=0, gate_patience=8000, steps=60000,
                                path_samples=4, grad_accum=2)),
    # v8: the width-256 any-path setting with NO curriculum: all distances 0-11 from step 0.
    # Tests whether the wall at 8 is caused by the easy-first gated curriculum.
    "frontier8_anypath_nocurr": (dict(d_model=256, n_layers=2, n_heads=8, d_ff=1024, n_loops=8, deep_supervision=True),
                                 dict(curriculum="none", min_train_d=0, steps=60000, path_samples=4)),
    # v8: label-depth test. Same as frontier8_anypath, but odd-D labels sit ceil(D/2) moves from A
    # (D7: 4 from A instead of 3). If the wall is "no answer 4+ moves from A", D7 collapses here.
    "frontier8_anypath_ceil": (dict(d_model=256, n_layers=2, n_heads=8, d_ff=1024, n_loops=8, deep_supervision=True),
                               dict(curriculum="gated", min_train_d=0, gate_patience=8000, steps=60000,
                                    path_samples=4, mid_round="ceil")),
    # v8: no auxiliary distance head in the loss (reviewer M4): does distance stay linearly readable?
    "frontier8_anypath_nodist": (dict(d_model=256, n_layers=2, n_heads=8, d_ff=1024, n_loops=8, deep_supervision=True),
                                 dict(curriculum="gated", min_train_d=0, gate_patience=8000, steps=60000,
                                      path_samples=4, dist_loss_weight=0.0)),
    # v9: blank-start control. Same as frontier8_anypath (floor labels, step supervision along a path from A),
    # but the output slots start empty instead of as a copy of A. Tests whether the depth-from-A limit comes
    # from the copy of A in the output.
    # v10 (Nov 27): width 1024 (~25M), identical to frontier8_wide_anypath except d_model/d_ff and a
    # larger split for memory (same 1,024 effective batch; accumulation also doubles itself on out-of-memory)
    "frontier8_xwide_anypath": (dict(d_model=1024, n_layers=2, n_heads=8, d_ff=4096, n_loops=8, deep_supervision=True),
                                dict(curriculum="gated", min_train_d=0, gate_patience=8000, steps=60000,
                                     grad_accum=4, path_samples=4)),
    # v11 (Nov 28): waypoint test.  Same as frontier8_anypath, but labels sit min(floor(D/2), 3) moves
    # from A: unchanged up to D7, 3 from A (and D-3 from B) at D8-11.  Valid at D8-11 = d(A,C)=3 on a geodesic.
    "frontier8_anypath_waypoint3": (dict(d_model=256, n_layers=2, n_heads=8, d_ff=1024, n_loops=8, deep_supervision=True),
                                    dict(curriculum="gated", min_train_d=0, gate_patience=8000, steps=60000,
                                         path_samples=4, waypoint=3)),
    # v12 (Dec 9): frontier8_wide_anypath_sched1024_seed0. Width 512 (= frontier8_wide_anypath) but distances unlock at the steps where the
    # width-1024 seed-0 run unlocked them (its history.json): D3 1,000 ... D8 10,500, D9 18,500, D10 26,500,
    # D11 34,500. Asks whether width 1024's earlier, higher-learning-rate D8 unlock explains part of its D8 result.
    "frontier8_wide_anypath_sched1024": (dict(d_model=512, n_layers=2, n_heads=8, d_ff=2048, n_loops=8, deep_supervision=True),
                                         dict(curriculum="gated", min_train_d=0, gate_patience=8000, steps=60000,
                                              grad_accum=2, path_samples=4,
                                              fixed_unlocks=(1000, 1500, 2000, 3000, 5500, 10500, 18500, 26500, 34500))),
    "frontier8_anypath_blank": (dict(d_model=256, n_layers=2, n_heads=8, d_ff=1024, n_loops=8, deep_supervision=True),
                                dict(curriculum="gated", min_train_d=0, gate_patience=8000, steps=60000,
                                     path_samples=4, out_init="blank")),
    "frontier8_small_anypath": (dict(d_model=128, n_layers=2, n_heads=4, d_ff=512, n_loops=8, deep_supervision=True),
                                dict(curriculum="gated", min_train_d=0, gate_patience=8000, steps=60000,
                                     path_samples=4)),
    # run 3b with the any-path loss: 4x wider (d_model 512, ~6.3M parameters); does width keep moving the wall?
    "frontier8_wide_anypath": (dict(d_model=512, n_layers=2, n_heads=8, d_ff=2048, n_loops=8, deep_supervision=True),
                               dict(curriculum="gated", min_train_d=0, gate_patience=8000, steps=60000,
                                    grad_accum=2, path_samples=4)),
    # width sweep (Nov 21): the any-path setting at width 64 (0.10M) and 192 (0.90M)
    "frontier8_tiny_anypath": (dict(d_model=64, n_layers=2, n_heads=4, d_ff=256, n_loops=8, deep_supervision=True),
                               dict(curriculum="gated", min_train_d=0, gate_patience=8000, steps=60000,
                                    path_samples=4)),
    "frontier8_mid_anypath": (dict(d_model=192, n_layers=2, n_heads=8, d_ff=768, n_loops=8, deep_supervision=True),
                              dict(curriculum="gated", min_train_d=0, gate_patience=8000, steps=60000,
                                   path_samples=4)),
    # focused fine-tuning on one distance, starting from a trained model (--init-ckpt);
    # long_d8 = run 3a's model trained on distance 8 with 25% replay of distances 0-7
    "long_d8": None,
    "control_pancake": None,   # control puzzle: pancake n=10 (experiments.control_sn, puzzle="pancake")
    "control_pancake_looped": None,   # same puzzle, the cube's looped 8-pass design with step supervision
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


def run_pancake(args, work, device, gpu, say):
    """Control puzzle: same direct Transformer as the adjacent-swap control, on the
    pancake puzzle (n=10, prefix reversals; 3,628,800 states, diameter 11)."""
    import shutil
    torch.manual_seed(args.seed)
    steps = args.steps or (400 if args.quick else 30000)
    ckpt_dir = os.path.join(work, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    last = os.path.join(ckpt_dir, "last.pt")
    say(f"{'resuming' if os.path.exists(last) else 'starting'} {args.preset} on {gpu}: "
        f"{steps:,} steps; results in {work}")
    t0 = time.time()
    looped = args.preset == "control_pancake_looped"
    res = xp.control_sn(device, work, n=10, steps=steps, quick=args.quick, puzzle="pancake",
                        ckpt=last, notify=say, looped=looped, accum=args.grad_accum or 1)
    shutil.copyfile(last, os.path.join(ckpt_dir, "best.pt"))
    res["hours_this_session"] = (time.time() - t0) / 3600
    res["gpu"] = gpu
    with open(os.path.join(work, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(work, "history.json"), "w") as f:
        json.dump(res["evals"], f, indent=1)
    L = [f"{args.preset} seed {args.seed}: pancake n=10, {res['states']:,} states, diameter {res['max_d']}, "
         f"model {res['n_params']:,} parameters, {steps:,} steps, {gpu}",
         "states per distance: " + " ".join(f"{d}:{c}" for d, c in enumerate(res["distance_counts"]))]
    for k in ("test_iid/uniform", "test_heldout_G/uniform", "test_heldout_states/uniform",
              "test_iid/natural", "test_heldout_G/natural", "test_heldout_states/natural"):
        L.append(f"{k:30s} valid {res[k]['valid']:.4f}  legal {res[k]['legal']:.4f}  "
                 f"exact distance {res[k]['dist_exact']:.4f}")
    L.append("by distance, valid midpoint (iid / heldout_G / heldout_states, uniform):")
    for d in range(res["max_d"] + 1):
        row = [res[s]["by_distance"].get(str(d), {}).get("valid", float("nan"))
               for s in ("test_iid/uniform", "test_heldout_G/uniform", "test_heldout_states/uniform")]
        L.append(f"  D={d:2d}  " + "  ".join(f"{v:.3f}" for v in row))
    if "per_pass" in res:
        L.append("valid midpoint after each pass 1..8, unseen displacements:")
        for d, row in res["per_pass"].items():
            L.append(f"  D={int(d):2d}  " + " ".join(f"{p['valid']:.2f}" for p in row))
        L.append("linear probe of d(A,B) after each pass, unseen displacements (overall):  " +
                 " ".join(f"{p['overall']:.2f}" for p in res["probe"]))
        L.append("  after the last pass by distance: " +
                 " ".join(f"{d}:{v:.2f}" for d, v in res["probe"][-1]["by_d"].items()))
    summary = "\n".join(L)
    with open(os.path.join(work, "summary.txt"), "w") as f:
        f.write(summary)
    print(summary)
    hg = res["test_heldout_G/uniform"]["by_distance"]
    say("FINISHED. Unseen-displacement valid by distance: " +
        " ".join(f"{d}:{v['valid']:.2f}" for d, v in hg.items()) + f" | files in {work}")
    print(f"RUN COMPLETE {work}", flush=True)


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
    ap.add_argument("--init-ckpt", default=None, help="long_d* presets: the trained model to start from")
    ap.add_argument("--steps", type=int, default=None, help="override the number of training steps")
    ap.add_argument("--grad-accum", type=int, default=None,
                    help="split each batch into this many parts (same results, less GPU memory; for small GPUs)")
    args = ap.parse_args()

    run_name = f"{args.preset}_seed{args.seed}" + ("_quick" if args.quick else "")
    work = os.path.join(args.base, run_name)
    os.makedirs(work, exist_ok=True)
    say = Notifier(args.slack_webhook_file, run_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    if args.preset in ("control_pancake", "control_pancake_looped"):
        run_pancake(args, work, device, gpu, say)
        return

    table = cube2.DistanceTable(verbose=False)
    table.check()
    sampler = md_.PairSampler(table)
    eval_sets = md_.make_eval_sets(sampler, 2000 if args.quick else 20000, seed=12345)
    for v in eval_sets.values():
        md_.verify_dataset(table, {k: x for k, x in v.items() if k != "moves"})

    if args.preset.startswith("long_d"):
        K = int(args.preset[len("long_d"):])
        init = args.init_ckpt or os.path.join(args.base, "init", "frontier8_seed0_best.pt")
        if not os.path.exists(init):
            raise FileNotFoundError(f"starting model not found: {init} (pass --init-ckpt)")
        steps = args.steps or (60 if args.quick else 30000)
        ckpt_dir = os.path.join(work, "checkpoints")
        resumed = os.path.exists(os.path.join(ckpt_dir, "last.pt"))
        say(f"{'resuming' if resumed else 'starting'} long_d{K} on {gpu}: model from {init}, "
            f"{steps:,} steps on distance {K} with 25% replay of 0-{K-1}; results in {work}")
        t_train = time.time()
        model, _, _ = xp.long_dk(table, sampler, eval_sets, device, work, init, target_d=K, steps=steps,
                                 batch_size=args.batch_size, eval_every=20 if args.quick else 1000,
                                 probe_every=40 if args.quick else 5000, quick=args.quick, notify=say)
        say(f"training finished ({(time.time() - t_train) / 3600:.1f} h this session); testing")
    else:
        mkw, tkw = PRESETS[args.preset]
        tkw = dict(tkw)
        steps = args.steps or tkw.pop("steps", 30000)
        tkw.pop("steps", None)
        patience = tkw.pop("gate_patience", 3000)
        if args.quick:
            mkw = {**mkw, "d_model": 128, "n_heads": 4, "d_ff": 512}
        mcfg = mm.ModelConfig(**mkw)
        torch.manual_seed(args.seed)
        model = mm.MidpointTransformer(mcfg).to(device)
        if args.quick and tkw.get("fixed_unlocks"):   # v12: shrink the schedule to the 300-step quick run
            tkw = {**tkw, "fixed_unlocks": tuple(max(1, round(u * 300 / steps)) for u in tkw["fixed_unlocks"])}
        tcfg = mm.TrainConfig(steps=300 if args.quick else steps, batch_size=args.batch_size, seed=args.seed,
                              eval_every=100 if args.quick else 2000, gate_every=50 if args.quick else 500,
                              gate_patience=100 if args.quick else patience,
                              ckpt_dir=os.path.join(work, "checkpoints"), **tkw)
        if args.grad_accum:
            tcfg.grad_accum = args.grad_accum
        last = os.path.join(tcfg.ckpt_dir, "last.pt")

        if args.speed_test:
            import shutil
            import tempfile
            sp = os.path.join(tempfile.gettempdir(), "midcube_speedtest")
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
        ckpt_dir = tcfg.ckpt_dir

    ck = torch.load(os.path.join(ckpt_dir, "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    mm.set_out_init((ck.get("train_cfg") or {}).get("out_init", "A")); cube2.WAYPOINT_K = (ck.get("train_cfg") or {}).get("waypoint", 0)   # v9: test with the training input format
    model.eval()
    results = {"run": run_name, "best_step": ck["step"], "model_cfg": ck["model_cfg"],
               "train_cfg": ck["train_cfg"], "curriculum": ck.get("train_state", {}),
               "n_params": model.n_params()}
    res_path = os.path.join(work, "results.json")
    # A rerun after a crash in testing reuses the test stages that already finished for this
    # same checkpoint (testing is deterministic, so the numbers are identical) instead of
    # repeating an hour of GPU work.
    done = {}
    if os.path.exists(res_path):
        try:
            old = json.load(open(res_path))
            if old.get("best_step") == results["best_step"]:
                done = old
        except Exception:  # noqa: BLE001
            done = {}
    def _int_keys(r):
        if isinstance(r, dict) and isinstance(r.get("per_distance"), dict):
            r["per_distance"] = {int(k): v for k, v in r["per_distance"].items()}
        return r

    def save():
        with open(res_path, "w") as f:
            json.dump(results, f, indent=1)

    test_keys = [k for k in eval_sets if not k.startswith("val/")]
    if all(k in done for k in test_keys):
        for k in test_keys:
            results[k] = _int_keys(done[k])
        say("test sets already evaluated for this checkpoint -- reusing them")
    else:
        masks = {}
        for k in test_keys:
            r, ok = mm.evaluate(model, table, eval_sets[k], device, return_ok=True)
            results[k], masks[k] = r, ok
        save()
        np.savez_compressed(os.path.join(work, "per_pair_correct.npz"), **masks)
    if "legal_projection" in done:
        results["legal_projection"] = done["legal_projection"]
        say("legal projection already done for this checkpoint -- reusing it")
    else:
        results["legal_projection"] = xp.legal_projection(model, table, eval_sets, device, quick=args.quick)
    save()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    prev = args.prev_results or os.path.join(args.base, "looped_deep_seed0", "results.json")
    if os.path.exists(prev):
        r2 = json.load(open(prev))
        results["previous_results"] = prev
        results["vs_previous"] = {s: {d: [r2.get(s, {}).get("per_distance", {}).get(str(d), {}).get("valid_midpoint"),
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
        slice_table = sub
    else:
        slice_table = table
    # Batch size only changes speed, never the answers. Deeper models (8 passes) can run a
    # 16 GB T4 out of memory at 8192, so step down until it fits.
    ex = None
    for bs in ((8192, 4096, 2048, 1024) if device.type == "cuda" else (512,)):  # CPU: small batches, RAM-safe
        try:
            ex = mm.exhaustive_slice(model, slice_table, device, batch_size=bs)
            break
        except RuntimeError as e:  # torch.cuda.OutOfMemoryError is a RuntimeError
            if "out of memory" not in str(e).lower():
                raise
            say(f"exhaustive slice: GPU out of memory at batch {bs}, retrying smaller")
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if ex is None:
        raise RuntimeError("exhaustive slice ran out of GPU memory even at batch 1024")
    results["exhaustive_slice_A_solved"] = ex
    if args.preset.startswith("long_d") and "probe" not in results:
        results["probe"] = xp.probe(model, table, sampler, device, quick=args.quick)
    save()

    L = [f"run {run_name}  params {model.n_params():,}  best checkpoint step {results['best_step']}",
         f"curriculum unlocks: {results['curriculum'].get('unlocks', 'n/a')}"]
    for e in results["curriculum"].get("evals", []):
        L.append("  train eval " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                                             for k, v in e.items()))
    if "vs_previous" in results:
        L.append(f"previous run ({results['previous_results']}) -> this run, unseen displacements: " + " ".join(
            f"{d}:{(a if a is not None else float('nan')):.2f}->{b:.2f}"
            for d, (a, b) in results["vs_previous"]["test_heldout_G/uniform"].items() if b is not None))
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
