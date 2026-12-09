"""
midpoint_model.py -- a small from-scratch Transformer that maps two sticker
strings to the sticker string of a geodesic midpoint, plus training,
evaluation and export helpers.

Input token sequence (length 73):
    A[0..23]  [SEP]  B[0..23]  A[0..23] (output slots)
Colour tokens 0..5 (U R F D L B), SEP = 6.  Every token also gets a facelet
embedding (shared by A, B and the output slots) and a segment embedding.
The 24 output slots start as a copy of A and are decoded in parallel
(non-autoregressive) into the 24 midpoint stickers -- the output IS a sticker
string, never a move sequence.
An auxiliary head on SEP predicts d(A,B) (diagnostic + mild regulariser).

Looped variant (n_loops > 1): the same block of n_layers is applied n_loops
times (weights shared, plus a per-loop embedding).  With deep_supervision the
output slots after loop t are trained to equal the state reached after
min(t+1, k) moves of the canonical geodesic from A towards B (k = floor(D/2)),
so the final loop outputs the midpoint.  At inference the network is still one
forward pass that outputs the midpoint sticker string -- no moves, no search.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import cube2

SEP, QRY = 6, 7
# v9: what the 24 output slots start as. "A" (default, every earlier run): a copy of A.
# "blank": the unused token QRY in every slot, so the model must write the whole answer.
OUT_INIT = "A"


def set_out_init(mode: str) -> None:
    global OUT_INIT
    if mode not in ("A", "blank"):
        raise ValueError(f"out_init must be 'A' or 'blank', not {mode!r}")
    OUT_INIT = mode
VOCAB = 8
SEQ_LEN = 73
N_DIST_CLASSES = 12


@dataclass
class ModelConfig:
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 1024
    dropout: float = 0.0
    n_loops: int = 1              # >1: weight-shared block applied repeatedly
    deep_supervision: bool = False  # supervise every loop with one path step


class MidpointTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(VOCAB, cfg.d_model)
        # Position = (which facelet, which segment).  Facelet embeddings are
        # SHARED across A, B and the output slots, so "sticker i of A",
        # "sticker i of B" and "output sticker i" start out aligned.
        self.facelet = nn.Embedding(25, cfg.d_model)     # 24 facelets + SEP
        self.segment = nn.Embedding(3, cfg.d_model)      # A, B, output slots
        fac = torch.cat([torch.arange(24), torch.tensor([24]), torch.arange(24), torch.arange(24)])
        seg = torch.cat([torch.zeros(25, dtype=torch.long), torch.ones(24, dtype=torch.long),
                         torch.full((24,), 2, dtype=torch.long)])
        self.register_buffer("fac_ids", fac, persistent=False)
        self.register_buffer("seg_ids", seg, persistent=False)
        layer = nn.TransformerEncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff,
                                           cfg.dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.loop_emb = nn.Embedding(max(1, cfg.n_loops), cfg.d_model)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, 6)
        self.dist_head = nn.Linear(cfg.d_model, N_DIST_CLASSES)

    def forward(self, x: torch.Tensor, all_loops: bool = False):
        """Returns (final logits (n,24,6), distance logits (n,12)) or, with
        all_loops=True, (list of per-loop logits, distance logits)."""
        h = self.tok(x) + (self.facelet(self.fac_ids) + self.segment(self.seg_ids))[None]
        outs = []
        for t in range(self.cfg.n_loops):
            if self.cfg.n_loops > 1:
                h = h + self.loop_emb.weight[t][None, None]
            h = self.enc(h)
            if all_loops or t == self.cfg.n_loops - 1:
                outs.append(self.head(self.norm(h)[:, 49:]))
        dist = self.dist_head(self.norm(h)[:, 24])
        return (outs if all_loops else outs[-1]), dist

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------
def encode_inputs(A_colors: np.ndarray, B_colors: np.ndarray) -> np.ndarray:
    n = len(A_colors)
    x = np.empty((n, SEQ_LEN), np.int64)
    x[:, :24] = A_colors
    x[:, 24] = SEP
    x[:, 25:49] = B_colors
    if OUT_INIT == "blank":
        x[:, 49:] = QRY       # v9 blank start: output slots carry no copy of A
    else:
        x[:, 49:] = A_colors  # output slots start as a copy of A (the model learns the edit)
    return x


def batch_to_tensors(batch: dict, device):
    A = cube2.perms_to_color_ids(batch["A"])
    B = cube2.perms_to_color_ids(batch["B"])
    C = cube2.perms_to_color_ids(batch["C"])
    x = torch.from_numpy(encode_inputs(A, B)).to(device, non_blocking=True)
    y = torch.from_numpy(C.astype(np.int64)).to(device, non_blocking=True)
    d = torch.from_numpy(batch["D"].astype(np.int64)).to(device, non_blocking=True)
    return x, y, d


@torch.no_grad()
def predict_colors(model, A_colors: np.ndarray, B_colors: np.ndarray, device,
                   batch_size: int = 4096) -> np.ndarray:
    """Batch size changes only speed, never the answers: on GPU out-of-memory it halves and retries."""
    try:
        return _predict_colors(model, A_colors, B_colors, device, batch_size)
    except RuntimeError as e:
        if "out of memory" not in str(e).lower() or batch_size <= 64:
            raise
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return predict_colors(model, A_colors, B_colors, device, batch_size // 2)


def _predict_colors(model, A_colors, B_colors, device, batch_size):
    model.eval()
    out = []
    for i in range(0, len(A_colors), batch_size):
        x = torch.from_numpy(encode_inputs(A_colors[i:i + batch_size],
                                           B_colors[i:i + batch_size])).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            logits, _ = model(x)
        out.append(logits.argmax(-1).cpu().numpy().astype(np.uint8))
    return np.concatenate(out) if out else np.zeros((0, 24), np.uint8)


def _build_corner_lut():
    """LUT[c0*36+c1*6+c2] -> (solved facelet for each of the 3 positions, corner id),
    or -1 when the three colours are not a physical corner in that cyclic order
    pattern.  Used to parse predicted colour strings without a Python loop."""
    lut = np.full((216, 3), -1, np.int16)
    cid = np.full(216, -1, np.int16)
    for k, src in enumerate(cube2.CORNER_SLOTS):
        cols = cube2.SOLVED_COLOR_IDS[src]
        for perm in __import__("itertools").permutations(range(3)):
            c = cols[list(perm)]
            code = int(c[0]) * 36 + int(c[1]) * 6 + int(c[2])
            lut[code] = src[list(perm)]
            cid[code] = k
    return lut, cid


_CORNER_LUT, _CORNER_ID = _build_corner_lut()


def colors_to_perms(C_colors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Colour ids (n,24) -> (perms, parse_ok), vectorised.  parse_ok is False when
    the stickers do not form 8 distinct physical corners (an identity placeholder
    perm is returned for those rows).  Mirror-image colour orders are parsed here
    but then rejected by the distance-table membership test (DistanceTable.index_of)."""
    C = np.asarray(C_colors).astype(np.int64)
    S = cube2.CORNER_SLOTS
    codes = C[:, S[:, 0]] * 36 + C[:, S[:, 1]] * 6 + C[:, S[:, 2]]   # (n, 8)
    fac = _CORNER_LUT[codes]                                            # (n, 8, 3)
    ids = _CORNER_ID[codes]                                             # (n, 8)
    ok = (ids >= 0).all(1) & (np.sort(ids, 1) == np.arange(8)).all(1)
    perms = np.tile(cube2.IDENTITY, (len(C), 1))
    rows = np.flatnonzero(ok)
    perms[rows[:, None], S.reshape(-1)[None, :]] = fac[rows].reshape(len(rows), 24)
    return perms.astype(np.uint8), ok


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate(model, table, data: dict, device, return_ok: bool = False):
    """Exact verification of every prediction against the distance table."""
    A_c = cube2.perms_to_color_ids(data["A"])
    B_c = cube2.perms_to_color_ids(data["B"])
    pred = predict_colors(model, A_c, B_c, device)
    label = cube2.perms_to_color_ids(data["C"])
    P, parse_ok = colors_to_perms(pred)
    v = cube2.verify_midpoints(table, data["A"], data["B"], P)
    legal = parse_ok & v["legal"]
    res = {
        "n": len(pred),
        "sticker_acc": float((pred == label).mean()),
        "exact_label_match": float((pred == label).all(1).mean()),
        "legal": float(legal.mean()),
        "on_geodesic": float((legal & v["geodesic"]).mean()),
        "valid_midpoint": float((legal & v["midpoint"]).mean()),
        "strict_midpoint": float((legal & v["strict"]).mean()),
    }
    if cube2.WAYPOINT_K > 0:
        res["task"] = f"waypoint{cube2.WAYPOINT_K}: valid = midpoint for D <= {2 * cube2.WAYPOINT_K + 1}, waypoint above"
        res["true_midpoint"] = float((legal & v["true_midpoint"]).mean())
    per_d = {}
    D = data["D"]
    for d in np.unique(D):
        m = D == d
        k = int((legal & v["midpoint"])[m].sum())
        per_d[int(d)] = {"n": int(m.sum()), "valid_midpoint": k / m.sum(),
                         "legal": float(legal[m].mean()),
                         "ci95": list(clopper_pearson(k, int(m.sum())))}
        if cube2.WAYPOINT_K > 0:   # v11: report both criteria separately (valid_midpoint = the trained task)
            per_d[int(d)]["true_midpoint"] = float((legal & v["true_midpoint"])[m].mean())
            per_d[int(d)]["waypoint"] = float((legal & v["waypoint"])[m].mean())
    res["per_distance"] = per_d
    k = int((legal & v["midpoint"]).sum())
    res["valid_midpoint_ci95"] = list(clopper_pearson(k, len(pred)))
    return (res, legal & v["midpoint"]) if return_ok else res


def clopper_pearson(k: int, n: int, alpha: float = 0.05):
    """Exact binomial confidence interval (uses scipy if present, else
    Wilson score interval as fallback)."""
    if n == 0:
        return (0.0, 1.0)
    try:
        from scipy.stats import beta
        lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
        hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
        return (lo, hi)
    except Exception:
        z = 1.959963984540054
        p = k / n
        den = 1 + z * z / n
        c = (p + z * z / (2 * n)) / den
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        return (max(0.0, c - h), min(1.0, c + h))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    steps: int = 30000
    batch_size: int = 1024
    lr: float = 5e-4
    weight_decay: float = 0.01
    warmup: int = 1000
    dist_loss_weight: float = 0.1
    uniform_frac: float = 0.5
    eval_every: int = 2000
    eval_subset: int = 4000
    seed: int = 0
    ckpt_dir: str = "checkpoints"
    log_every: int = 200
    # distance curriculum: max training distance grows linearly from
    # curriculum_start to 11 over the first curriculum_frac of training
    # (set curriculum_frac=0 to disable)
    curriculum_start: int = 2
    curriculum_frac: float = 0.4
    curriculum: str = "linear"     # "linear" | "gated" | "none"
    gate_threshold: float = 0.95   # gated: unlock D+1 once valid rate at D >= this
    gate_every: int = 500
    gate_patience: int = 6000      # ...or after this many steps without unlocking
    gate_n: int = 512
    min_train_d: int = 1           # 0 also trains on A == B (midpoint = A)
    grad_accum: int = 1            # split each batch into this many parts (doubles itself on GPU out-of-memory)
    mid_round: str = "floor"      # v8: "ceil" puts odd-D labels ceil(D/2) moves from A (see cube2.MID_ROUND)
    waypoint: int = 0             # v11: >0 caps labels at this many moves from A (see cube2.WAYPOINT_K)
    out_init: str = "A"           # v9: "blank" = output slots start empty (QRY) instead of a copy of A
    fixed_unlocks: tuple = ()     # v12: gated curriculum only. Step numbers at which distance cur_max+1 is
                                   # unlocked, in order (first entry unlocks 3, then 4, ...), whatever the gate
                                   # score. () = the usual gate (95% or patience), identical to earlier runs.
    path_samples: int = 1          # >1: "any shortest path" loss -- the canonical path plus (path_samples-1)
                                   # shortest paths with random tie-breaks; each pass is scored against the
                                   # best-matching distinct target (log-sum-exp), so no single arbitrary
                                   # tie-break rule has to be learned.  1 = earlier runs, unchanged.


def max_d_at(step, cfg: TrainConfig) -> int:
    if cfg.curriculum == "none" or cfg.curriculum_frac <= 0:
        return 11
    p = step / max(1, cfg.curriculum_frac * cfg.steps)
    return int(min(11, cfg.curriculum_start + p * (11 - cfg.curriculum_start)))


def lr_at(step, cfg: TrainConfig):
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    p = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def save_checkpoint(path, model, opt, step, mcfg, tcfg, history, state=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                "model_cfg": asdict(mcfg), "train_cfg": asdict(tcfg),
                "history": history, "train_state": state or {}}, tmp)
    os.replace(tmp, path)      # never leaves a half-written checkpoint


def _gate_sets(sampler, n, max_d=11, seed=999):
    rng = np.random.default_rng(seed)
    return {d: sampler.sample(n, "val", rng, dist_mode="uniform", min_d=d, max_d=d)
            for d in range(1, max_d + 1)}


def _path_targets(table, batch, n_targets, n_paths, rng, device):
    """Per-pass targets along n_paths shortest paths (the canonical one first, then random
    tie-breaks).  Returns a tensor (n_targets, n_paths, b, 25): 24 colour ids plus a last
    column that is 1 where this path's target duplicates an earlier path's (masked out)."""
    A, B = batch["A"], batch["B"]
    move_sets = [batch["moves"]] + [cube2.canonical_midpoints(table, A, B, rng=rng)[2]
                                    for _ in range(n_paths - 1)]
    D = batch["D"].astype(int)
    k = D // 2
    out = np.zeros((n_targets, n_paths, len(A), 25), np.int64)
    for r, mv in enumerate(move_sets):
        if n_targets == 1:   # final target only: the midpoint (all k moves)
            st = cube2.path_states(A, mv, max(1, mv.shape[1]))[-1]
            out[0, r, :, :24] = cube2.perms_to_color_ids(st)
        else:
            ps = cube2.path_states(A, mv, n_targets)
            out[:, r, :, :24] = cube2.perms_to_color_ids(ps.reshape(-1, 24)).reshape(n_targets, -1, 24)
    for r in range(1, n_paths):   # mark duplicates of an earlier path's target
        dup = np.zeros((n_targets, len(A)), bool)
        for q in range(r):
            dup |= (out[:, r, :, :24] == out[:, q, :, :24]).all(-1)
        out[:, r, :, 24] = dup
    return torch.from_numpy(out).to(device)


def _any_path_loss(logits, targets):
    """-log sum over distinct targets of P(target), per sticker-averaged like cross-entropy.
    logits (b, 24, 6); targets (n_paths, b, 25)."""
    logp = F.log_softmax(logits.float(), -1)                                   # (b, 24, 6)
    sc = torch.stack([logp.gather(-1, targets[r, :, :24, None]).squeeze(-1).sum(-1)
                      for r in range(targets.shape[0])])                       # (n_paths, b)
    sc = sc.masked_fill(targets[:, :, 24].bool(), float("-inf"))
    return -(torch.logsumexp(sc, 0)).mean() / 24


def train(model, table, sampler, eval_sets, tcfg: TrainConfig, device,
          resume: str | None = None, notify=None):
    """notify: optional callable(str) for progress messages (e.g. Slack)."""
    say = notify or (lambda msg: None)
    cube2.MID_ROUND = tcfg.mid_round
    cube2.WAYPOINT_K = tcfg.waypoint
    set_out_init(tcfg.out_init)
    torch.manual_seed(tcfg.seed)
    rng = np.random.default_rng(tcfg.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg.lr,
                            weight_decay=tcfg.weight_decay, betas=(0.9, 0.98))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start, history = 0, []
    state = {"cur_max": tcfg.curriculum_start, "last_unlock": 0, "best": -1.0, "unlocks": []}
    if resume and os.path.exists(resume):
        ck = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start, history = ck["step"], ck.get("history", [])
        state.update(ck.get("train_state", {}))
        rng = np.random.default_rng(tcfg.seed + start)
        print(f"resumed from step {start}" +
              (f" (curriculum max-d {state['cur_max']})" if tcfg.curriculum == "gated" else ""))
    gated = tcfg.curriculum == "gated"
    gate = _gate_sets(sampler, tcfg.gate_n) if gated and start < tcfg.steps else None
    hist_path = os.path.join(os.path.dirname(os.path.abspath(tcfg.ckpt_dir)), "history.json")
    n_loops = model.cfg.n_loops
    deep = model.cfg.deep_supervision and n_loops > 1
    any_path = tcfg.path_samples > 1

    def cur_max_d(step):
        return state["cur_max"] if gated else max_d_at(step, tcfg)

    val = {k: {kk: vv[:tcfg.eval_subset] for kk, vv in v.items()}
           for k, v in eval_sets.items() if k.startswith("val/")}
    best = state["best"]
    t0 = time.time()
    model.train()
    accum = max(1, tcfg.grad_accum)
    for step in range(start, tcfg.steps):
        md = cur_max_d(step)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, tcfg)
        # Gradient accumulation: the batch is split into `accum` micro-batches whose gradients
        # are summed before one optimiser step -- the same update as one full batch.  It starts
        # at tcfg.grad_accum (1 = no splitting, identical to earlier runs) and doubles by itself
        # if the GPU runs out of memory, so a wide model cannot crash a run.
        while True:
            try:
                opt.zero_grad(set_to_none=True)
                mb = tcfg.batch_size // accum
                for _micro in range(accum):
                    batch = sampler.sample(mb, "train", rng, dist_mode="mix",
                                           uniform_frac=tcfg.uniform_frac,
                                           min_d=tcfg.min_train_d, max_d=md)
                    x, y, d = batch_to_tensors(batch, device)
                    if any_path:
                        yr = _path_targets(table, batch, n_loops if deep else 1, tcfg.path_samples, rng, device)
                    elif deep:   # per-loop targets: states along the canonical path
                        ps = cube2.path_states(batch["A"], batch["moves"], n_loops)
                        ys = torch.from_numpy(cube2.perms_to_color_ids(ps.reshape(-1, 24))
                                              .reshape(n_loops, -1, 24).astype(np.int64)).to(device)
                    with torch.autocast(device_type=device.type, dtype=torch.float16,
                                        enabled=device.type == "cuda"):
                        if any_path:
                            if deep:
                                all_logits, dlog = model(x, all_loops=True)
                            else:
                                lg, dlog = model(x)
                                all_logits = [lg]
                            loss_c = sum(_any_path_loss(lg, yr[t]) for t, lg in enumerate(all_logits)) / len(all_logits)
                        elif deep:
                            all_logits, dlog = model(x, all_loops=True)
                            loss_c = sum(F.cross_entropy(lg.float().reshape(-1, 6), ys[t].reshape(-1))
                                         for t, lg in enumerate(all_logits)) / n_loops
                        else:
                            logits, dlog = model(x)
                            loss_c = F.cross_entropy(logits.float().reshape(-1, 6), y.reshape(-1))
                        loss_d = F.cross_entropy(dlog.float(), d)
                        loss = loss_c + tcfg.dist_loss_weight * loss_d
                    scaler.scale(loss / accum).backward()
                break
            except RuntimeError as e:
                if "out of memory" not in str(e).lower() or accum >= 32:
                    raise
                accum *= 2
                opt.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                say(f"GPU out of memory at step {step+1}: splitting each batch into {accum} parts "
                    f"(same effective batch of {tcfg.batch_size})")
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        if (step + 1) % tcfg.log_every == 0:
            print(f"step {step+1:6d}  max-d {md:2d}  loss {loss_c.item():.4f}  dist-loss {loss_d.item():.3f}"
                  f"  lr {lr_at(step, tcfg):.2e}  {time.time()-t0:.0f}s", flush=True)
        sched = tuple(tcfg.fixed_unlocks or ())
        k_sched = state["cur_max"] - tcfg.curriculum_start
        sched_due = bool(sched) and k_sched < len(sched) and step + 1 >= sched[k_sched]
        if gated and state["cur_max"] < 11 and (sched_due if sched else (step + 1) % tcfg.gate_every == 0):
            r = evaluate(model, table, gate[state["cur_max"]], device)
            stuck = step + 1 - state["last_unlock"] >= tcfg.gate_patience
            learned = r["valid_midpoint"] >= tcfg.gate_threshold
            if sched:                     # v12 fixed schedule: unlock now; record the gate score only
                learned, stuck = False, True
            if learned or stuck:
                state["unlocks"].append({"step": step + 1, "from_d": state["cur_max"],
                                         "valid": r["valid_midpoint"],
                                         "reason": "schedule" if sched else ("learned" if learned else "patience")})
                print(f"  [gate] step {step+1}: D={state['cur_max']} valid={r['valid_midpoint']:.3f}"
                      f" -> unlocking D={state['cur_max']+1}"
                      f"{' (fixed schedule)' if sched else ('' if learned else ' (patience ran out)')}", flush=True)
                say(f"step {step+1:,}: distance {state['cur_max']} "
                    f"{'scheduled unlock, gate score' if sched else ('LEARNED' if learned else 'not learned (patience ran out)')} at {r['valid_midpoint']:.1%}"
                    f" -> unlocking distance {state['cur_max']+1}")
                state["cur_max"] += 1
                state["last_unlock"] = step + 1
            model.train()
        if (step + 1) % tcfg.eval_every == 0 or step + 1 == tcfg.steps:
            row = {"step": step + 1, "max_d": md}
            for k, data in val.items():
                r = evaluate(model, table, data, device)
                row[k] = {"valid_midpoint": r["valid_midpoint"], "legal": r["legal"]}
            history.append(row)
            score = row["val/uniform"]["valid_midpoint"]
            print(f"  [eval] step {step+1}: " +
                  "  ".join(f"{k} valid={v['valid_midpoint']:.4f} legal={v['legal']:.4f}"
                            for k, v in row.items() if k.startswith("val/")), flush=True)
            if score > best:
                best = score
                state["best"] = best
                save_checkpoint(os.path.join(tcfg.ckpt_dir, "best.pt"), model, opt,
                                step + 1, model.cfg, tcfg, history, state)
            save_checkpoint(os.path.join(tcfg.ckpt_dir, "last.pt"), model, opt,
                            step + 1, model.cfg, tcfg, history, state)
            with open(hist_path, "w") as f:
                json.dump({"history": history, "curriculum": state}, f, indent=1)
            say(f"eval step {step+1:,}/{tcfg.steps:,} (max distance {md}): " +
                ", ".join(f"{k} valid {v['valid_midpoint']:.3f}" for k, v in row.items() if k.startswith("val/")) +
                f" | {(time.time()-t0)/3600:.1f} h this session")
            model.train()
    return history


# ---------------------------------------------------------------------------
# Exhaustive slice:  A = solved, every legal B  (3,674,160 pairs)
# ---------------------------------------------------------------------------
@torch.no_grad()
def exhaustive_slice(model, table, device, A_perm=None, batch_size=8192):
    """Evaluate the model on ALL pairs (A, B) for one fixed A.  For A = solved
    this covers every relative element g = A^-1 B exactly once."""
    A_perm = cube2.IDENTITY if A_perm is None else np.asarray(A_perm, np.uint8)
    n = len(table.perms)
    fails_by_d = np.zeros(N_DIST_CLASSES, np.int64)
    tot_by_d = np.bincount(table.dist, minlength=N_DIST_CLASSES)
    A_c = cube2.perms_to_color_ids(A_perm[None])[0]
    for i in range(0, n, batch_size):
        Bp = table.perms[i:i + batch_size]
        Bp = cube2.compose(np.broadcast_to(A_perm, Bp.shape), Bp) if A_perm is not cube2.IDENTITY else Bp
        B_c = cube2.perms_to_color_ids(Bp)
        pred = predict_colors(model, np.broadcast_to(A_c, B_c.shape), B_c, device, batch_size)
        P, ok = colors_to_perms(pred)
        v = cube2.verify_midpoints(table, np.broadcast_to(A_perm, Bp.shape), Bp, P)
        good = ok & v["legal"] & v["midpoint"]
        fails_by_d += np.bincount(v["D"][~good], minlength=N_DIST_CLASSES)
    return {"total": int(n), "failures": int(fails_by_d.sum()),
            "failures_by_distance": fails_by_d.tolist(),
            "pairs_by_distance": tot_by_d.tolist()}


# ---------------------------------------------------------------------------
# Hugging Face style export
# ---------------------------------------------------------------------------
def export_hf(model, out_dir: str, metrics: dict | None = None):
    os.makedirs(out_dir, exist_ok=True)
    try:
        from safetensors.torch import save_file
        save_file({k: v.contiguous().cpu() for k, v in model.state_dict().items()},
                  os.path.join(out_dir, "model.safetensors"))
    except ImportError:
        torch.save(model.state_dict(), os.path.join(out_dir, "pytorch_model.bin"))
    cfg = asdict(model.cfg) | {"architecture": "MidpointTransformer", "vocab": VOCAB,
                               "seq_len": SEQ_LEN, "puzzle": "2x2x2", "metric": "HTM",
                               "frame": "DBL corner fixed; moves U,R,F",
                               "color_alphabet": "URFDLB"}
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    if metrics is not None:
        with open(os.path.join(out_dir, "eval_results.json"), "w") as f:
            json.dump(metrics, f, indent=2)
    for src in ("cube2.py", "midpoint_model.py", "midpoint_data.py"):
        if os.path.exists(src):
            with open(src) as fi, open(os.path.join(out_dir, src), "w") as fo:
                fo.write(fi.read())


def load_hf(out_dir: str, device="cpu"):
    with open(os.path.join(out_dir, "config.json")) as f:
        cfg = json.load(f)
    keys = ("d_model", "n_layers", "n_heads", "d_ff", "dropout", "n_loops", "deep_supervision")
    model = MidpointTransformer(ModelConfig(**{k: cfg[k] for k in keys if k in cfg}))
    p = os.path.join(out_dir, "model.safetensors")
    if os.path.exists(p):
        from safetensors.torch import load_file
        model.load_state_dict(load_file(p))
    else:
        model.load_state_dict(torch.load(os.path.join(out_dir, "pytorch_model.bin"),
                                         map_location="cpu"))
    return model.to(device).eval()


def predict_midpoint_string(model, a: str, b: str, device, table=None) -> dict:
    """User-facing inference: two sticker strings in, one sticker string out.
    Inputs in any whole-cube orientation are normalised to the DBL-fixed frame."""
    a_n, b_n = cube2.normalize(a), cube2.normalize(b)
    if a_n is None or b_n is None:
        raise ValueError("input is not a valid set of 2x2x2 corner stickers")
    A_c = np.array([[cube2.COLOR_TO_ID[c] for c in a_n]], np.uint8)
    B_c = np.array([[cube2.COLOR_TO_ID[c] for c in b_n]], np.uint8)
    pred = predict_colors(model, A_c, B_c, device)
    c = cube2.color_ids_to_strings(pred)[0]
    out = {"A": a_n, "B": b_n, "C_pred": c}
    if table is not None:   # optional exact check -- NOT used to make the prediction
        Pa, Pb, Pc = (cube2.string_to_perm_raw(s) for s in (a_n, b_n, c))
        if Pa is None or Pb is None or table.index_of(Pa)[0] < 0 or table.index_of(Pb)[0] < 0:
            raise ValueError("input is not a legal 2x2x2 state")
        if Pc is None:
            out.update(legal=False, valid_midpoint=False)
        else:
            v = cube2.verify_midpoints(table, Pa, Pb, Pc)
            out.update(legal=bool(v["legal"][0]), valid_midpoint=bool(v["midpoint"][0]),
                       d_AB=int(v["D"][0]), d_AC=int(v["dAC"][0]), d_CB=int(v["dCB"][0]))
    return out
