"""
experiments.py -- the explanation experiments for the midcube2x2 paper.

  * distance_only : same input (A, B), predict only d(A,B) (12 classes).  Does the
                    distance-prediction boundary coincide with the midpoint boundary?
  * memorize_d7   : fine-tune the run-2 model on distance-7 pairs whose displacement
                    A^-1 B comes from a fixed set of K elements (K = 1k ... all).  Can it
                    at least fit D = 7 (capacity) and does it generalise (learnability)?
  * control_sn    : the same kind of Transformer on permutations of n = 10 elements
                    with adjacent swaps.  3,628,800 states (vs 3,674,160 for the 2x2x2)
                    but distance = number of inversions, a simple formula, and
                    midpoints up to 22 moves deep.  If the model has no wall here, the
                    cube's wall comes from its distance function, not the architecture.
  * sticker_errors: exact analysis of the run-2 model's wrong answers: how many
                    stickers differ from the NEAREST valid midpoint, by distance,
                    against copy-A and random-state baselines.
Every result is verified exactly (distance table for the cube, inversion counts
for permutations) and written to Drive as soon as it exists.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import cube2
import midpoint_data as md
import midpoint_model as mm


def _amp(device):
    return torch.autocast(device_type=device.type, dtype=torch.float16,
                          enabled=device.type == "cuda")


def _cos_lr(step, steps, lr, warmup):
    if step < warmup:
        return lr * (step + 1) / warmup
    p = (step - warmup) / max(1, steps - warmup)
    return lr * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def _save_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(tmp, path)


def _load_json(path, default):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return default


def _ckpt(path, model, opt, step, extra=None):
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                "extra": extra or {}}, tmp)
    os.replace(tmp, path)


def _split_batch(b, k):
    n = next(len(v) for v in b.values() if isinstance(v, np.ndarray))
    cuts = np.linspace(0, n, k + 1).astype(int)
    return [{key: (v[cuts[i]:cuts[i + 1]] if isinstance(v, np.ndarray) and len(v) == n else v)
             for key, v in b.items()} for i in range(k)]


def generic_train(model, batch_fn, loss_fn, steps, device, ckpt_path, lr=5e-4,
                  warmup=1000, log_every=200, eval_fn=None, eval_every=2000, seed=0, accum=1):
    """Minimal resumable training loop.  batch_fn(rng, step) -> batch;
    loss_fn(model, batch) -> (loss, info dict); eval_fn(step) -> dict or None."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.98))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start, evals = 0, []
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start, evals = ck["step"], ck["extra"].get("evals", [])
        print(f"resumed from step {start}")
    rng = np.random.default_rng(seed + start)
    t0 = time.time()
    model.train()
    for step in range(start, steps):
        batch = batch_fn(rng, step)
        for g in opt.param_groups:
            g["lr"] = _cos_lr(step, steps, lr, warmup)
        opt.zero_grad(set_to_none=True)
        if accum <= 1:
            with _amp(device):
                loss, info = loss_fn(model, batch)
            scaler.scale(loss).backward()
        else:      # same effective batch, split into parts to fit a small GPU
            tot = 0.0
            for part in _split_batch(batch, accum):
                with _amp(device):
                    loss, info = loss_fn(model, part)
                scaler.scale(loss / accum).backward()
                tot += loss.item() / accum
            loss = torch.tensor(tot)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        if (step + 1) % log_every == 0:
            print(f"step {step+1:6d}  loss {loss.item():.4f}  " +
                  "  ".join(f"{k} {v}" for k, v in info.items()) + f"  {time.time()-t0:.0f}s", flush=True)
        if eval_fn is not None and ((step + 1) % eval_every == 0 or step + 1 == steps):
            r = eval_fn(step + 1)
            if r is not None:
                evals.append({"step": step + 1, **r})
            _ckpt(ckpt_path, model, opt, step + 1, {"evals": evals})
            model.train()
    if start >= steps:
        print("already trained; skipping")
    return evals


# ===========================================================================
# 1. Distance-only prediction on the cube
# ===========================================================================
def distance_only(table, sampler, eval_sets, device, work, steps=15000, quick=False):
    """Model = run-2 architecture without step supervision; loss = distance only."""
    cfg = mm.ModelConfig(d_model=128 if quick else 256, n_layers=2, n_heads=4 if quick else 8,
                         d_ff=512 if quick else 1024, n_loops=5)
    model = mm.MidpointTransformer(cfg).to(device)
    print(f"distance-only model: {model.n_params():,} parameters")
    val = eval_sets["val/uniform"]

    def batch_fn(rng, step):
        return sampler.sample(1024 if not quick else 256, "train", rng, dist_mode="mix",
                              uniform_frac=0.5, min_d=0, max_d=11)

    def loss_fn(model, b):
        x, _, d = mm.batch_to_tensors(b, device)
        _, dlog = model(x)
        loss = F.cross_entropy(dlog.float(), d)
        return loss, {}

    @torch.no_grad()
    def predict_d(data):
        model.eval()
        out = []
        for i in range(0, len(data["D"]), 4096):
            sub = {k: v[i:i + 4096] for k, v in data.items()}
            x, _, _ = mm.batch_to_tensors(sub, device)
            with _amp(device):
                _, dlog = model(x)
            out.append(dlog.argmax(-1).cpu().numpy())
        return np.concatenate(out)

    def eval_fn(step):
        p = predict_d(val)
        acc = float((p == val["D"]).mean())
        print(f"  [eval] step {step}: val/uniform exact-distance accuracy {acc:.4f}", flush=True)
        return {"val_uniform_acc": acc}

    ck = os.path.join(work, "distance_only.pt")
    evals = generic_train(model, batch_fn, loss_fn, steps, device, ck, eval_fn=eval_fn,
                          eval_every=200 if quick else 2000, accum=accum)
    model.load_state_dict(torch.load(ck, map_location=device, weights_only=False)["model"])
    res = {"experiment": "distance_only", "n_params": model.n_params(), "evals": evals}
    for split in ("test_iid/uniform", "test_heldout_G/uniform", "test_heldout_states/uniform"):
        data = eval_sets[split]
        p = predict_d(data)
        res[split] = {}
        for d in range(1, 12):
            m = data["D"] == d
            if m.any():
                res[split][d] = {"n": int(m.sum()), "exact": float((p[m] == d).mean()),
                                 "within_1": float((np.abs(p[m].astype(int) - d) <= 1).mean()),
                                 "ci95": list(mm.clopper_pearson(int((p[m] == d).sum()), int(m.sum())))}
    return res


# ===========================================================================
# 2. Distance-7 memorisation test (fine-tunes the run-2 model)
# ===========================================================================
def memorize_d7(table, sampler, device, work, init_ckpt, ks=(1000, 10000, 100000, None),
                steps=5000, quick=False, results=None):
    results = results if results is not None else {}
    g_train7 = sampler._g_pool_by_d(md.TRAIN_BUCKETS)[7]
    g_held7 = sampler._g_pool_by_d([md.HELDOUT_G_BUCKET])[7]
    states = np.flatnonzero(np.isin(sampler.bucket, md.TRAIN_BUCKETS))
    rng0 = np.random.default_rng(77)
    perm = rng0.permutation(len(g_train7))
    for K in ks:
        name = f"K={K if K else len(g_train7)}"
        if name in results:
            print(name, "already done:", results[name]); continue
        subset = g_train7[perm[:K]] if K else g_train7
        ck0 = torch.load(init_ckpt, map_location=device, weights_only=False)
        model = mm.MidpointTransformer(mm.ModelConfig(**ck0["model_cfg"])).to(device)
        model.load_state_dict(ck0["model"])
        deep = model.cfg.deep_supervision and model.cfg.n_loops > 1

        def make(rng, n, gidx):
            A = table.perms[states[rng.integers(0, len(states), n)]]
            G = table.perms[gidx[rng.integers(0, len(gidx), n)]]
            B = cube2.compose(A, G).astype(np.uint8)
            C, D, mv = cube2.canonical_midpoints(table, A, B)
            return {"A": A, "B": B, "C": C, "D": D, "moves": mv}

        def batch_fn(rng, step):
            return make(rng, 256 if quick else 1024, subset)

        def loss_fn(model, b):
            x, y, d = mm.batch_to_tensors(b, device)
            if deep:
                ps = cube2.path_states(b["A"], b["moves"], model.cfg.n_loops)
                ys = torch.from_numpy(cube2.perms_to_color_ids(ps.reshape(-1, 24)).reshape(
                    model.cfg.n_loops, -1, 24).astype(np.int64)).to(device)
                outs, dlog = model(x, all_loops=True)
                lc = sum(F.cross_entropy(o.float().reshape(-1, 6), ys[t].reshape(-1))
                         for t, o in enumerate(outs)) / len(outs)
            else:
                o, dlog = model(x)
                lc = F.cross_entropy(o.float().reshape(-1, 6), y.reshape(-1))
            return lc + 0.1 * F.cross_entropy(dlog.float(), d), {}

        erng = np.random.default_rng(5)
        fit_set, held_set = make(erng, 2000, subset), make(erng, 2000, g_held7)

        def eval_fn(step):
            a = mm.evaluate(model, table, fit_set, device)["valid_midpoint"]
            b = mm.evaluate(model, table, held_set, device)["valid_midpoint"]
            print(f"  [eval] {name} step {step}: D=7 valid on its own {name} displacements {a:.4f}"
                  f" | on held-out displacements {b:.4f}", flush=True)
            return {"fit": a, "heldout": b}

        print(f"=== {name}: fine-tuning run-2 model on D=7 only ===")
        evals = generic_train(model, batch_fn, loss_fn, steps, device,
                              os.path.join(work, f"memorize_{name}.pt"), lr=3e-4, warmup=200,
                              eval_fn=eval_fn, eval_every=250 if quick else 1000)
        results[name] = {"K": int(len(subset)), "final": evals[-1] if evals else None, "evals": evals}
        _save_json(results, os.path.join(work, "results.json"))
    return results


# ===========================================================================
# 3. Control puzzle: permutations of n with adjacent swaps (distance = inversions)
# ===========================================================================
class PermPuzzle:
    """States are permutations of 0..n-1.  Move s_i swaps positions i, i+1 (right
    action X -> X o s_i).  d(X, Y) = inversions(X^-1 o Y): exact for every n."""

    def __init__(self, n=10):
        self.n = n
        self.max_d = n * (n - 1) // 2
        self.fact = np.array([math.factorial(n - 1 - i) for i in range(n)], np.int64)

    # Lehmer code: c_i = #(j > i with perm[j] < perm[i]) in [0, n-1-i];
    # sum(c) = inversions; rank = sum c_i (n-1-i)!
    def decode(self, c):
        m, n = c.shape
        avail = np.ones((m, n), bool)
        out = np.empty((m, n), np.int64)
        rows = np.arange(m)
        for i in range(n):
            cs = np.cumsum(avail, 1)
            pick = np.argmax((cs == (c[:, i] + 1)[:, None]) & avail, 1)
            out[:, i] = pick
            avail[rows, pick] = False
        return out

    def random_codes(self, rng, m, D=None):
        """Uniform random permutations (D=None), or permutations with exactly D[i]
        inversions (codes filled position by position from the feasible range;
        exact distance, not uniform among permutations of that distance)."""
        n = self.n
        caps = n - 1 - np.arange(n)
        if D is None:
            return (rng.random((m, n)) * (caps + 1)).astype(np.int64)
        D = np.asarray(D, np.int64).copy()
        c = np.zeros((m, n), np.int64)
        after = np.concatenate([np.cumsum(caps[::-1])[::-1][1:], [0]])   # capacity after i
        for i in range(n):
            lo = np.maximum(0, D - after[i]); hi = np.minimum(caps[i], D)
            c[:, i] = lo + (rng.random(m) * (hi - lo + 1)).astype(np.int64)
            D -= c[:, i]
        return c

    def rank(self, perm):
        n = self.n
        c = (perm[:, :, None] > perm[:, None, :]) & np.triu(np.ones((n, n), bool), 1)[None]
        return (c.sum(2) * self.fact).sum(1)

    @staticmethod
    def inv(P):
        return (P[:, :, None] > P[:, None, :])[:, np.triu(np.ones((P.shape[1],) * 2, bool), 1)].sum(1)

    @staticmethod
    def inverse(P):
        out = np.empty_like(P)
        out[np.arange(len(P))[:, None], P] = np.arange(P.shape[1])[None]
        return out

    @staticmethod
    def compose(A, G):
        return np.take_along_axis(A, G, axis=1)

    def dist(self, X, Y):
        return self.inv(self.compose(self.inverse(X), Y))

    def midpoints(self, A, B):
        rem = self.compose(self.inverse(A), B)
        D = self.inv(rem)
        k = D // 2
        X = A.copy()
        for step in range(int(k.max(initial=0))):
            act = k > step
            pos = self.inverse(rem)                         # pos[v] = position of value v
            desc = pos[:, :-1] > pos[:, 1:]                 # value v+1 before value v
            v = desc.argmax(1)
            idx = np.flatnonzero(act)
            v = v[idx]
            # swap values v, v+1 in rem; swap positions v, v+1 in X
            r = rem[idx]
            a, b = r == v[:, None], r == (v + 1)[:, None]
            r = np.where(a, v[:, None] + 1, np.where(b, v[:, None], r))
            rem[idx] = r
            x = X[idx]
            xa, xb = x[np.arange(len(idx)), v].copy(), x[np.arange(len(idx)), v + 1].copy()
            x[np.arange(len(idx)), v], x[np.arange(len(idx)), v + 1] = xb, xa
            X[idx] = x
        return X, D

    def verify(self, A, B, C):
        legal = (np.sort(C, 1) == np.arange(self.n)[None]).all(1)
        Cs = np.where(legal[:, None], C, A)
        D = self.dist(A, B); dac = self.dist(A, Cs); dcb = self.dist(Cs, B)
        mid = legal & (dac + dcb == D) & (np.abs(dac - dcb) <= 1)
        return {"legal": legal, "midpoint": mid, "D": D}


class PermSampler:
    """Same split logic as the cube: hash buckets of the permutation rank.
    train/test_iid: A, B in buckets 0-7, A^-1 B in 0-7; test_heldout_G: A^-1 B in
    bucket 9; test_heldout_states: A, B in bucket 8."""
    SPLITS = {"train": (md.TRAIN_BUCKETS, md.TRAIN_BUCKETS),
              "test_iid": (md.TRAIN_BUCKETS, md.TRAIN_BUCKETS),
              "test_heldout_G": (md.TRAIN_BUCKETS, [md.HELDOUT_G_BUCKET]),
              "test_heldout_states": ([md.HELDOUT_STATE_BUCKET], md.TRAIN_BUCKETS)}

    def __init__(self, puzzle: PermPuzzle):
        self.p = puzzle

    def _bucket(self, c):
        return md.bucket_of_keys((c * self.p.fact).sum(1))

    def _g_codes(self, rng, m, mode, max_d):
        P = self.p
        if mode == "natural":
            return P.random_codes(rng, m)
        lo = 1 if mode == "uniform" else 0
        uni = P.random_codes(rng, m, rng.integers(lo, max_d + 1, m))
        if mode == "uniform":
            return uni
        nat = P.random_codes(rng, m)                  # "mix": half natural (<= max_d)
        take = (rng.random(m) < 0.5) & (nat.sum(1) <= max_d)
        return np.where(take[:, None], nat, uni)

    def sample(self, n, split, rng, mode="mix", max_d=None):
        P = self.p
        max_d = P.max_d if max_d is None else max_d
        sb, gb = self.SPLITS[split]
        As, Gs, need = [], [], n
        while need > 0:
            m = int(need * (12 if split == "test_heldout_states" else 1.6)) + 32
            ac = P.random_codes(rng, m)
            gc = self._g_codes(rng, m, mode, max_d)
            keep = np.isin(self._bucket(ac), sb) & np.isin(self._bucket(gc), gb)
            A, G = P.decode(ac[keep]), P.decode(gc[keep])
            B = P.compose(A, G)
            kb = np.isin(md.bucket_of_keys(P.rank(B)), sb)
            As.append(A[kb]); Gs.append(G[kb]); need -= int(kb.sum())
        A = np.concatenate(As)[:n]; G = np.concatenate(Gs)[:n]
        B = P.compose(A, G)
        C, D = P.midpoints(A, B)
        return {"A": A, "B": B, "C": C, "D": D, "max_d": max_d}


class PancakePuzzle(PermPuzzle):
    """Pancake puzzle: permutations of n, move r_k reverses the first k positions
    (k = 2..n, right action X -> X o r_k).  Every r_k is its own inverse, so the
    Cayley graph is undirected and d(X, Y) = dist(X^-1 o Y), with dist from a
    complete BFS over all n! permutations (no simple formula: a hard distance,
    like the cube).  n = 10: 3,628,800 states, diameter 11."""

    def __init__(self, n=10, cache=None, verbose=True):
        super().__init__(n)
        self.table = self._load_or_build(cache, verbose)
        self.max_d = int(self.table.max())
        self.counts = np.bincount(self.table, minlength=self.max_d + 1)
        order = np.argsort(self.table, kind="stable")
        self.by_d = np.split(order, np.cumsum(self.counts)[:-1])   # ranks at each distance

    # rank <-> Lehmer code (mixed radix)
    def codes_of_ranks(self, r):
        r = np.asarray(r, np.int64)
        return np.stack([(r // self.fact[i]) % (self.n - i) for i in range(self.n)], 1)

    def _load_or_build(self, cache, verbose):
        if cache and os.path.exists(cache):
            t = np.load(cache)
            if len(t) == math.factorial(self.n):
                return t
        n, N = self.n, math.factorial(self.n)
        t0 = time.time()
        table = np.full(N, 255, np.uint8)
        front = np.arange(n, dtype=np.int64)[None]
        table[self.rank(front)] = 0
        d = 0
        while len(front):
            nxt = []
            for i in range(0, len(front), 200000):
                F_ = front[i:i + 200000]
                for k in range(2, n + 1):
                    Y = F_.copy(); Y[:, :k] = Y[:, k - 1::-1]
                    r = self.rank(Y)
                    new = table[r] == 255
                    r, Y = r[new], Y[new]
                    r, u = np.unique(r, return_index=True)
                    Y = Y[u]
                    table[r] = d + 1
                    nxt.append(Y)
            front = np.concatenate(nxt) if nxt else np.empty((0, n), np.int64)
            d += 1
            if verbose:
                print(f"  pancake BFS distance {d}: {len(front):,} states ({time.time() - t0:.0f}s)", flush=True)
        assert (table != 255).all(), "BFS did not reach every permutation"
        if cache:
            np.save(cache, table)
        return table

    def check(self):
        assert self.counts.sum() == math.factorial(self.n)
        assert self.counts[0] == 1 and self.counts[1] == self.n - 1
        if self.n == 10:
            assert self.max_d == 11, self.max_d          # known pancake number P(10) = 11
        # symmetry: d(e, G) = d(e, G^-1) because every move is an involution
        rng = np.random.default_rng(0)
        G = self.decode(self.random_codes(rng, 2000))
        assert (self.table[self.rank(G)] == self.table[self.rank(self.inverse(G))]).all()
        # one move changes the distance by at most 1 (consistency of the BFS table)
        for k in range(2, self.n + 1):
            Y = G.copy(); Y[:, :k] = Y[:, k - 1::-1]
            assert (np.abs(self.table[self.rank(Y)].astype(int) - self.table[self.rank(G)]) <= 1).all()

    def code_dist(self, c):
        return self.table[(c * self.fact).sum(1)].astype(np.int64)

    def random_codes(self, rng, m, D=None):
        if D is None:
            return (rng.random((m, self.n)) * (self.n - np.arange(self.n))).astype(np.int64)
        D = np.asarray(D, np.int64)
        r = np.empty(m, np.int64)
        for d in np.unique(D):
            idx = np.flatnonzero(D == d)
            pool = self.by_d[int(d)]
            r[idx] = pool[rng.integers(0, len(pool), len(idx))]
        return self.codes_of_ranks(r)

    def dist(self, X, Y):
        return self.table[self.rank(self.compose(self.inverse(X), Y))].astype(np.int64)

    def midpoints(self, A, B):
        """Greedy descent along a shortest path from A towards B: at each step take the
        first k (k = 2..n) whose move lowers the remaining distance by one."""
        n = self.n
        rem = self.compose(self.inverse(A), B)           # X^-1 B; move r_k maps rem -> r_k o rem
        D = self.table[self.rank(rem)].astype(np.int64)
        k_steps = D // 2
        X = A.copy()
        for step in range(int(k_steps.max(initial=0))):
            idx = np.flatnonzero(k_steps > step)
            r = rem[idx]
            cur = self.table[self.rank(r)].astype(np.int64)
            chosen = np.zeros(len(idx), np.int64)
            for k in range(n, 1, -1):                    # ends with the smallest k that works
                rk = np.where(r < k, k - 1 - r, r)       # r_k o rem relabels values < k
                ok = self.table[self.rank(rk)].astype(np.int64) == cur - 1
                chosen = np.where(ok, k, chosen)
            assert (chosen > 0).all()
            newr = np.where(r < chosen[:, None], chosen[:, None] - 1 - r, r)
            rem[idx] = newr
            x = X[idx]
            pos = np.arange(n)[None]
            src = np.where(pos < chosen[:, None], chosen[:, None] - 1 - pos, pos)
            X[idx] = np.take_along_axis(x, src, 1)
        return X, D


def pancake_path_states(P, A, B, n_steps):
    """States after 1..n_steps moves of the greedy shortest path A -> midpoint (the same
    path as P.midpoints); passes past the midpoint keep the midpoint.  (n_steps, m, n)."""
    n = P.n
    rem = P.compose(P.inverse(A), B)
    D = P.table[P.rank(rem)].astype(np.int64)
    k_steps = D // 2
    X = A.copy()
    out = []
    for step in range(n_steps):
        idx = np.flatnonzero(k_steps > step)
        if len(idx):
            r = rem[idx]
            cur = P.table[P.rank(r)].astype(np.int64)
            chosen = np.zeros(len(idx), np.int64)
            for k in range(n, 1, -1):
                rk = np.where(r < k, k - 1 - r, r)
                ok = P.table[P.rank(rk)].astype(np.int64) == cur - 1
                chosen = np.where(ok, k, chosen)
            rem[idx] = np.where(r < chosen[:, None], chosen[:, None] - 1 - r, r)
            pos = np.arange(n)[None]
            src = np.where(pos < chosen[:, None], chosen[:, None] - 1 - pos, pos)
            X[idx] = np.take_along_axis(X[idx], src, 1)
        out.append(X.copy())
    return np.stack(out)


class PancakeSampler(PermSampler):
    """PermSampler with the pancake distance (the 'mix' mode keeps natural samples
    only when their pancake distance is within the curriculum limit)."""

    def _g_codes(self, rng, m, mode, max_d):
        P = self.p
        if mode == "natural":
            return P.random_codes(rng, m)
        lo = 1 if mode == "uniform" else 0
        uni = P.random_codes(rng, m, rng.integers(lo, max_d + 1, m))
        if mode == "uniform":
            return uni
        nat = P.random_codes(rng, m)
        take = (rng.random(m) < 0.5) & (P.code_dist(nat) <= max_d)
        return np.where(take[:, None], nat, uni)


class PermTransformer(nn.Module):
    """Same design as the cube model (run 1 architecture), for n-element permutations."""

    def __init__(self, n, d_model=256, n_layers=6, n_heads=8, d_ff=1024, max_d=45):
        super().__init__()
        self.n = n
        self.tok = nn.Embedding(n + 1, d_model)
        self.idx = nn.Embedding(n + 1, d_model)
        self.seg = nn.Embedding(3, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, 0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n)
        self.dist_head = nn.Linear(d_model, max_d + 1)
        idx = torch.cat([torch.arange(n), torch.tensor([n]), torch.arange(n), torch.arange(n)])
        seg = torch.cat([torch.zeros(n + 1, dtype=torch.long), torch.ones(n, dtype=torch.long),
                         torch.full((n,), 2, dtype=torch.long)])
        self.register_buffer("idx_ids", idx, persistent=False)
        self.register_buffer("seg_ids", seg, persistent=False)

    def forward(self, x):
        n = self.n
        h = self.tok(x) + (self.idx(self.idx_ids) + self.seg(self.seg_ids))[None]
        h = self.norm(self.enc(h))
        return self.head(h[:, 2 * n + 1:]), self.dist_head(h[:, n])

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


class PermLoopedTransformer(nn.Module):
    """The cube's looped design (2 shared layers applied n_loops times, a pass embedding,
    the same output head read after every pass) for n-element permutations."""

    def __init__(self, n, d_model=256, n_layers=2, n_heads=8, d_ff=1024, n_loops=8, max_d=11):
        super().__init__()
        self.n, self.n_loops = n, n_loops
        self.tok = nn.Embedding(n + 1, d_model)
        self.idx = nn.Embedding(n + 1, d_model)
        self.seg = nn.Embedding(3, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, 0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.loop_emb = nn.Embedding(n_loops, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n)
        self.dist_head = nn.Linear(d_model, max_d + 1)
        idx = torch.cat([torch.arange(n), torch.tensor([n]), torch.arange(n), torch.arange(n)])
        seg = torch.cat([torch.zeros(n + 1, dtype=torch.long), torch.ones(n, dtype=torch.long),
                         torch.full((n,), 2, dtype=torch.long)])
        self.register_buffer("idx_ids", idx, persistent=False)
        self.register_buffer("seg_ids", seg, persistent=False)

    def forward(self, x, all_loops=False, hidden=False):
        n = self.n
        h = self.tok(x) + (self.idx(self.idx_ids) + self.seg(self.seg_ids))[None]
        outs, hs = [], []
        for t in range(self.n_loops):
            h = self.enc(h + self.loop_emb.weight[t][None, None])
            if all_loops or t == self.n_loops - 1:
                outs.append(self.head(self.norm(h)[:, 2 * n + 1:]))
            if hidden:
                hs.append(self.norm(h)[:, n].float())
        dist = self.dist_head(self.norm(h)[:, n])
        if hidden:
            return outs, dist, hs
        return (outs if all_loops else outs[-1]), dist

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def _perm_x(A, B, n):
    x = np.concatenate([A, np.full((len(A), 1), n), B, A], axis=1)
    return torch.from_numpy(x.astype(np.int64))


@torch.no_grad()
def _looped_outputs(model, A, B, n, device):
    model.eval()
    outs, hs, ds = [], [], []
    for i in range(0, len(A), 2048):
        x = _perm_x(A[i:i + 2048], B[i:i + 2048], n).to(device)
        with _amp(device):
            o, dl, h = model(x, all_loops=True, hidden=True)
        outs.append(torch.stack([oo.argmax(-1) for oo in o]).cpu().numpy())
        hs.append(torch.stack(h).cpu().numpy())
        ds.append(dl.argmax(-1).cpu().numpy())
    return np.concatenate(outs, 1), np.concatenate(hs, 1), np.concatenate(ds)


def _looped_per_pass(model, P, v, n, device):
    """Share of pairs whose output after each pass is legal / a valid midpoint, by distance."""
    outs, _, _ = _looped_outputs(model, v["A"], v["B"], n, device)
    res = {}
    for d in range(1, P.max_d + 1):
        m = v["D"] == d
        if not m.any():
            continue
        row = []
        for t in range(outs.shape[0]):
            r = P.verify(v["A"][m], v["B"][m], outs[t][m])
            row.append({"legal": float(r["legal"].mean()), "valid": float(r["midpoint"].mean())})
        res[str(d)] = row
    return res


def _looped_probe(model, P, S, n, device, quick):
    """Linear read-out of d(A,B) from the separator position after each pass (as for the cube):
    ridge fit on training-split pairs, scored on never-seen displacements, by distance."""
    rng = np.random.default_rng(777)
    tr = S.sample(2000 if quick else 24000, "train", rng, mode="uniform")
    te = S.sample(1000 if quick else 11000, "test_heldout_G", rng, mode="uniform")
    _, htr, _ = _looped_outputs(model, tr["A"], tr["B"], n, device)
    _, hte, _ = _looped_outputs(model, te["A"], te["B"], n, device)
    K = P.max_d + 1
    Y = np.eye(K)[tr["D"]]
    out = []
    for t in range(htr.shape[0]):
        X = np.c_[htr[t], np.ones(len(htr[t]))]
        w = np.linalg.solve(X.T @ X + 1e-2 * np.eye(X.shape[1]), X.T @ Y)
        pred = (np.c_[hte[t], np.ones(len(hte[t]))] @ w).argmax(1)
        ok = pred == te["D"]
        out.append({"overall": float(ok.mean()),
                    "by_d": {str(d): float(ok[te["D"] == d].mean()) for d in np.unique(te["D"])}})
    return out


def control_sn(device, work, n=10, steps=30000, quick=False, puzzle="sn", ckpt=None, notify=print,
               looped=False, accum=1):
    """puzzle="sn": adjacent swaps (distance = inversions, easy); "pancake": prefix
    reversals (distance from a BFS table, hard).  Same model and training either way."""
    if puzzle == "pancake":
        P = PancakePuzzle(n, cache=os.path.join(work, f"pancake{n}_dist.npy"))
        P.check()
        S = PancakeSampler(P)
        print("pancake distance counts:", P.counts.tolist())
    else:
        P = PermPuzzle(n)
        S = PermSampler(P)
    if looped:      # the cube's run 3a design: 2 layers x 8 passes, step supervision
        model = (PermLoopedTransformer(n, 128, 2, 4, 512, 8, P.max_d) if quick else
                 PermLoopedTransformer(n, max_d=P.max_d)).to(device)
    else:
        model = (PermTransformer(n, 128, 4, 4, 512, P.max_d) if quick else PermTransformer(n, max_d=P.max_d)).to(device)
    print(f"control puzzle ({puzzle}): permutations of {n} ({math.factorial(n):,} states, max distance {P.max_d});"
          f" model {model.n_params():,} parameters")
    erng = np.random.default_rng(12345)
    n_eval = 1000 if quick else 5000
    evs = {f"{s}/{m}": S.sample(n_eval, s, erng, mode=m)
           for s in ("test_iid", "test_heldout_G", "test_heldout_states") for m in ("natural", "uniform")}
    for k, v in evs.items():   # independent label check
        r = P.verify(v["A"], v["B"], v["C"]); assert r["midpoint"].all(), k
    curr_end = int(0.4 * steps)

    def max_d_at(step):
        return int(min(P.max_d, 2 + (P.max_d - 2) * step / max(1, curr_end)))

    def batch_fn(rng, step):
        return S.sample(256 if quick else 1024, "train", rng, mode="mix", max_d=max_d_at(step))

    def loss_fn(model, b):
        x = _perm_x(b["A"], b["B"], n).to(device)
        y = torch.from_numpy(b["C"].astype(np.int64)).to(device)
        d = torch.from_numpy(b["D"].astype(np.int64)).to(device)
        if looped:
            ps = torch.from_numpy(pancake_path_states(P, b["A"], b["B"], model.n_loops).astype(np.int64)).to(device)
            outs, dl = model(x, all_loops=True)
            lc = sum(F.cross_entropy(o.float().reshape(-1, n), ps[t].reshape(-1))
                     for t, o in enumerate(outs)) / len(outs)
            return lc + 0.1 * F.cross_entropy(dl.float(), d), {"max-d": b["max_d"]}
        o, dl = model(x)
        return (F.cross_entropy(o.float().reshape(-1, n), y.reshape(-1)) +
                0.1 * F.cross_entropy(dl.float(), d)), {"max-d": b["max_d"]}

    @torch.no_grad()
    def predict(v):
        model.eval()
        outs, ds = [], []
        for i in range(0, len(v["A"]), 4096):
            x = _perm_x(v["A"][i:i + 4096], v["B"][i:i + 4096], n).to(device)
            with _amp(device):
                o, dl = model(x)
            outs.append(o.argmax(-1).cpu().numpy()); ds.append(dl.argmax(-1).cpu().numpy())
        return np.concatenate(outs), np.concatenate(ds)

    def eval_fn(step):
        v = evs["test_iid/uniform"]
        C, dp = predict(v)
        r = P.verify(v["A"], v["B"], C)
        out = {"valid": float(r["midpoint"].mean()), "dist_acc": float((dp == v["D"]).mean()),
               "max_d": max_d_at(step)}
        print(f"  [eval] step {step}: (max-d {out['max_d']}) uniform valid midpoint {out['valid']:.4f}"
              f"  exact distance {out['dist_acc']:.4f}", flush=True)
        if step % 10000 == 0:
            notify(f"step {step:,}/{steps:,}: curriculum max distance {out['max_d']}, valid midpoint "
                   f"{out['valid']:.3f}, exact distance {out['dist_acc']:.3f}")
        return out

    ck = ckpt or os.path.join(work, "control_sn.pt")
    evals = generic_train(model, batch_fn, loss_fn, steps, device, ck, eval_fn=eval_fn,
                          eval_every=200 if quick else 2000)
    model.load_state_dict(torch.load(ck, map_location=device, weights_only=False)["model"])
    res = {"experiment": ("control_sn" if puzzle == "sn" else "control_pancake") + ("_looped" if looped else ""),
           "puzzle": puzzle, "looped": looped,
           "n": n, "states": math.factorial(n), "max_d": P.max_d,
           "n_params": model.n_params(), "steps": steps, "evals": evals}
    if puzzle == "pancake":
        res["distance_counts"] = P.counts.tolist()
    if looped:
        res["per_pass"] = _looped_per_pass(model, P, evs["test_heldout_G/uniform"], n, device)
        res["probe"] = _looped_probe(model, P, S, n, device, quick)
    for k, v in evs.items():
        C, dp = predict(v)
        r = P.verify(v["A"], v["B"], C)
        per = {}
        bins = ([(d, d) for d in range(P.max_d + 1)] if puzzle == "pancake" else
                [(0, 5), (6, 10), (11, 15), (16, 20), (21, 25), (26, 30), (31, 35), (36, 40), (41, 45)])
        for lo, hi in bins:
            m = (v["D"] >= lo) & (v["D"] <= hi)
            if m.any():
                per[str(lo) if lo == hi else f"{lo}-{hi}"] = {"n": int(m.sum()), "valid": float(r["midpoint"][m].mean()),
                                     "dist_exact": float((dp[m] == v["D"][m]).mean())}
        res[k] = {"valid": float(r["midpoint"].mean()), "legal": float(r["legal"].mean()),
                  "dist_exact": float((dp == v["D"]).mean()), "by_distance": per}
    return res


# ===========================================================================
# 4. Exact sticker-error analysis of a trained cube model
# ===========================================================================
def sticker_errors(model, table, eval_sets, device, per_d=100, quick=False):
    data = eval_sets["test_iid/uniform"]
    rng = np.random.default_rng(3)
    A_c = cube2.perms_to_color_ids(data["A"]); B_c = cube2.perms_to_color_ids(data["B"])
    pred = mm.predict_colors(model, A_c, B_c, device)
    P, ok = mm.colors_to_perms(pred)
    v = cube2.verify_midpoints(table, data["A"], data["B"], P)
    rand = cube2.perms_to_color_ids(cube2.random_states(table, len(pred), rng))
    out = {}
    for d in range(1, 12):
        idx = np.flatnonzero(data["D"] == d)
        if not len(idx):
            continue
        idx = idx[:per_d if not quick else 20]
        rows = {"model": [], "copy_A": [], "random_state": []}
        for i in idx:
            mids, _ = cube2.all_midpoints(table, data["A"][i], data["B"][i])
            M = cube2.perms_to_color_ids(mids)
            for name, guess in (("model", pred[i]), ("copy_A", A_c[i]), ("random_state", rand[i])):
                rows[name].append(int((M != guess[None]).sum(1).min()))
        legal = ok[idx] & v["legal"][idx]
        excess = (v["dAC"][idx] + v["dCB"][idx] - v["D"][idx])[legal]
        out[d] = {"n": int(len(idx)),
                  **{f"{k}_mean_wrong_stickers": float(np.mean(r)) for k, r in rows.items()},
                  "model_wrong_sticker_hist": np.bincount(rows["model"], minlength=25).tolist(),
                  "model_within_1_sticker": float(np.mean(np.array(rows["model"]) <= 1)),
                  "model_legal": float(legal.mean()),
                  "legal_but_wrong_excess_moves": np.bincount(excess[excess > 0], minlength=1).tolist()}
        print(f"  D={d:2d}: wrong stickers vs NEAREST valid midpoint (of 24): model {out[d]['model_mean_wrong_stickers']:.1f}"
              f" | copy A {out[d]['copy_A_mean_wrong_stickers']:.1f} | random {out[d]['random_state_mean_wrong_stickers']:.1f}"
              f" | model within 1 sticker {out[d]['model_within_1_sticker']:.2f}", flush=True)
    return out


# ===========================================================================
# 5. Long focused distance-7 run (follow-up to memorize_d7)
# ===========================================================================
def _pad_moves(m, width):
    out = np.full((len(m), width), -1, np.int8)
    w = min(width, m.shape[1])
    out[:, :w] = m[:, :w]
    return out


def long_d7(table, sampler, eval_sets, device, work, init_ckpt, steps=20000,
            replay_frac=0.25, quick=False):
    """Fine-tune run 2's model on ALL training displacements at distance 7 for
    `steps` steps, with `replay_frac` of each batch drawn from distances 0-6 so
    shorter distances are not forgotten.  Tracks D=7 fit, D=7 on unseen
    displacements, and retention of D=4-6 on unseen displacements."""
    g_train7 = sampler._g_pool_by_d(md.TRAIN_BUCKETS)[7]
    g_held7 = sampler._g_pool_by_d([md.HELDOUT_G_BUCKET])[7]
    states = np.flatnonzero(np.isin(sampler.bucket, md.TRAIN_BUCKETS))
    ck0 = torch.load(init_ckpt, map_location=device, weights_only=False)
    model = mm.MidpointTransformer(mm.ModelConfig(**ck0["model_cfg"])).to(device)
    model.load_state_dict(ck0["model"])
    L = model.cfg.n_loops
    deep = model.cfg.deep_supervision and L > 1
    bs = 256 if quick else 1024
    n_rep = int(round(bs * replay_frac))

    def make7(rng, n, gidx):
        A = table.perms[states[rng.integers(0, len(states), n)]]
        B = cube2.compose(A, table.perms[gidx[rng.integers(0, len(gidx), n)]]).astype(np.uint8)
        C, D, mv = cube2.canonical_midpoints(table, A, B)
        return {"A": A, "B": B, "C": C, "D": D, "moves": _pad_moves(mv, L)}

    def batch_fn(rng, step):
        b = make7(rng, bs - n_rep, g_train7)
        if n_rep:
            r = sampler.sample(n_rep, "train", rng, dist_mode="uniform", min_d=0, max_d=6)
            r["moves"] = _pad_moves(r["moves"], L)
            b = {k: np.concatenate([b[k], r[k]]) for k in b}
        return b

    def loss_fn(model, b):
        x, y, d = mm.batch_to_tensors(b, device)
        if deep:
            ps = cube2.path_states(b["A"], b["moves"], L)
            ys = torch.from_numpy(cube2.perms_to_color_ids(ps.reshape(-1, 24)).reshape(L, -1, 24)
                                  .astype(np.int64)).to(device)
            outs, dlog = model(x, all_loops=True)
            lc = sum(F.cross_entropy(o.float().reshape(-1, 6), ys[t].reshape(-1))
                     for t, o in enumerate(outs)) / L
        else:
            o, dlog = model(x)
            lc = F.cross_entropy(o.float().reshape(-1, 6), y.reshape(-1))
        return lc + 0.1 * F.cross_entropy(dlog.float(), d), {}

    erng = np.random.default_rng(5)
    n_e = 500 if quick else 2000
    fit_set, held_set = make7(erng, n_e, g_train7), make7(erng, n_e, g_held7)
    hg = eval_sets["test_heldout_G/uniform"]
    keep = np.flatnonzero((hg["D"] >= 4) & (hg["D"] <= 6))[: (300 if quick else 3000)]
    ret_set = {k: v[keep] for k, v in hg.items()}

    def eval_fn(step):
        a = mm.evaluate(model, table, fit_set, device)["valid_midpoint"]
        b = mm.evaluate(model, table, held_set, device)["valid_midpoint"]
        c = mm.evaluate(model, table, ret_set, device)["valid_midpoint"]
        print(f"  [eval] step {step}: D=7 fit {a:.4f} | D=7 unseen displacements {b:.4f}"
              f" | D=4-6 unseen displacements (retention) {c:.4f}", flush=True)
        return {"fit7": a, "heldout7": b, "retention_4_6": c}

    evals = generic_train(model, batch_fn, loss_fn, steps, device, os.path.join(work, "long_d7.pt"),
                          lr=3e-4, warmup=200, eval_fn=eval_fn, eval_every=100 if quick else 1000)
    model.load_state_dict(torch.load(os.path.join(work, "long_d7.pt"), map_location=device,
                                     weights_only=False)["model"])
    res = {"experiment": "long_d7", "steps": steps, "replay_frac": replay_frac,
           "n_train_displacements_d7": int(len(g_train7)), "evals": evals}
    for split in ("test_iid/uniform", "test_heldout_G/uniform"):
        r = mm.evaluate(model, table, eval_sets[split], device)
        res[split] = {int(d): v["valid_midpoint"] for d, v in r["per_distance"].items()}
    return res


def long_dk(table, sampler, eval_sets, device, work, init_ckpt, target_d=8, steps=30000,
            replay_frac=0.25, batch_size=1024, lr=3e-4, eval_every=1000, probe_every=5000,
            quick=False, notify=None):
    """Generalisation of long_d7 to any distance K (used for long_d8, starting from run 3a).
    Fine-tunes on ALL training displacements at distance K, with `replay_frac` of each batch
    drawn uniformly from distances 0..K-1.  Every `eval_every` steps: distance-K midpoints on
    seen and on unseen displacements, and retention of K-3..K-1 on unseen displacements.
    Every `probe_every` steps: the linear distance probe (same method as `probe`), recording
    how well distance K can be read after each pass.  Resumable from work/checkpoints/last.pt;
    the final model is written to work/checkpoints/best.pt in the format run_experiment reads."""
    say = notify or (lambda m: None)
    K = int(target_d)
    gK = sampler._g_pool_by_d(md.TRAIN_BUCKETS)[K]
    gK_held = sampler._g_pool_by_d([md.HELDOUT_G_BUCKET])[K]
    states = np.flatnonzero(np.isin(sampler.bucket, md.TRAIN_BUCKETS))
    ck0 = torch.load(init_ckpt, map_location=device, weights_only=False)
    mcfg = mm.ModelConfig(**ck0["model_cfg"])
    model = mm.MidpointTransformer(mcfg).to(device)
    model.load_state_dict(ck0["model"])
    L = model.cfg.n_loops
    deep = model.cfg.deep_supervision and L > 1
    bs = batch_size
    n_rep = int(round(bs * replay_frac))
    ckdir = os.path.join(work, "checkpoints")
    os.makedirs(ckdir, exist_ok=True)

    def makeK(rng, n, gidx):
        A = table.perms[states[rng.integers(0, len(states), n)]]
        B = cube2.compose(A, table.perms[gidx[rng.integers(0, len(gidx), n)]]).astype(np.uint8)
        C, D, mv = cube2.canonical_midpoints(table, A, B)
        return {"A": A, "B": B, "C": C, "D": D, "moves": _pad_moves(mv, L)}

    def batch_fn(rng, step):
        b = makeK(rng, bs - n_rep, gK)
        if n_rep:
            r = sampler.sample(n_rep, "train", rng, dist_mode="uniform", min_d=0, max_d=K - 1)
            r["moves"] = _pad_moves(r["moves"], L)
            b = {k: np.concatenate([b[k], r[k]]) for k in b}
        return b

    def loss_fn(model, b):
        x, y, d = mm.batch_to_tensors(b, device)
        if deep:
            ps = cube2.path_states(b["A"], b["moves"], L)
            ys = torch.from_numpy(cube2.perms_to_color_ids(ps.reshape(-1, 24)).reshape(L, -1, 24)
                                  .astype(np.int64)).to(device)
            outs, dlog = model(x, all_loops=True)
            lc = sum(F.cross_entropy(o.float().reshape(-1, 6), ys[t].reshape(-1))
                     for t, o in enumerate(outs)) / L
        else:
            o, dlog = model(x)
            lc = F.cross_entropy(o.float().reshape(-1, 6), y.reshape(-1))
        return lc + 0.1 * F.cross_entropy(dlog.float(), d), {}

    erng = np.random.default_rng(5)
    n_e = 300 if quick else 2000
    fit_set, held_set = makeK(erng, n_e, gK), makeK(erng, n_e, gK_held)
    hg = eval_sets["test_heldout_G/uniform"]
    keep = np.flatnonzero((hg["D"] >= K - 3) & (hg["D"] <= K - 1))[: (300 if quick else 3000)]
    ret_set = {k: v[keep] for k, v in hg.items()}

    def eval_fn(step):
        a = mm.evaluate(model, table, fit_set, device)["valid_midpoint"]
        b = mm.evaluate(model, table, held_set, device)["valid_midpoint"]
        c = mm.evaluate(model, table, ret_set, device)["valid_midpoint"]
        row = {f"fit{K}": a, f"heldout{K}": b, f"retention_{K-3}_{K-1}": c}
        msg = (f"step {step:,}: D={K} seen {a:.3f} | D={K} unseen displacements {b:.3f}"
               f" | D={K-3}-{K-1} unseen (retention) {c:.3f}")
        if step % probe_every == 0 or step == steps:
            pr = probe(model, table, sampler, device, n_train=12000, n_test=5500, quick=quick)
            accK = [r["test_heldout_G"]["by_distance"][K] for r in pr["by_pass"]]
            row[f"probe{K}_by_pass"] = accK
            row["probe_overall_last"] = pr["by_pass"][-1]["test_heldout_G"]["overall"]
            msg += f" | D={K} readable after last pass {accK[-1]:.2f} (best pass {max(accK):.2f})"
        say(msg)
        return row

    evals = generic_train(model, batch_fn, loss_fn, steps, device, os.path.join(ckdir, "last.pt"),
                          lr=lr, warmup=200, eval_fn=eval_fn, eval_every=eval_every,
                          log_every=50 if quick else 200)
    ck = torch.load(os.path.join(ckdir, "last.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    train_cfg = {"experiment": f"long_d{K}", "init_ckpt": init_ckpt, "init_step": ck0.get("step"),
                 "target_d": K, "steps": steps, "batch_size": bs, "replay_frac": replay_frac, "lr": lr,
                 "n_train_displacements": int(len(gK)),
                 "views_per_displacement": steps * (bs - n_rep) / max(len(gK), 1)}
    tmp = os.path.join(ckdir, "best.pt.tmp")
    torch.save({"model": model.state_dict(), "step": ck["step"], "model_cfg": ck0["model_cfg"],
                "train_cfg": train_cfg, "train_state": {"evals": evals}}, tmp)
    os.replace(tmp, os.path.join(ckdir, "best.pt"))
    return model, evals, train_cfg


# ===========================================================================
# 6. Linear probes: does each pass "know" d(A, B)?
# ===========================================================================
@torch.no_grad()
def _pass_features(model, x):
    """Pooled features after each pass: [SEP token, mean of output slots],
    plus the input embedding as pass 0."""
    h = model.tok(x) + (model.facelet(model.fac_ids) + model.segment(model.seg_ids))[None]
    feats = []
    def pool(z):
        z = model.norm(z)
        return torch.cat([z[:, 24], z[:, 49:].mean(1)], dim=1).float()
    feats.append(pool(h))
    for t in range(model.cfg.n_loops):
        if model.cfg.n_loops > 1:
            h = h + model.loop_emb.weight[t][None, None]
        h = model.enc(h)
        feats.append(pool(h))
    return feats


def probe(model, table, sampler, device, n_train=24000, n_test=11000, quick=False):
    model.eval()
    rng = np.random.default_rng(11)
    if quick:
        n_train, n_test = 3000, 1100
    tr = sampler.sample(n_train, "train", rng, dist_mode="uniform", min_d=1, max_d=11)
    te = {s: sampler.sample(n_test, s, rng, dist_mode="uniform", min_d=1, max_d=11)
          for s in ("test_iid", "test_heldout_G")}

    def features(data):
        out = None
        for i in range(0, len(data["D"]), 2048):
            sub = {k: v[i:i + 2048] for k, v in data.items()}
            x, _, _ = mm.batch_to_tensors(sub, device)
            f = _pass_features(model, x)
            out = [a.cpu() for a in f] if out is None else [torch.cat([o, a.cpu()]) for o, a in zip(out, f)]
        return out

    Ftr = features(tr)
    Fte = {s: features(v) for s, v in te.items()}
    ytr = torch.from_numpy(tr["D"].astype(np.int64))
    res = {"passes": len(Ftr) - 1, "by_pass": []}
    for p in range(len(Ftr)):
        mu, sd = Ftr[p].mean(0), Ftr[p].std(0) + 1e-5
        X = ((Ftr[p] - mu) / sd).to(device)
        lin = nn.Linear(X.shape[1], 12).to(device)
        opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=1e-4)
        for _ in range(600):
            opt.zero_grad(); F.cross_entropy(lin(X), ytr.to(device)).backward(); opt.step()
        row = {"pass": p}
        with torch.no_grad():
            for s, Fs in Fte.items():
                pred = lin(((Fs[p] - mu) / sd).to(device)).argmax(1).cpu().numpy()
                D = te[s]["D"]
                row[s] = {"overall": float((pred == D).mean()),
                          "by_distance": {int(d): float((pred[D == d] == d).mean()) for d in range(1, 12)}}
        res["by_pass"].append(row)
        bd = row["test_heldout_G"]["by_distance"]
        print(f"  pass {p}: probe accuracy for d(A,B) on unseen displacements: overall "
              f"{row['test_heldout_G']['overall']:.3f} | " +
              " ".join(f"{d}:{bd[d]:.2f}" for d in range(1, 12)), flush=True)
    return res


# ===========================================================================
# 7. Legal-output projection (no retraining)
# ===========================================================================
@torch.no_grad()
def predict_logprobs(model, A_c, B_c, device, batch_size=4096):
    try:
        return _predict_logprobs(model, A_c, B_c, device, batch_size)
    except RuntimeError as e:   # batch size changes only speed: halve on GPU out-of-memory
        if "out of memory" not in str(e).lower() or batch_size <= 64:
            raise
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return predict_logprobs(model, A_c, B_c, device, batch_size // 2)


@torch.no_grad()
def _predict_logprobs(model, A_c, B_c, device, batch_size):
    model.eval()
    out = []
    for i in range(0, len(A_c), batch_size):
        x = torch.from_numpy(mm.encode_inputs(A_c[i:i + batch_size], B_c[i:i + batch_size])).to(device)
        with _amp(device):
            lg, _ = model(x)
        out.append(F.log_softmax(lg.float(), -1).cpu().numpy())
    return np.concatenate(out)


def _legal_triples(table, n=60000, seed=0):
    """For each corner slot: every colour triple a legal state can show there,
    with its piece id.  Slot 7 (DBL) only ever shows the solved DBL corner."""
    rng = np.random.default_rng(seed)
    P = table.perms[rng.integers(0, len(table.perms), n)]
    C = cube2.SOLVED_COLOR_IDS[P]
    pieces = {frozenset(cube2.SOLVED_COLOR_IDS[s].tolist()): k for k, s in enumerate(cube2.CORNER_SLOTS)}
    trip = []
    for s, slot in enumerate(cube2.CORNER_SLOTS):
        u = np.unique(C[:, slot], axis=0)
        trip.append((u, np.array([pieces[frozenset(t.tolist())] for t in u])))
    return trip


def project_legal(logp, table, trip):
    """Highest-scoring LEGAL sticker string for each row of log-probabilities:
    assign the 7 movable corner pieces to the 7 movable slots (Hungarian
    algorithm on the best orientation per slot/piece), then, if the corner twists
    do not add up, try every single re-orientation and keep the best legal one."""
    from scipy.optimize import linear_sum_assignment
    n = len(logp)
    S = cube2.CORNER_SLOTS
    # score[s] : (n, n_triples_s)
    score = [sum(logp[:, S[s][j], trip[s][0][:, j]] for j in range(3)) for s in range(8)]
    best_tri = np.zeros((n, 7, 7), np.int64)      # slot, piece -> triple index
    best_sc = np.full((n, 7, 7), -1e9)
    for s in range(7):
        for k, p in enumerate(trip[s][1]):
            if p == 7:
                continue
            better = score[s][:, k] > best_sc[:, s, p]
            best_sc[better, s, p] = score[s][better, k]
            best_tri[better, s, p] = k
    dbl = trip[7][0][0]
    out = np.zeros((n, 24), np.uint8)
    out[:, S[7]] = dbl
    assign = np.zeros((n, 7), np.int64)
    for i in range(n):
        r, c = linear_sum_assignment(-best_sc[i])
        assign[i, r] = c
    for s in range(7):
        out[:, S[s]] = trip[s][0][best_tri[np.arange(n), s, assign[:, s]]]
    P, ok = mm.colors_to_perms(out)
    legal = ok & (table.index_of(P) >= 0)
    bad = np.flatnonzero(~legal)
    if len(bad):
        cands, owners, scs = [], [], []
        for i in bad:
            base_sc = sum(best_sc[i, s, assign[i, s]] for s in range(7))
            for s in range(7):
                p = assign[i, s]
                for k in np.flatnonzero(trip[s][1] == p):
                    if k == best_tri[i, s, p]:
                        continue
                    c = out[i].copy(); c[S[s]] = trip[s][0][k]
                    cands.append(c); owners.append(i)
                    scs.append(base_sc - best_sc[i, s, p] + score[s][i, k])
        cands, owners, scs = np.array(cands), np.array(owners), np.array(scs)
        Pc, okc = mm.colors_to_perms(cands)
        lc = okc & (table.index_of(Pc) >= 0)
        for i in bad:
            m = np.flatnonzero((owners == i) & lc)
            if len(m):
                out[i] = cands[m[np.argmax(scs[m])]]
    return out


def legal_projection(model, table, eval_sets, device, quick=False):
    trip = _legal_triples(table)
    res = {}
    for split in ("test_iid/uniform", "test_heldout_G/uniform"):
        data = eval_sets[split]
        if quick:
            data = {k: v[:1500] for k, v in data.items()}
        A_c, B_c = cube2.perms_to_color_ids(data["A"]), cube2.perms_to_color_ids(data["B"])
        logp = predict_logprobs(model, A_c, B_c, device)
        raw = logp.argmax(-1).astype(np.uint8)
        proj = project_legal(logp, table, trip)
        r = {}
        for name, C in (("raw", raw), ("projected", proj)):
            P, ok = mm.colors_to_perms(C)
            v = cube2.verify_midpoints(table, data["A"], data["B"], P)
            legal = ok & v["legal"]
            r[name] = {"legal": legal, "valid": legal & v["midpoint"],
                       "excess": np.where(legal, v["dAC"] + v["dCB"] - v["D"], -1),
                       "imbalance": np.where(legal, np.abs(v["dAC"] - v["dCB"]), -1)}
        D = data["D"]
        per = {}
        for d in range(1, 12):
            m = D == d
            if not m.any():
                continue
            ex = r["projected"]["excess"][m]
            per[d] = {"n": int(m.sum()),
                      "valid_raw": float(r["raw"]["valid"][m].mean()),
                      "valid_projected": float(r["projected"]["valid"][m].mean()),
                      "legal_projected": float(r["projected"]["legal"][m].mean()),
                      "mean_excess_moves_projected": float(ex[ex >= 0].mean()) if (ex >= 0).any() else None,
                      "excess_hist_projected": np.bincount(ex[ex >= 0], minlength=1).tolist()}
        res[split] = per
        print(f"\n{split}: D | valid raw -> projected | legal after projection | mean extra moves (C on a path A->C->B vs shortest)")
        for d, v in per.items():
            print(f"  {d:2d} | {v['valid_raw']:.3f} -> {v['valid_projected']:.3f} | {v['legal_projected']:.3f} | "
                  f"{v['mean_excess_moves_projected']}", flush=True)
    return res
