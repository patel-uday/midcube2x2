"""
midpoint_data.py -- leakage-controlled sampling of (A, B, C) triples for the
2x2x2 midpoint task, built on the exact distance table in cube2.py.

Generalisation splits (all decided by a fixed hash of the 35-bit state key):
  * every group element g gets a bucket h(g) in 0..9.
  * TRAIN pairs   : h(A), h(B) in 0..7  and  h(A^-1 B) in 0..7
  * test_iid      : same constraints as train, fresh random pairs
  * test_heldout_G: h(A), h(B) in 0..7  but  h(A^-1 B) == 9
                    -> the relative displacement A^-1 B was never seen in training
  * test_heldout_states: h(A) == h(B) == 8 (endpoints never seen in training),
                    h(A^-1 B) in 0..7
Exact duplicate pairs between train and test are therefore impossible for the
held-out splits, and for test_iid the collision probability is ~1e-6 (and we
remove any that occur from a reserved list).

Distance mix: the natural distance distribution of random pairs is dominated by
D = 8..10 (D <= 4 has probability < 1e-3), so training uses a mixture of
`natural` pairs and pairs whose distance is drawn uniformly from 1..11.
"""
from __future__ import annotations

import numpy as np
import cube2

TRAIN_BUCKETS = np.arange(8)
HELDOUT_STATE_BUCKET = 8
HELDOUT_G_BUCKET = 9


def bucket_of_keys(keys: np.ndarray) -> np.ndarray:
    x = keys.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    x ^= x >> np.uint64(29)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(32)
    return (x % np.uint64(10)).astype(np.int8)


class PairSampler:
    def __init__(self, table: cube2.DistanceTable):
        self.t = table
        self.bucket = bucket_of_keys(table.keys)
        self.n_dist = len(table.counts)

    def _pool(self, buckets):
        return np.flatnonzero(np.isin(self.bucket, buckets))

    def _g_pool_by_d(self, g_buckets):
        ok = np.isin(self.bucket, g_buckets)
        return [np.flatnonzero(ok & (self.t.dist == d)) for d in range(self.n_dist)]

    def sample(self, n: int, split: str, rng: np.random.Generator,
               dist_mode: str = "mix", uniform_frac: float = 0.5,
               min_d: int = 1, max_d: int = 11, rand_tiebreak: bool = False):
        """Return dict with A, B, C (uint8 perms), D (int16)."""
        if split in ("train", "val", "test_iid"):
            sb, gb = TRAIN_BUCKETS, TRAIN_BUCKETS
        elif split == "test_heldout_G":
            sb, gb = TRAIN_BUCKETS, [HELDOUT_G_BUCKET]
        elif split == "test_heldout_states":
            sb, gb = [HELDOUT_STATE_BUCKET], TRAIN_BUCKETS
        else:
            raise ValueError(split)
        key = (tuple(sb), tuple(gb))
        if not hasattr(self, "_cache"):
            self._cache, self._gcache = {}, {}
        if key not in self._cache:
            self._cache[key] = (self._pool(sb), self._g_pool_by_d(gb))
        state_pool, g_by_d = self._cache[key]
        max_d = min(max_d, self.n_dist - 1)
        nonempty = np.array([d for d in range(min_d, max_d + 1) if len(g_by_d[d])])
        gkey = (key, min_d, max_d)
        if gkey not in self._gcache:     # natural part restricted to [min_d, max_d]
            self._gcache[gkey] = np.concatenate([g_by_d[d] for d in nonempty])
        g_all = self._gcache[gkey]

        As, Gs = [], []
        need = n
        while need > 0:
            m = int(need * 1.6) + 16
            if dist_mode == "natural":
                gi = g_all[rng.integers(0, len(g_all), m)]
            else:
                n_uni = int(round(m * (1.0 if dist_mode == "uniform" else uniform_frac)))
                ds = rng.choice(nonempty, n_uni)
                gi_u = np.array([g_by_d[d][rng.integers(len(g_by_d[d]))] for d in ds], dtype=np.int64)
                gi_n = g_all[rng.integers(0, len(g_all), m - n_uni)]
                gi = np.concatenate([gi_u, gi_n])
            A = self.t.perms[state_pool[rng.integers(0, len(state_pool), m)]]
            G = self.t.perms[gi]
            B = cube2.compose(A, G)
            bi = self.t.index_of(B)
            keep = np.isin(self.bucket[bi], sb)
            As.append(A[keep]); Gs.append(G[keep])
            need -= int(keep.sum())
        A = np.concatenate(As)[:n]
        G = np.concatenate(Gs)[:n]
        perm = rng.permutation(n)
        A, G = A[perm], G[perm]
        B = cube2.compose(A, G).astype(np.uint8)
        C, D, moves = cube2.canonical_midpoints(self.t, A, B,
                                                rng=rng if rand_tiebreak else None)
        return {"A": A.astype(np.uint8), "B": B, "C": C.astype(np.uint8), "D": D,
                "moves": moves}


def make_eval_sets(sampler: PairSampler, n_per_split: int, seed: int = 12345):
    """Fixed evaluation sets.  Each split has a `natural` part (true random-pair
    distribution) and a `uniform` part (balanced over distances 1..11)."""
    rng = np.random.default_rng(seed)
    out = {}
    for split in ("val", "test_iid", "test_heldout_G", "test_heldout_states"):
        for mode in ("natural", "uniform"):
            out[f"{split}/{mode}"] = sampler.sample(n_per_split, split, rng, dist_mode=mode)
    return out


def verify_dataset(table: cube2.DistanceTable, data: dict) -> None:
    """Independent re-verification of stored labels using only the distance
    table: legality of A, B, C; recomputed distance; geodesic midpoint."""
    for name in ("A", "B", "C"):
        assert (table.index_of(data[name]) >= 0).all(), f"illegal {name}"
    v = cube2.verify_midpoints(table, data["A"], data["B"], data["C"])
    assert (v["D"] == data["D"]).all(), "distance mismatch"
    assert v["strict"].all(), "label is not an exact floor(D/2) geodesic midpoint"
