"""
cube2.py -- exact 2x2x2 Rubik's Cube model, complete distance table, and
geodesic-midpoint utilities.

Conventions
-----------
* Facelet (sticker) indices 0..23, four per face in the order U R F D L B.
  Within a face, stickers are numbered in reading order on the standard net:
    U: seen from above, B edge at top      -> 0 BL, 1 BR, 2 FL, 3 FR
    R: seen from the right, U at top       -> 0 UF, 1 UB, 2 DF, 3 DB
    F: seen from the front, U at top       -> 0 UL, 1 UR, 2 DL, 3 DR
    D: seen from below, F edge at top      -> 0 FL, 1 FR, 2 BL, 3 BR
    L: seen from the left, U at top        -> 0 UB, 1 UF, 2 DB, 3 DF
    B: seen from the back, U at top        -> 0 UR, 1 UL, 2 DR, 3 DL
* Sticker string: 24 characters, the colour of each facelet in that order.
  Colours are named after the face they belong to when solved, so the solved
  cube is "UUUURRRRFFFFDDDDLLLLBBBB".
* A state is a permutation P (uint8[24]): the sticker now at position i is the
  sticker that sat at position P[i] in the solved cube.  Its colour string is
  SOLVED_COLORS[P].
* Applying move M (same encoding) to state P gives P[M]  (right action).
  Hence B = A o G with G = A^-1 o B, and d(A, B) = dist(G): the Cayley graph
  is vertex-transitive, so one distance table from the solved state gives
  the distance between ANY two states.
* Frame: the 2x2x2 has no fixed centres, so the 24 whole-cube orientations of
  one physical state are different sticker strings.  We use the standard
  reduction that keeps the DBL corner fixed and turns only U, R, F (9 moves
  in the half-turn metric).  Every sticker string is first normalised into
  this frame by a whole-cube rotation (see `normalize`).  The reduced group
  has exactly 7! * 3^6 = 3,674,160 elements and diameter 11 (HTM).
"""
from __future__ import annotations

import itertools
import numpy as np

N_STICKERS = 24
FACES = "URFDLB"
SOLVED_COLORS = np.array(list("UUUURRRRFFFFDDDDLLLLBBBB"))
COLOR_TO_ID = {c: i for i, c in enumerate(FACES)}
SOLVED_COLOR_IDS = np.array([COLOR_TO_ID[c] for c in SOLVED_COLORS], dtype=np.uint8)

# Published HTM distance distribution of the 2x2x2 (Jerry Bryan, Cube-Lovers 1993)
KNOWN_HTM_COUNTS = [1, 9, 54, 321, 1847, 9992, 50136, 227536, 870072,
                    1887748, 623800, 2644]
GROUP_ORDER = 3_674_160

# ---------------------------------------------------------------------------
# Geometry: every sticker = (cubie position p, outward normal n), x right,
# y up, z front.  Moves are derived from 3-D rotations, not typed by hand.
# ---------------------------------------------------------------------------
_N = {"U": (0, 1, 0), "R": (1, 0, 0), "F": (0, 0, 1),
      "D": (0, -1, 0), "L": (-1, 0, 0), "B": (0, 0, -1)}
_P = {
    "U": [(-1, 1, -1), (1, 1, -1), (-1, 1, 1), (1, 1, 1)],
    "R": [(1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1)],
    "F": [(-1, 1, 1), (1, 1, 1), (-1, -1, 1), (1, -1, 1)],
    "D": [(-1, -1, 1), (1, -1, 1), (-1, -1, -1), (1, -1, -1)],
    "L": [(-1, 1, -1), (-1, 1, 1), (-1, -1, -1), (-1, -1, 1)],
    "B": [(1, 1, -1), (-1, 1, -1), (1, -1, -1), (-1, -1, -1)],
}
STICKER_POS = np.array([_P[f][k] for f in FACES for k in range(4)], dtype=int)
STICKER_NRM = np.array([_N[f] for f in FACES for _ in range(4)], dtype=int)
_LOOKUP = {(tuple(p), tuple(n)): i for i, (p, n) in
           enumerate(zip(STICKER_POS, STICKER_NRM))}

# Clockwise quarter turns (viewed from outside the named face), as integer
# rotation matrices.
_ROT = {
    "U": np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]]),   # x'=-z, z'=x
    "R": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]]),   # y'=z,  z'=-y
    "F": np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]),   # x'=y,  y'=-x
}
_AXIS = {"U": np.array([0, 1, 0]), "R": np.array([1, 0, 0]), "F": np.array([0, 0, 1])}


def _perm_from_rotation(rot: np.ndarray, layer_mask: np.ndarray) -> np.ndarray:
    """Permutation M with new[i] = old[M[i]] for rotating the masked stickers."""
    M = np.arange(N_STICKERS)
    for j in range(N_STICKERS):
        if not layer_mask[j]:
            continue
        p2 = tuple(rot @ STICKER_POS[j])
        n2 = tuple(rot @ STICKER_NRM[j])
        M[_LOOKUP[(p2, n2)]] = j
    return M.astype(np.uint8)


def _compose(P, Q):
    """(P o Q)[i] = P[Q[i]] : apply Q after P."""
    return np.asarray(P)[np.asarray(Q)]


IDENTITY = np.arange(N_STICKERS, dtype=np.uint8)
MOVE_NAMES: list[str] = []
MOVES: list[np.ndarray] = []
for _f in "URF":
    _q = _perm_from_rotation(_ROT[_f], STICKER_POS @ _AXIS[_f] == 1)
    for _k, _suffix in zip((1, 2, 3), ("", "2", "'")):
        _m = IDENTITY.copy()
        for _ in range(_k):
            _m = _compose(_m, _q)
        MOVE_NAMES.append(_f + _suffix)
        MOVES.append(_m.astype(np.uint8))
MOVES_ARR = np.stack(MOVES)                      # (9, 24)
MOVES_INV_ARR = np.stack([np.argsort(m).astype(np.uint8) for m in MOVES])

# Whole-cube rotations (all 24), used only for frame normalisation.
_WHOLE_Q = {f: _perm_from_rotation(_ROT[f], np.ones(N_STICKERS, bool)) for f in "URF"}
_rots = {IDENTITY.tobytes(): IDENTITY}
_frontier = [IDENTITY]
while _frontier:
    _nxt = []
    for r in _frontier:
        for q in _WHOLE_Q.values():
            s = _compose(r, q).astype(np.uint8)
            if s.tobytes() not in _rots:
                _rots[s.tobytes()] = s
                _nxt.append(s)
    _frontier = _nxt
WHOLE_ROTATIONS = np.stack(list(_rots.values()))  # (24, 24)
assert len(WHOLE_ROTATIONS) == 24

# Corner slots: the 3 sticker positions of each cubie.  Slot 7 is DBL.
CORNER_SLOTS = []
for pos in sorted({tuple(p) for p in STICKER_POS}, key=lambda p: (p == (-1, -1, -1), p)):
    CORNER_SLOTS.append([i for i in range(N_STICKERS) if tuple(STICKER_POS[i]) == pos])
CORNER_SLOTS = np.array(CORNER_SLOTS)            # (8, 3)
DBL_SLOT = CORNER_SLOTS[-1]                       # stickers D2, L2, B3
assert set(DBL_SLOT.tolist()) == {14, 18, 23}
KEY_FACELETS = CORNER_SLOTS[:7, 0]                # one facelet of each moving slot
_KEY_BASE = (24 ** np.arange(7)).astype(np.int64)


# ---------------------------------------------------------------------------
# Strings <-> permutations
# ---------------------------------------------------------------------------
def perm_to_string(P) -> str:
    return "".join(SOLVED_COLORS[np.asarray(P)])


def perms_to_color_ids(P: np.ndarray) -> np.ndarray:
    """(n,24) permutations -> (n,24) colour ids in 0..5."""
    return SOLVED_COLOR_IDS[P]


def color_ids_to_strings(C: np.ndarray) -> list[str]:
    return ["".join(FACES[c] for c in row) for row in np.asarray(C)]


_SOLVED_CORNER_SETS = {frozenset(SOLVED_COLORS[s]): s for s in CORNER_SLOTS}


def string_to_perm_raw(s: str) -> np.ndarray | None:
    """Sticker string -> facelet permutation, WITHOUT frame normalisation.
    Returns None if the stickers do not form 8 distinct physical corners."""
    s = s.strip().upper()
    if len(s) != N_STICKERS or any(c not in COLOR_TO_ID for c in s):
        return None
    P = np.zeros(N_STICKERS, dtype=np.uint8)
    seen = set()
    for slot in CORNER_SLOTS:
        cols = [s[i] for i in slot]
        key = frozenset(cols)
        if len(key) != 3 or key not in _SOLVED_CORNER_SETS or key in seen:
            return None
        seen.add(key)
        src = _SOLVED_CORNER_SETS[key]
        for i, c in zip(slot, cols):
            P[i] = [j for j in src if SOLVED_COLORS[j] == c][0]
    return P


def normalize(s: str) -> str | None:
    """Rotate a sticker string (any whole-cube orientation) into the canonical
    frame where the DBL corner shows D/L/B colours on its D/L/B faces.
    Returns None if no rotation achieves that (i.e. not a valid corner set)."""
    s = s.strip().upper()
    if len(s) != N_STICKERS:
        return None
    arr = np.array(list(s))
    target = SOLVED_COLORS[DBL_SLOT]
    for R in WHOLE_ROTATIONS:
        t = arr[R]
        if np.array_equal(t[DBL_SLOT], target):
            return "".join(t)
    return None


# ---------------------------------------------------------------------------
# Exact distance table by breadth-first search over the whole group
# ---------------------------------------------------------------------------
def perm_keys(P: np.ndarray) -> np.ndarray:
    """Injective integer key for group elements (DBL fixed)."""
    P = np.atleast_2d(P)
    return (P[:, KEY_FACELETS].astype(np.int64) * _KEY_BASE).sum(axis=1)


class DistanceTable:
    """All 3,674,160 states of the reduced 2x2x2 group with exact HTM distance
    from solved, stored sorted by key.  Memory ~120 MB."""

    def __init__(self, verbose: bool = True):
        frontier = IDENTITY[None, :].copy()
        all_perms = [frontier]
        all_keys = [perm_keys(frontier)]
        all_dist = [np.zeros(1, np.int8)]
        visited = np.sort(all_keys[0])
        d = 0
        while len(frontier):
            nb = frontier[:, MOVES_ARR].reshape(-1, N_STICKERS)  # P o M for all M
            k = perm_keys(nb)
            k, idx = np.unique(k, return_index=True)
            nb = nb[idx]
            new = ~np.isin(k, visited, assume_unique=True)
            frontier, k = nb[new], k[new]
            if len(frontier) == 0:
                break
            d += 1
            all_perms.append(frontier)
            all_keys.append(k)
            all_dist.append(np.full(len(k), d, np.int8))
            visited = np.sort(np.concatenate([visited, k]))
            if verbose:
                print(f"  distance {d:2d}: {len(k):>9,d} states")
        keys = np.concatenate(all_keys)
        order = np.argsort(keys)
        self.keys = keys[order]
        self.perms = np.concatenate(all_perms)[order]
        self.dist = np.concatenate(all_dist)[order]
        self.counts = np.bincount(self.dist).tolist()
        self.by_distance = [np.flatnonzero(self.dist == i) for i in range(len(self.counts))]

    # -- lookups ----------------------------------------------------------
    def index_of(self, P: np.ndarray) -> np.ndarray:
        """Row index of each permutation, or -1 if it is not a group element."""
        P = np.atleast_2d(P)
        k = perm_keys(P)
        i = np.searchsorted(self.keys, k)
        i = np.clip(i, 0, len(self.keys) - 1)
        ok = (self.keys[i] == k) & (self.perms[i] == P).all(axis=1)
        return np.where(ok, i, -1)

    def dist_of(self, P: np.ndarray) -> np.ndarray:
        """Distance from solved; -1 for non-members (illegal states)."""
        i = self.index_of(P)
        return np.where(i >= 0, self.dist[np.maximum(i, 0)], -1).astype(np.int16)

    def pair_distance(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """d(A,B) = dist(A^-1 o B), vectorised over rows."""
        return self.dist_of(relative(A, B))

    def check(self) -> None:
        assert len(self.keys) == GROUP_ORDER, len(self.keys)
        assert len(np.unique(self.keys)) == GROUP_ORDER
        assert self.counts == KNOWN_HTM_COUNTS, self.counts


def inverse(P: np.ndarray) -> np.ndarray:
    P = np.atleast_2d(P)
    inv = np.empty_like(P)
    rows = np.arange(len(P))[:, None]
    inv[rows, P] = np.arange(P.shape[1], dtype=P.dtype)[None, :]
    return inv


def relative(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """G = A^-1 o B, i.e. G[i] = A^-1[B[i]]; then B = A o G."""
    A, B = np.atleast_2d(A), np.atleast_2d(B)
    return np.take_along_axis(inverse(A), B.astype(np.int64), axis=1)


def compose(A: np.ndarray, G: np.ndarray) -> np.ndarray:
    """A o G row-wise."""
    A, G = np.atleast_2d(A), np.atleast_2d(G)
    return np.take_along_axis(A, G.astype(np.int64), axis=1)


# ---------------------------------------------------------------------------
# Midpoints
# ---------------------------------------------------------------------------
# v8: "floor" (default, every earlier run): the label is floor(D/2) moves from A.
# "ceil": ceil(D/2) moves from A (differs only for odd D). Set by TrainConfig.mid_round.
MID_ROUND = "floor"
# v11: WAYPOINT_K > 0 caps the label depth at K moves from A (labels min(floor(D/2), K) from A),
# and scores pairs whose label is capped (D >= 2K+2) as valid when C is on a shortest path with
# d(A,C) = K exactly ("waypoint").  0 = off (every earlier run).  Set by TrainConfig.waypoint.
WAYPOINT_K = 0


def label_depth(D):
    """Moves from A at which the training label sits, for distance array D."""
    D = np.asarray(D)
    half = D // 2 if MID_ROUND == "floor" else (D + 1) // 2
    if WAYPOINT_K > 0:
        half = np.minimum(half, WAYPOINT_K)
    return half


def canonical_midpoints(table: DistanceTable, A: np.ndarray, B: np.ndarray,
                        rng: np.random.Generator | None = None):
    """For each pair, walk from A towards B along a shortest path for
    floor(D/2) moves and return (C, D, path_moves).

    Tie-breaking: deterministic (first move in MOVE_NAMES order that lowers the
    remaining distance) unless `rng` is given, in which case a uniformly random
    distance-lowering move is chosen at every step.  Either way C is an exact
    geodesic midpoint: d(A,C) = floor(D/2), d(C,B) = ceil(D/2)."""
    A, B = np.atleast_2d(A).astype(np.uint8), np.atleast_2d(B).astype(np.uint8)
    n = len(A)
    rem = relative(A, B)                 # element still to be applied
    D = table.dist_of(rem).astype(np.int16)
    if (D < 0).any():
        raise ValueError("illegal state in input")
    half = label_depth(D)
    X = A.copy()
    moves = np.full((n, int(half.max(initial=0))), -1, np.int8)
    for step in range(int(half.max(initial=0))):
        active = half > step
        if not active.any():
            break
        # remaining after taking move m first: m^-1 o rem
        cand = MOVES_INV_ARR[:, rem[active]]            # (9, k, 24)
        cand = np.transpose(cand, (1, 0, 2))            # (k, 9, 24)
        cd = table.dist_of(cand.reshape(-1, N_STICKERS)).reshape(-1, 9)
        good = cd == (D[active] - step - 1)[:, None]
        assert good.any(axis=1).all()
        if rng is None:
            choice = good.argmax(axis=1)
        else:
            r = rng.random(good.shape) * good
            choice = r.argmax(axis=1)
        idx = np.flatnonzero(active)
        rem[idx] = cand[np.arange(len(idx)), choice]
        X[idx] = compose(X[idx], MOVES_ARR[choice])
        moves[idx, step] = choice
    return X, D, moves


def path_states(A: np.ndarray, moves: np.ndarray, n_steps: int) -> np.ndarray:
    """States along the canonical path: out[t] = A after the first min(t+1, k)
    moves (k = number of non-negative entries per row).  Shape (n_steps, n, 24).
    out[n_steps-1] is the midpoint whenever n_steps >= k."""
    X = np.atleast_2d(A).astype(np.uint8).copy()
    out = np.empty((n_steps,) + X.shape, np.uint8)
    for t in range(n_steps):
        if t < moves.shape[1]:
            m = moves[:, t]
            act = m >= 0
            if act.any():
                X[act] = compose(X[act], MOVES_ARR[m[act]])
        out[t] = X
    return out


def verify_midpoints(table: DistanceTable, A, B, C, strict: bool = False):
    """Independent check (uses only the distance table, never the generator).
    Returns a dict of boolean arrays:
      legal     : C is a legal state of the (normalised) 2x2x2 group
      geodesic  : d(A,C) + d(C,B) == d(A,B)       (C lies on SOME shortest path)
      midpoint  : geodesic and |d(A,C) - d(C,B)| <= 1
      strict    : geodesic and d(A,C) == floor(d(A,B)/2)
    """
    A, B, C = (np.atleast_2d(x).astype(np.uint8) for x in (A, B, C))
    legal = table.index_of(C) >= 0
    D = table.pair_distance(A, B)
    dac = np.where(legal, table.pair_distance(A, np.where(legal[:, None], C, A)), -99)
    dcb = np.where(legal, table.pair_distance(np.where(legal[:, None], C, A), B), -99)
    geodesic = legal & (dac + dcb == D)
    true_mid = geodesic & (np.abs(dac - dcb) <= 1)
    midpoint = true_mid
    waypoint = np.zeros_like(true_mid)
    if WAYPOINT_K > 0:
        capped = D >= 2 * WAYPOINT_K + 2          # pairs whose label is a waypoint, not a midpoint
        waypoint = geodesic & capped & (dac == WAYPOINT_K)
        midpoint = np.where(capped, waypoint, true_mid)   # "valid" = what this run is trained to output
    strict_ok = geodesic & (dac == D // 2)
    return {"legal": legal, "geodesic": geodesic, "midpoint": midpoint,
            "true_midpoint": true_mid, "waypoint": waypoint,
            "strict": strict_ok, "D": D, "dAC": dac, "dCB": dcb}


def all_midpoints(table: DistanceTable, A: np.ndarray, B: np.ndarray, k: int | None = None):
    """Enumerate EVERY state C with d(A,C)=k, d(C,B)=D-k (default k=floor(D/2)),
    by layered search inside the geodesic interval.  Single pair; used to
    measure midpoint multiplicity and to double-check the label generator."""
    A, B = np.atleast_2d(A)[0].astype(np.uint8), np.atleast_2d(B)[0].astype(np.uint8)
    G = relative(A, B)[0]
    D = int(table.dist_of(G)[0])
    k = D // 2 if k is None else k
    layer = IDENTITY[None, :].copy()          # X = A^-1 C, starts at identity
    for j in range(k):
        nb = layer[:, MOVES_ARR].reshape(-1, N_STICKERS)
        nb = np.unique(nb, axis=0)
        dx = table.dist_of(nb)
        rest = table.dist_of(relative(nb, np.broadcast_to(G, nb.shape)))
        layer = nb[(dx == j + 1) & (rest == D - j - 1)]
    return compose(np.broadcast_to(A, layer.shape), layer), D


def random_states(table: DistanceTable, n: int, rng: np.random.Generator,
                  allowed_idx: np.ndarray | None = None) -> np.ndarray:
    pool = allowed_idx if allowed_idx is not None else np.arange(GROUP_ORDER)
    return table.perms[pool[rng.integers(0, len(pool), n)]]
