"""Bounded-memory exact cube-table utility; separate from archived training code."""
from pathlib import Path
import itertools
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code/cube2mid_v11'))
import cube2

def load_table(cache=None):
    cache = Path(cache) if cache else ROOT / 'generated/distance_table.npz'
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            table = cube2.DistanceTable.__new__(cube2.DistanceTable)
            table.perms = z['perms']; table.keys = z['keys']; table.dist = z['dist']
            table.counts = np.bincount(table.dist).tolist()
    else:
        slots = []
        for row in cube2.CORNER_SLOTS:
            row = list(row)
            row = [next(i for i in row if abs(cube2.STICKER_NRM[i, 1]) == 1)] + [i for i in row if cube2.STICKER_NRM[i, 1] == 0]
            if np.linalg.det(cube2.STICKER_NRM[row]) < 0:
                row[1], row[2] = row[2], row[1]
            slots.append(row)
        slots = np.array(slots)
        fixed = next(i for i, row in enumerate(slots) if set(row) == set(cube2.DBL_SLOT))
        free = [i for i in range(8) if i != fixed]
        place = np.empty((8, 8, 3, 3), np.uint8)
        for si, row in enumerate(slots):
            for pi, piece in enumerate(slots):
                options = [r[row] for r in cube2.WHOLE_ROTATIONS if set(r[row]) == set(piece) and r[row][0] == piece[0]]
                assert len(options) == 1
                for twist in range(3):
                    place[si, pi, twist] = np.roll(options[0], twist)
        twists = np.array(list(itertools.product(range(3), repeat=6)), dtype=np.int8)
        twists = np.concatenate([twists, (-twists.sum(1) % 3)[:, None]], 1)
        perms = np.empty((cube2.GROUP_ORDER, 24), np.uint8)
        for a, pieces in enumerate(itertools.permutations(free)):
            block = perms[a*729:(a+1)*729]
            block[:, slots[fixed]] = slots[fixed]
            for j, si in enumerate(free):
                block[:, slots[si]] = place[si, pieces[j], twists[:, j]]
        keys = cube2.perm_keys(perms)
        order = np.argsort(keys)
        keys = keys[order]; perms = perms[order]
        assert np.all(np.diff(keys) > 0)
        dist = np.full(len(keys), -1, np.int8)
        solved = int(np.searchsorted(keys, cube2.perm_keys(cube2.IDENTITY)[0]))
        dist[solved] = 0
        frontier = np.array([solved], np.int64)
        depth = 0
        while len(frontier):
            chunks = []
            for i in range(0, len(frontier), 4096):
                neighbors = perms[frontier[i:i+4096]][:, cube2.MOVES_ARR].reshape(-1, 24)
                neighbor_keys = cube2.perm_keys(neighbors)
                idx = np.searchsorted(keys, neighbor_keys)
                assert np.all(idx < len(keys)) and np.array_equal(keys[idx], neighbor_keys)
                new = np.unique(idx[dist[idx] < 0])
                dist[new] = depth + 1
                chunks.append(new)
            frontier = np.concatenate(chunks)
            depth += 1
            print(f'Exact BFS depth {depth}: {len(frontier)} newly discovered states', flush=True)
        table = cube2.DistanceTable.__new__(cube2.DistanceTable)
        table.perms = perms; table.keys = keys; table.dist = dist
        table.counts = np.bincount(dist).tolist()
        table.check()
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, perms=perms, keys=keys, dist=dist)
    table.by_distance = [np.flatnonzero(table.dist == d) for d in range(len(table.counts))]
    table.check()
    return table
