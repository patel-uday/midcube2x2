"""Check archived principal counts without training or third-party dependencies."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]

def count(run, distance, expected_k, expected_n):
    obj = json.loads((ROOT / 'results' / run / 'results.json').read_text(encoding='utf-8'))
    cell = obj['test_heldout_G/uniform']['per_distance'][str(distance)]
    n = int(cell['n'])
    k = round(n * cell['valid_midpoint'])
    assert abs(k / n - cell['valid_midpoint']) < 1e-12
    assert (k, n) == (expected_k, expected_n), (run, distance, k, n)
    print(f'{run} D{distance}: {k}/{n}')

if __name__ == '__main__':
    files = list((ROOT / 'results').rglob('*.json'))
    for path in files:
        json.loads(path.read_text(encoding='utf-8-sig'))
    print(f'Parsed {len(files)} archived result/history JSON files.')
    for run in ['frontier8_anypath_seed0', 'frontier8_anypath_seed1',
                'frontier8_wide_anypath_seed0', 'frontier8_wide_anypath_seed1']:
        count(run, 8, 0, 1821)
    count('frontier8_xwide_anypath_seed0', 8, 1538, 1821)
    count('frontier8_xwide_anypath_seed0', 9, 31, 1820)
    # In this run valid_midpoint at D8+ denotes the configured waypoint score.
    count('frontier8_anypath_waypoint3_seed0', 8, 10, 1821)
    count('frontier8_xwide_anypath_seed1', 1, 706, 1792)
    count('frontier8_xwide_anypath_seed1', 7, 1815, 1835)
    count('frontier8_xwide_anypath_seed1', 8, 1336, 1821)
    count('frontier8_xwide_anypath_seed1', 9, 8, 1820)
    count('frontier8_wide_anypath_sched1024_seed0', 7, 1729, 1835)
    count('frontier8_wide_anypath_sched1024_seed0', 8, 38, 1821)
    count('frontier8_wide_anypath_sched1024_seed0', 9, 0, 1820)
    scheduled=json.loads((ROOT/'results/frontier8_wide_anypath_sched1024_seed0/results.json').read_text())
    assert scheduled['train_cfg']['fixed_unlocks']==[1000,1500,2000,3000,5500,10500,18500,26500,34500]
    assert [r['step'] for r in scheduled['curriculum']['unlocks']]==scheduled['train_cfg']['fixed_unlocks']
    assert all(r['reason']=='schedule' for r in scheduled['curriculum']['unlocks'])
    print('Archived principal counts verified. No training or inference was performed.')
