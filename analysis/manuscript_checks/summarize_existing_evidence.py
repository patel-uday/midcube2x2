"""Summarize saved results for manuscript presentation; no model inference.

Default mode uses the published result JSONs. Optional --cache-dir and --table
independently verify the reversal counts against cached logits and the exact
distance table from the diagnostic supplement. No weights are loaded.
"""
from pathlib import Path
import argparse, hashlib, json, sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DIAG = ROOT / 'analysis/checkpoint_diagnostics'

def load(p):
    return json.loads(p.read_text(encoding='utf-8'))

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    c = (p + z*z/(2*n)) / (1 + z*z/n)
    h = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return [float(max(0, c-h)), float(min(1, c+h))]

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache-dir', type=Path)
    ap.add_argument('--table', type=Path)
    args = ap.parse_args()
    assert bool(args.cache_dir) == bool(args.table), 'Supply both optional paths'
    audit = load(DIAG/'reversal_split_audit.json')
    rows = {}
    for run, ds in audit.items():
        result = load(DIAG/(run+'_fresh_n512.json'))
        assert sum(v['n'] for v in ds['8'].values()) == 512
        assert sum(v['forward_valid'] for v in ds['8'].values()) == result['by_distance']['8']['raw_valid']
        rows[run] = {}
        for label, row in ds['8'].items():
            n, k = row['n'], row['forward_valid']
            rows[run][label] = {'n': n, 'forward_correct': k, 'accuracy': k/n, 'wilson95': wilson(k,n)}
        n = ds['8']['inverse_bucket8']['n'] + ds['8']['both_displacements_heldout']['n']
        k = ds['8']['inverse_bucket8']['forward_valid'] + ds['8']['both_displacements_heldout']['forward_valid']
        rows[run]['inverse_excluded_from_training'] = {'n': n, 'forward_correct': k, 'accuracy': k/n, 'wilson95': wilson(k,n)}
    out = {'scope': 'Post-hoc stratification of the existing shared 512-pair D8 diagnostic; no retraining or new model inference',
           'source': 'analysis/checkpoint_diagnostics/reversal_split_audit.json',
           'source_sha256': digest(DIAG/'reversal_split_audit.json'), 'D8': rows}
    if args.cache_dir:
        sys.path.insert(0, str(DIAG))
        import checkpoint_diagnostics as cd
        cd.TABLE_PATH = args.table
        t = cd.table_load()
        sample = dict(np.load(args.cache_dir/'fresh_n512.npz'))
        inv = cd.md.bucket_of_keys(cd.cube2.perm_keys(cd.cube2.relative(sample['B'],sample['A'])))
        forward = cd.md.bucket_of_keys(cd.cube2.perm_keys(cd.cube2.relative(sample['A'],sample['B'])))
        assert (forward == 9).all()
        cache_hashes = {}
        for run in audit:
            path = args.cache_dir/(run+'_fresh_n512.npz')
            with np.load(path) as z:
                result = load(DIAG/(run+'_fresh_n512.json'))
                assert str(z['checkpoint_sha256']) == result['checkpoint_sha256']
                valid = cd.score(t,sample['A'],sample['B'],z['logits'][:,-1].argmax(-1).astype(np.uint8))['valid']
                rev = cd.score(t,sample['B'],sample['A'],z['reverse_logits'][:,-1].argmax(-1).astype(np.uint8))['valid']
            for d in [7,8,9]:
                for label, which in [('inverse_training_bucket',inv<8),('inverse_bucket8',inv==8),('both_displacements_heldout',inv==9)]:
                    mask = (sample['D']==d) & which
                    row = audit[run][str(d)][label]
                    assert int(mask.sum()) == row['n']
                    assert int(valid[mask].sum()) == row['forward_valid']
                    assert int(rev[mask].sum()) == row['reverse_valid']
                    assert int((valid & ~rev & mask).sum()) == row['forward_only']
                    assert int((rev & ~valid & mask).sum()) == row['reverse_only']
            cache_hashes[path.name] = digest(path)
        buckets = cd.md.bucket_of_keys(t.keys)
        counts = [{'distance': d, 'all_displacements': int((t.dist==d).sum()),
                   'bucket9_displacements': int(((t.dist==d)&(buckets==9)).sum())} for d in range(1,12)]
        (HERE/'displacement_pool_counts.json').write_text(json.dumps({'scope': 'Exact hash-pool sizes, not observed unique test pairs', 'table_sha256': digest(args.table), 'counts': counts},indent=2)+'\n',encoding='utf-8')
        (HERE/'cache_verification.json').write_text(json.dumps({'verified': True,'model_inference': False,'training': False,'sample_sha256':digest(args.cache_dir/'fresh_n512.npz'),'cache_sha256':cache_hashes,'distances':[7,8,9],'all_saved_strata_reproduced':True},indent=2)+'\n',encoding='utf-8')
    (HERE/'D8_inverse_stratification.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k: v['both_displacements_heldout'] for k,v in rows.items()},indent=2))

if __name__ == '__main__':
    main()
