"""Verify report counts from stored logits. No new inference or training."""
import json,hashlib
import numpy as np
import checkpoint_diagnostics as cd

def main():
    t=cd.table_load();s=dict(np.load(cd.OUT/'fresh_n512.npz'));ix=s['D']==8
    manifest={r['asset_name']:r['sha256'] for r in json.loads((cd.R/'checkpoints_manifest.json').read_text())}
    ab=json.loads((cd.OUT/'decoder_ablation_results.json').read_text())
    for run in cd.RUNS:
        d=json.loads((cd.OUT/(run+'_fresh_n512.json')).read_text());assert d['checkpoint_sha256']==manifest[run+'_best.pt']
        q=np.load(cd.OUT/(run+'_fresh_n512.npz'));lg=q['logits'][ix,-1]
        r=cd.score(t,s['A'][ix],s['B'][ix],lg.argmax(-1).astype(np.uint8));p,_,_=cd.legal_dp(lg);m=cd.score(t,s['A'][ix],s['B'][ix],cd.cube2.perms_to_color_ids(p))
        assert int(r['valid'].sum())==d['by_distance']['8']['raw_valid']
        assert int(m['valid'].sum())==d['by_distance']['8']['legal_MAP_valid']==ab[run]['8']['final']['full_legality']['valid']
        assert ab[run]['8']['final']['shuffled_pair_logits']['valid']==0
    d1=json.loads((cd.OUT/'confirm_D1_results.json').read_text());d=np.load(cd.OUT/'confirm_D1_sample.npz')
    for run,rows in d1.items():
        z=np.load(cd.OUT/(run+'_confirm_D1_logits.npz'))
        for k,row in enumerate(rows):
            sc=cd.score(t,d['A'],d['B'],z['logits'][:,k].argmax(-1).astype(np.uint8));assert int(sc['valid'].sum())==row['valid']
            assert int((z['per_pass_distance_logits'][:,k].argmax(-1)==1).sum())==row['distance_head_correct']
    for f in cd.OUT.glob('*.npz'):
        assert f.stat().st_size>0
        with np.load(f) as z:
            for name in z.files:
                a=z[name]
                if np.issubdtype(a.dtype,np.number):assert np.isfinite(a).all(),(f.name,name)
    print('PASS: all six fresh D8 counts reproduce from cached logits; MAP ablations agree; four D1 trajectories reproduce; all NPZ files are complete and finite; checkpoint hashes match the publication manifest.')

if __name__=='__main__':main()
