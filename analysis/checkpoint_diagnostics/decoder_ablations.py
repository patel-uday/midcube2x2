"""Constraint hierarchy and negative controls applied to cached model logits only."""
import json
import numpy as np
import checkpoint_diagnostics as cd

def local_corners(logits):
    colors=np.tile(cd.cube2.SOLVED_COLOR_IDS,(len(logits),1))
    for si in cd.FREE:
        candidates=cd.PLACE_COL[si].reshape(24,3)
        s=sum(logits[:,pos,:][:,candidates[:,j]] for j,pos in enumerate(cd.SLOTS[si]))
        colors[:,cd.SLOTS[si]]=candidates[s.argmax(1)]
    return colors

def condition(t,data,logits,seed):
    raw=logits.argmax(-1).astype(np.uint8)
    loc=local_corners(logits)
    unique=cd.legal_dp(logits,need_mass=False,twist_constrained=False)[0]
    full=cd.legal_dp(logits,need_mass=False)[0]
    hard=np.zeros_like(logits);np.put_along_axis(hard,raw[...,None],1.,axis=-1)
    hamming=cd.legal_dp(hard,need_mass=False)[0]
    allc={'raw':raw,'proper_corners':loc,'distinct_corners':cd.cube2.perms_to_color_ids(unique),'full_legality':cd.cube2.perms_to_color_ids(full),'nearest_Hamming':cd.cube2.perms_to_color_ids(hamming)}
    rng=np.random.default_rng(seed)
    order=rng.permutation(len(raw));donor=np.empty_like(order);donor[order]=np.roll(order,1)
    assert not (donor==np.arange(len(raw))).any()
    shuffled=allc['full_legality'][donor]
    allc['shuffled_pair_logits']=shuffled
    out={}
    for name,c in allc.items():
        s=cd.score(t,data['A'],data['B'],c)
        out[name]={'valid':int(s['valid'].sum()),'legal':int(s['legal'].sum()),'n':len(c)}
    return out

def main():
    t=cd.table_load();sample=dict(np.load(cd.OUT/'fresh_n512.npz'));result={}
    for run in cd.RUNS:
        q=np.load(cd.OUT/(run+'_fresh_n512.npz'));logits=q['logits'];rows={}
        for D in [7,8,9]:
            ix=sample['D']==D;d={k:v[ix] for k,v in sample.items() if k in ['A','B','D']};rows[D]={'final':condition(t,d,logits[ix,-1],20261219+D)}
            if 'xwide' in run and D==8:
                rows[D]['passes']={j+1:condition(t,d,logits[ix,j],20261219+D+j) for j in [3,4,5]}
        result[run]=rows
        (cd.OUT/'decoder_ablation_results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print('DECODER ABLATIONS',run,json.dumps({D:{k:v['valid'] for k,v in z['final'].items()} for D,z in rows.items()}),flush=True)

if __name__=='__main__':main()
