"""Disjoint-pair confirmation of the selected pass-3 FF intervention. No training."""
import json,gc
from pathlib import Path
import causal_pass3_interventions as ci
import checkpoint_diagnostics as cd
import numpy as np
import torch

def main():
    out=Path(__file__).resolve().parent
    plan={'date':'2026-12-16','exploratory_confirmation':True,'selected_after_screening':True,'selection':'zero first encoder layer FF residual at pass3 selected after 19-condition exploratory screen on 64 D1 pairs','sample':'256 held-out U2 pairs from confirm_D1_sample excluding all 64 screening indices, RNG20261225','conditions':['normal','zero_branch_1','noise_branch_1','zero_branch_3'],'outcomes':'raw copy-A midpoint correctness at passes3 and8','limits':'disjoint pairs, same checkpoint and same displacement, not new-seed replication or a stopping policy'}
    (out/'confirm_pass3_plan.json').write_text(json.dumps(plan,indent=2))
    torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False);device=torch.device('cuda')
    z=np.load(cd.OUT/'confirm_D1_sample.npz');used=np.load(out/'causal_pass3_sample.npz')['confirm_indices'];ix=np.random.default_rng(20261225).choice(np.setdiff1d(np.arange(512),used),256,replace=False);A=z['A'][ix];B=z['B'][ix]
    cd.atomic_npz(out/'confirm_pass3_sample.npz',A=A,B=B,confirm_indices=ix)
    run=cd.RUNS[5];ck=torch.load(cd.CK/(run+'_best.pt'),map_location='cpu',weights_only=False,mmap=True);model=cd.mm.MidpointTransformer(cd.mm.ModelConfig(**ck['model_cfg']));model.load_state_dict(ck['model']);del ck;gc.collect();model=model.to(device).eval()
    arrays={c:[] for c in plan['conditions']};p2=[]
    with torch.inference_mode():
        for lo in range(0,len(A),8):
            x=torch.from_numpy(cd.mm.encode_inputs(cd.cube2.perms_to_color_ids(A[lo:lo+8]),cd.cube2.perms_to_color_ids(B[lo:lo+8]))).to(device)
            h=model.tok(x)+(model.facelet(model.fac_ids)+model.segment(model.seg_ids))[None]
            for p in range(2):h=model.enc(h+model.loop_emb.weight[p][None,None])
            p2.append(ci.readout(model,h))
            for c in arrays:
                q=ci.block(model,h+model.loop_emb.weight[2][None,None],c);p3=ci.readout(model,q)
                for p in range(3,8):q=model.enc(q+model.loop_emb.weight[p][None,None])
                arrays[c].append(np.stack([p3,ci.readout(model,q)],1))
    target=cd.cube2.perms_to_color_ids(A);p2=np.concatenate(p2);arrays={c:np.concatenate(v) for c,v in arrays.items()}
    result={'run':run,'n':256,'precision':'fp32','disjoint_from_screening':True,'pass2_correct':int((p2==target).all(1).sum()),'conditions':{}}
    base=(arrays['normal'][:,-1]==target).all(1)
    for c,p in arrays.items():
        ok=(p==target[:,None]).all(-1);result['conditions'][c]={'pass3_correct':int(ok[:,0].sum()),'pass8_correct':int(ok[:,1].sum()),'rescued_vs_normal_final':int((ok[:,1]&~base).sum()),'harmed_vs_normal_final':int((~ok[:,1]&base).sum())}
    cd.atomic_npz(out/'confirm_pass3_predictions.npz',pass2=p2,**arrays)
    (out/'confirm_pass3_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
