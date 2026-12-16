"""Exploratory inference-only pass-3 interventions; never changes checkpoints."""
import sys,json,gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import checkpoint_diagnostics as cd
import numpy as np
import torch

OUT=Path(__file__).resolve().parent
RUNS=[cd.RUNS[5],cd.RUNS[4],cd.RUNS[1]]
CONDITIONS=['normal','zero_embedding','repeat_previous_embedding','next_embedding','half_embedding','double_embedding','embedding_only','skip_pass']+[f'random_embedding_{i}' for i in range(3)]+[f'{kind}_{branch}' for branch in range(4) for kind in ['zero_branch','noise_branch']]

def block(model,h,condition):
    branch=0
    for layer in model.enc.layers:
        for kind in ['attention','ff']:
            update=layer._sa_block(layer.norm1(h),None,None,is_causal=False) if kind=='attention' else layer._ff_block(layer.norm2(h))
            if condition==f'zero_branch_{branch}':update=torch.zeros_like(update)
            elif condition==f'noise_branch_{branch}':
                gen=torch.Generator(device=h.device).manual_seed(20261224+branch)
                noise=torch.randn(update.shape,device=h.device,dtype=update.dtype,generator=gen)
                scale=update.float().flatten(1).norm(dim=1)/noise.float().flatten(1).norm(dim=1)
                update=update+noise*scale.to(update.dtype)[:,None,None]
            h=h+update;branch+=1
    return model.enc.norm(h) if model.enc.norm is not None else h

def readout(model,h):return model.head(model.norm(h)[:,49:]).float().argmax(-1).cpu().numpy().astype(np.uint8)

def main():
    torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    device=torch.device('cuda');rng=np.random.default_rng(20261224)
    z=np.load(cd.OUT/'confirm_D1_sample.npz');a=z['A'];b=z['B']
    j=cd.cube2.MOVE_NAMES.index('F2');seen_b=cd.cube2.compose(a,np.broadcast_to(cd.cube2.MOVES_ARR[j],a.shape))
    good=cd.md.bucket_of_keys(cd.cube2.perm_keys(seen_b))<8
    ix=rng.choice(np.flatnonzero(good),64,replace=False)
    f=np.load(cd.OUT/'fresh_n512.npz');di=rng.choice(np.flatnonzero(f['D']==8),64,replace=False)
    A=np.concatenate([a[ix],a[ix],f['A'][di]]);B=np.concatenate([b[ix],seen_b[ix],f['B'][di]])
    group=np.repeat(np.arange(3),64);groups=['heldout_U2','seen_F2','distance8']
    assert int(cd.md.bucket_of_keys(cd.cube2.perm_keys(cd.cube2.MOVES_ARR[j]))[0])<8
    cd.atomic_npz(OUT/'causal_pass3_sample.npz',A=A,B=B,group=group,confirm_indices=ix,fresh_indices=di)
    table=cd.table_load();results={}
    for run in RUNS:
        ck=torch.load(cd.CK/(run+'_best.pt'),map_location='cpu',weights_only=False,mmap=True)
        model=cd.mm.MidpointTransformer(cd.mm.ModelConfig(**ck['model_cfg']));model.load_state_dict(ck['model']);del ck;gc.collect();model=model.to(device).eval()
        preds={c:[] for c in CONDITIONS};baseline=[];validation={'manual_max_abs_error':0.,'manual_argmax_mismatches':0,'normal_original_mismatches':0}
        with torch.inference_mode():
            for lo in range(0,len(A),8):
                x=torch.from_numpy(cd.mm.encode_inputs(cd.cube2.perms_to_color_ids(A[lo:lo+8]),cd.cube2.perms_to_color_ids(B[lo:lo+8]))).to(device)
                # fp32 avoids a manual-vs-fused fp16 precision confound.
                h=model.tok(x)+(model.facelet(model.fac_ids)+model.segment(model.seg_ids))[None]
                for p in range(2):h=model.enc(h+model.loop_emb.weight[p][None,None])
                baseline.append(readout(model,h));emb=model.loop_emb.weight[2][None,None]
                manual=block(model,h+emb,'normal');native=model.enc(h+emb)
                validation['manual_max_abs_error']=max(validation['manual_max_abs_error'],float((manual-native).abs().max()))
                validation['manual_argmax_mismatches']+=int((readout(model,manual)!=readout(model,native)).sum())
                orig,_=model(x,all_loops=True)
                for condition in CONDITIONS:
                    e=emb
                    if condition=='zero_embedding':e=emb*0
                    elif condition=='repeat_previous_embedding':e=model.loop_emb.weight[1][None,None]
                    elif condition=='next_embedding':e=model.loop_emb.weight[3][None,None]
                    elif condition=='half_embedding':e=emb*.5
                    elif condition=='double_embedding':e=emb*2
                    elif condition.startswith('random_embedding_'):
                        gen=torch.Generator(device=device).manual_seed(20261224+int(condition[-1]));noise=torch.randn(emb.shape,device=device,generator=gen);e=emb+noise/noise.norm()*emb.norm()
                    if condition=='skip_pass':q=h.clone()
                    elif condition=='embedding_only':q=h+emb
                    else:q=block(model,h+e,condition)
                    p3=readout(model,q)
                    for p in range(3,8):q=model.enc(q+model.loop_emb.weight[p][None,None])
                    p8=readout(model,q);preds[condition].append(np.stack([p3,p8],1))
                    if condition=='normal':validation['normal_original_mismatches']+=int((p8!=orig[7].argmax(-1).cpu().numpy()).sum())
        assert validation['manual_argmax_mismatches']==0 and validation['normal_original_mismatches']==0,validation
        baseline=np.concatenate(baseline);arrays={c:np.concatenate(v) for c,v in preds.items()};rows={}
        for name,pred in [('pass2',baseline[:,None]),*arrays.items()]:
            rows[name]={}
            for g,gn in enumerate(groups):
                m=group==g;rr=[]
                for p in range(pred.shape[1]):
                    scores=cd.score(table,A[m],B[m],pred[m,p]);rr.append({'n':int(m.sum()),'valid':int(scores['valid'].sum()),'legal':int(scores['legal'].sum()),'copy_A':int((pred[m,p]==cd.cube2.perms_to_color_ids(A[m])).all(1).sum())})
                rows[name][gn]=rr
        cd.atomic_npz(OUT/(run+'_causal_pass3_predictions.npz'),pass2=baseline,**arrays)
        results[run]={'precision':'fp32','validation':validation,'groups':groups,'positions':[3,8],'conditions':rows}
        (OUT/'causal_pass3_results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
        print(run,json.dumps({c:rows[c]['heldout_U2'] for c in ['pass2','normal','zero_embedding','repeat_previous_embedding','skip_pass','zero_branch_0','zero_branch_1','zero_branch_2','zero_branch_3']}),flush=True)
        del model;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
