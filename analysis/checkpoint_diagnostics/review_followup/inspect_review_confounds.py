"""Review follow-up: cached error geometry and bounded D2-D4 inference, no training."""
from pathlib import Path
import sys,json,gc,argparse
import numpy as np
import torch
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent));sys.path.insert(0,str(P.parent/'additional_inspections'))
import checkpoint_diagnostics as cd
import causal_pass3_interventions as ci

def summary(t,A,B,colors):
    ac=cd.cube2.perms_to_color_ids(A);diff=colors!=ac;corners=np.stack([diff[:,slot].any(1) for slot in cd.SLOTS],1)
    sc=cd.score(t,A,B,colors)
    return {'n':len(A),'valid':int(sc['valid'].sum()),'legal':int(sc['legal'].sum()),'copy_A':int((~diff.any(1)).sum()),'sticker_disagreement_A_mean':float(diff.sum(1).mean()),'sticker_disagreement_A_median':float(np.median(diff.sum(1))),'sticker_disagreement_A_histogram':np.bincount(diff.sum(1),minlength=25).tolist(),'corner_disagreement_A_median':float(np.median(corners.sum(1))),'corner_disagreement_A_histogram':np.bincount(corners.sum(1),minlength=9).tolist(),'legal_distance_A_histogram':np.bincount(sc['dA'][sc['legal']],minlength=12).tolist()}

def cached(t):
    screen=np.load(cd.OUT/'additional_inspections/causal_pass3_sample.npz');m=screen['group']==2;A=screen['A'][m];B=screen['B'][m];rows={}
    for run in [cd.RUNS[4],cd.RUNS[5]]:
        z=np.load(cd.OUT/'additional_inspections'/(run+'_causal_pass3_predictions.npz'))
        rows[run]={c:summary(t,A,B,z[c][m,-1]) for c in ['normal','zero_branch_1','noise_branch_1','skip_pass']}
    (P/'ablation_D8_proximity.json').write_text(json.dumps(rows,indent=2))
    fresh=np.load(cd.OUT/'fresh_n512.npz');m=fresh['D']==8;A=fresh['A'][m];B=fresh['B'][m];geometry={}
    for run in cd.RUNS:
        lg=np.load(cd.OUT/(run+'_fresh_n512.npz'))['logits'][m,-1];raw=lg.argmax(-1).astype(np.uint8);mapperm,_,_=cd.legal_dp(lg,need_mass=False);mc=cd.cube2.perms_to_color_ids(mapperm)
        hlg=np.zeros_like(lg);np.put_along_axis(hlg,raw[...,None],1.,axis=-1);hp,_,_=cd.legal_dp(hlg,need_mass=False);hc=cd.cube2.perms_to_color_ids(hp)
        rv=cd.score(t,A,B,raw)['valid'];mv=cd.score(t,A,B,mc)['valid'];hv=cd.score(t,A,B,hc)['valid'];rescue=mv&~rv
        bad=raw!=mc;corner=np.stack([bad[:,slot].any(1) for slot in cd.SLOTS],1).sum(1);sticker=bad.sum(1)
        geometry[run]={'n':512,'raw_valid':int(rv.sum()),'MAP_valid':int(mv.sum()),'Hamming_valid':int(hv.sum()),'Hamming_and_MAP_valid':int((hv&mv).sum()),'MAP_rescues':int(rescue.sum()),'MAP_rescues_also_Hamming_valid':int((rescue&hv).sum()),'Hamming_only_valid':int((hv&~mv).sum()),'MAP_only_valid':int((mv&~hv).sum()),'MAP_rescued_raw_to_selected_correct_MAP_corner_changes_histogram':np.bincount(corner[rescue],minlength=9).tolist(),'MAP_rescued_raw_to_selected_correct_MAP_sticker_changes_histogram':np.bincount(sticker[rescue],minlength=25).tolist(),'MAP_rescued_pair_indices':np.flatnonzero(rescue).tolist()}
        geometry[run]['rescued_pairs']=[{'fresh_D8_index':int(i),'corner_changes_to_selected_valid_MAP':int(corner[i]),'sticker_changes_to_selected_valid_MAP':int(sticker[i]),'also_Hamming_valid':bool(hv[i])} for i in np.flatnonzero(rescue)]
    (P/'rescued_output_geometry.json').write_text(json.dumps(geometry,indent=2))
    print('Cached D8 proximity:',json.dumps({r:{c:{k:v[k] for k in ['valid','legal','copy_A','sticker_disagreement_A_median','corner_disagreement_A_median']} for c,v in x.items()} for r,x in rows.items()}),flush=True)
    print('Rescue geometry:',json.dumps({r:{k:v[k] for k in ['MAP_rescues','Hamming_valid','Hamming_and_MAP_valid','MAP_rescues_also_Hamming_valid','MAP_rescued_raw_to_selected_correct_MAP_corner_changes_histogram']} for r,v in geometry.items()}),flush=True)

def inference(t):
    plan={'date':'2026-12-16','motivation':'Reviewer asks whether first-layer FF ablation simply copies A','new_training':False,'RNG':20261227,'sample':'128 new held-out-G pairs per D2,3,4 with both endpoints training buckets; shared across both width-1024 checkpoints','conditions':['normal','zero_branch_1'],'readout':'pass3 and final raw colors, exact validity, copying A and Hamming proximity A','selection':'After earlier U2/D8 screen; diagnostic not preregistration or independent seed replication'}
    (P/'low_distance_plan.json').write_text(json.dumps(plan,indent=2))
    sampler=cd.md.PairSampler(t);rng=np.random.default_rng(plan['RNG']);chunks=[sampler.sample(128,'test_heldout_G',rng,dist_mode='uniform',min_d=d,max_d=d) for d in [2,3,4]];A=np.concatenate([x['A'] for x in chunks]);B=np.concatenate([x['B'] for x in chunks]);D=np.concatenate([x['D'] for x in chunks]);del sampler,chunks;gc.collect();cd.atomic_npz(P/'low_distance_sample.npz',A=A,B=B,D=D)
    torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False);device=torch.device('cuda');result={}
    for run in [cd.RUNS[5],cd.RUNS[4]]:
        ck=torch.load(cd.CK/(run+'_best.pt'),map_location='cpu',weights_only=False,mmap=True);model=cd.mm.MidpointTransformer(cd.mm.ModelConfig(**ck['model_cfg']));model.load_state_dict(ck['model']);del ck;gc.collect();model=model.to(device).eval();arrays={c:[] for c in plan['conditions']}
        with torch.inference_mode():
            for lo in range(0,len(A),8):
                x=torch.from_numpy(cd.mm.encode_inputs(cd.cube2.perms_to_color_ids(A[lo:lo+8]),cd.cube2.perms_to_color_ids(B[lo:lo+8]))).to(device);h=model.tok(x)+(model.facelet(model.fac_ids)+model.segment(model.seg_ids))[None]
                for p in range(2):h=model.enc(h+model.loop_emb.weight[p][None,None])
                for c in arrays:
                    q=ci.block(model,h+model.loop_emb.weight[2][None,None],c);p3=ci.readout(model,q)
                    for p in range(3,8):q=model.enc(q+model.loop_emb.weight[p][None,None])
                    arrays[c].append(np.stack([p3,ci.readout(model,q)],1))
        arrays={c:np.concatenate(v) for c,v in arrays.items()};cd.atomic_npz(P/(run+'_low_distance_predictions.npz'),**arrays);rows={}
        for d in [2,3,4]:
            m=D==d;rows[str(d)]={c:[summary(t,A[m],B[m],pred[m,k]) for k in [0,1]] for c,pred in arrays.items()}
        result[run]=rows;(P/'low_distance_results.json').write_text(json.dumps(result,indent=2));print('Low distances',run,{d:{c:(v[-1]['valid'],v[-1]['copy_A']) for c,v in x.items()} for d,x in rows.items()},flush=True)
        del model;gc.collect();torch.cuda.empty_cache()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--infer',action='store_true');args=parser.parse_args();t=cd.table_load();cached(t)
    if args.infer:inference(t)

if __name__=='__main__':main()
