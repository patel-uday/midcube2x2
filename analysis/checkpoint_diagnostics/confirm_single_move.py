"""Fresh held-out D1 check with distance readout at each existing pass."""
import gc,json
import numpy as np
import torch
import checkpoint_diagnostics as cd

def main():
    torch.set_num_threads(2);t=cd.table_load();S=cd.md.PairSampler(t);d=S.sample(512,'test_heldout_G',np.random.default_rng(20261222),dist_mode='uniform',min_d=1,max_d=1);del S;gc.collect()
    assert np.unique(cd.cube2.perm_keys(cd.cube2.relative(d['A'],d['B']))).size==1
    cd.atomic_npz(cd.OUT/'confirm_D1_sample.npz',A=d['A'],B=d['B'],D=d['D'])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');result={}
    for run in ['frontier8_wide_anypath_seed0','frontier8_wide_anypath_sched1024_seed0','frontier8_xwide_anypath_seed0','frontier8_xwide_anypath_seed1']:
        ck=torch.load(cd.CK/(run+'_best.pt'),map_location='cpu',weights_only=False);model=cd.mm.MidpointTransformer(cd.mm.ModelConfig(**ck['model_cfg']));model.load_state_dict(ck['model']);del ck;gc.collect();model=model.to(device).eval();alllg=[];alldl=[];seen=[]
        def hook(module,args,out):seen.append(model.dist_head(out[:,24]).float().detach().cpu().numpy())
        handle=model.norm.register_forward_hook(hook)
        print('Confirm D1',run,flush=True)
        with torch.inference_mode():
            for lo in range(0,512,8):
                seen.clear();A=d['A'][lo:lo+8];B=d['B'][lo:lo+8];x=torch.from_numpy(cd.mm.encode_inputs(cd.cube2.perms_to_color_ids(A),cd.cube2.perms_to_color_ids(B))).to(device)
                with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):lg,dl=model(x,all_loops=True)
                assert len(seen)==9 and np.array_equal(seen[7],seen[8])
                alllg.append(torch.stack(lg,1).float().cpu().numpy());alldl.append(np.stack(seen[:8],axis=1))
        handle.remove();logits=np.concatenate(alllg);dl=np.concatenate(alldl);cd.atomic_npz(cd.OUT/(run+'_confirm_D1_logits.npz'),logits=logits,per_pass_distance_logits=dl)
        rows=[]
        for k in range(8):
            sc=cd.score(t,d['A'],d['B'],logits[:,k].argmax(-1).astype(np.uint8));rows.append({'pass':k+1,'n':512,'valid':int(sc['valid'].sum()),'distance_head_correct':int((dl[:,k].argmax(1)==1).sum()),'distance_head_histogram':np.bincount(dl[:,k].argmax(1),minlength=12).tolist()})
        result[run]=rows;(cd.OUT/'confirm_D1_results.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print('CONFIRM D1',run,[(r['pass'],r['valid'],r['distance_head_correct']) for r in rows],flush=True)
        del model,logits,dl;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
