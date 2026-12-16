"""Check when the held-out single-move copy failure develops; no training."""
import gc,hashlib,json
import numpy as np
import torch
import checkpoint_diagnostics as cd

def main():
    torch.set_num_threads(2);t=cd.table_load();rng=np.random.default_rng(20261221);bucket=cd.md.bucket_of_keys(t.keys);pool=np.flatnonzero(bucket<8)
    As=[];Bs=[];labels=[];names=[];buckets=[]
    for j,(name,G) in enumerate(zip(cd.cube2.MOVE_NAMES,cd.cube2.MOVES_ARR)):
        aa=[];bb=[]
        while len(aa)<128:
            A=t.perms[pool[rng.integers(len(pool),size=256)]];B=cd.cube2.compose(A,np.broadcast_to(G,A.shape));ok=bucket[t.index_of(B)]<8
            aa.extend(A[ok]);bb.extend(B[ok])
        As.extend(aa[:128]);Bs.extend(bb[:128]);labels.extend([j]*128);names.append(name);buckets.append(int(cd.md.bucket_of_keys(cd.cube2.perm_keys(G))[0]))
    A=np.array(As);B=np.array(Bs);labels=np.array(labels);assert (t.pair_distance(A,B)==1).all()
    np.savez(cd.OUT/'single_move_dynamics_sample.npz',A=A,B=B,move=labels)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');allres={}
    for run in cd.RUNS:
        f=cd.OUT/(run+'_single_move_logits.npz');path=cd.CK/(run+'_best.pt')
        if f.exists():q=np.load(f);logits=q['logits'];dl=q['distance_logits']
        else:
            ck=torch.load(path,map_location='cpu',weights_only=False);model=cd.mm.MidpointTransformer(cd.mm.ModelConfig(**ck['model_cfg']));model.load_state_dict(ck['model']);del ck;gc.collect();model=model.to(device).eval();cd.mm.set_out_init('A')
            print('Single-move dynamics',run,flush=True);logits,dl=cd.inference(model,A,B,device)
            np.savez_compressed(f,logits=logits,distance_logits=dl);del model;gc.collect();torch.cuda.empty_cache()
        rows={};distpred=dl.argmax(1)
        for j,name in enumerate(names):
            ix=labels==j;trajectory=[]
            for k in range(logits.shape[1]):
                c=logits[ix,k].argmax(-1).astype(np.uint8);sc=cd.score(t,A[ix],B[ix],c)
                trajectory.append({'pass':k+1,'valid':int(sc['valid'].sum()),'copy_A':int((c==cd.cube2.perms_to_color_ids(A[ix])).all(1).sum()),'legal':int(sc['legal'].sum())})
            rows[name]={'displacement_bucket':buckets[j],'n':int(ix.sum()),'distance_head_predictions':np.bincount(distpred[ix],minlength=12).tolist(),'per_pass':trajectory}
        allres[run]=rows
        (cd.OUT/'single_move_dynamics_results.json').write_text(json.dumps(allres,indent=2),encoding='utf-8')
        print('D1 HELDOUT',run,json.dumps({k:v for k,v in rows.items() if v['displacement_bucket']==9}),flush=True)

if __name__=='__main__':main()
