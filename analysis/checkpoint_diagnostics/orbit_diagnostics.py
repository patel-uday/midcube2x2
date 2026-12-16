"""Same-displacement, different-endpoint orbit diagnostic; no training."""
from pathlib import Path
import gc,hashlib,json,time
import numpy as np
import torch
from scipy.stats import spearmanr
import checkpoint_diagnostics as cd

OUT=cd.OUT

def group_statistics(y,seed):
    # Rows are independently chosen displacements; columns vary A within a row.
    g,m=y.shape;p=float(y.mean());means=y.mean(1)
    msb=m*np.var(means,ddof=1);msw=np.mean(np.var(y.astype(float),axis=1,ddof=1));den=msb+(m-1)*msw
    icc=float((msb-msw)/den) if den else None
    rng=np.random.default_rng(seed);boot=np.array([y[rng.integers(g,size=g)].mean() for _ in range(2000)])
    null=[];flat=y.ravel()
    for _ in range(1000):null.append(np.var(rng.permutation(flat).reshape(g,m).mean(1)))
    observed=float(np.var(means))
    return {'valid':int(y.sum()),'n':int(y.size),'group_cluster_bootstrap95':np.quantile(boot,[.025,.975]).tolist(),'groups_all_success':int(y.all(1).sum()),'groups_no_success':int((~y.any(1)).sum()),'groups_mixed_success':int(((means>0)&(means<1)).sum()),'successes_per_group_histogram':np.bincount(y.sum(1).astype(int),minlength=m+1).tolist(),'intraclass_correlation':icc,'between_group_rate_variance':observed,'exchangeable_labels_permutation_p':float((1+sum(v>=observed-1e-15 for v in null))/1001),'mean_success_rate':p}

def make_sample(t,ng=64,na=8):
    rng=np.random.default_rng(20261218);bucket=cd.md.bucket_of_keys(t.keys);pool=np.flatnonzero(bucket<8)
    As=[];Bs=[];Ds=[];gs=[];counts=[];progress=[]
    for D in [7,8,9]:
        gids=rng.choice(np.flatnonzero((bucket==9)&(t.dist==D)),size=ng,replace=False)
        sphere=t.perms[t.by_distance[D//2]]
        for gi in gids:
            G=t.perms[gi];aa=[];bb=[]
            while len(aa)<na:
                A=t.perms[pool[rng.integers(len(pool),size=na*2)]];B=cd.cube2.compose(A,np.broadcast_to(G,A.shape));bi=t.index_of(B)
                for a,b,keep in zip(A,B,bucket[bi]<8):
                    if keep and not any(np.array_equal(a,x) for x in aa):aa.append(a);bb.append(b)
                    if len(aa)==na:break
            nmid=int((t.pair_distance(sphere,np.broadcast_to(G,sphere.shape))==D-D//2).sum())
            neighbors=cd.cube2.compose(np.broadcast_to(G,(9,24)),cd.cube2.MOVES_ARR)
            down=int((t.pair_distance(np.broadcast_to(cd.cube2.IDENTITY,neighbors.shape),neighbors)==D-1).sum())
            As.extend(aa);Bs.extend(bb);Ds.extend([D]*na);gs.extend([int(gi)]*na);counts.extend([nmid]*na);progress.extend([down]*na)
    d={'A':np.array(As),'B':np.array(Bs),'D':np.array(Ds),'gids':np.array(gs),'n_floor_midpoints':np.array(counts),'down_neighbors':np.array(progress)}
    assert (t.pair_distance(d['A'],d['B'])==d['D']).all()
    assert (cd.md.bucket_of_keys(cd.cube2.perm_keys(cd.cube2.relative(d['A'],d['B'])))==9).all()
    assert (cd.md.bucket_of_keys(cd.cube2.perm_keys(d['A']))<8).all() and (cd.md.bucket_of_keys(cd.cube2.perm_keys(d['B']))<8).all()
    np.savez(OUT/'orbit_sample.npz',**d)
    return d

def main():
    torch.set_num_threads(2);torch.manual_seed(20261218);t=cd.table_load();f=OUT/'orbit_sample.npz'
    d=dict(np.load(f)) if f.exists() else make_sample(t)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for run in cd.RUNS:
        cache=OUT/(run+'_orbit_logits.npz');dest=OUT/(run+'_orbit.json');path=cd.CK/(run+'_best.pt')
        if cache.exists():z=np.load(cache);lg=z['logits'];sha=str(z['checkpoint_sha256'])
        else:
            with path.open('rb') as q:sha=hashlib.file_digest(q,'sha256').hexdigest()
            ck=torch.load(path,map_location='cpu',weights_only=False);model=cd.mm.MidpointTransformer(cd.mm.ModelConfig(**ck['model_cfg']));model.load_state_dict(ck['model']);del ck;gc.collect();model=model.to(device).eval();cd.mm.set_out_init('A')
            print('Orbit inference',run,flush=True);lg,dl=cd.inference(model,d['A'],d['B'],device)
            np.savez_compressed(cache,logits=lg,distance_logits=dl,checkpoint_sha256=sha);del model;gc.collect();torch.cuda.empty_cache()
        sc=cd.score(t,d['A'],d['B'],lg[:,-1].argmax(-1).astype(np.uint8));report={}
        for D in [7,8,9]:
            ix=d['D']==D;y=sc['valid'][ix].reshape(64,8);z=group_statistics(y,20261218+D)
            num=d['n_floor_midpoints'][ix].reshape(64,8)[:,0];down=d['down_neighbors'][ix].reshape(64,8)[:,0]
            if np.std(y.mean(1))>0 and np.std(num)>0:
                rho,p=spearmanr(num,y.mean(1));z['floor_midpoint_count_spearman']={'rho':float(rho),'p_exploratory':float(p)}
            z['n_floor_midpoints_histogram']={str(int(k)):int((num==k).sum()) for k in np.unique(num)}
            z['n_displacements']=64;z['endpoints_per_displacement']=8
            z['floor_midpoint_counts']=num.tolist();z['down_neighbors']=down.tolist();report[D]=z
        result={'run':run,'checkpoint_sha256':sha,'sample_seed':20261218,'by_distance':report,'interpretation_limit':'Different valid midpoints are allowed. Mixed success within a displacement shows endpoint-dependent performance, not violation of deterministic output equivariance. All p-values exploratory; groups are the independent units.'}
        dest.write_text(json.dumps(result,indent=2),encoding='utf-8')
        print('ORBIT RESULT',run,json.dumps({D:{k:z[k] for k in ['valid','n','groups_mixed_success','intraclass_correlation']} for D,z in report.items()}),flush=True)
        del lg;gc.collect()

if __name__=='__main__':main()
