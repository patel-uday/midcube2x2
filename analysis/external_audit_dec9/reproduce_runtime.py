from pathlib import Path
import sys, json, time, itertools, gc
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code/cube2mid_v11'))
import cube2, midpoint_data as md
OUT=Path('generated/external_audit'); OUT.mkdir(parents=True,exist_ok=True)
CACHE=Path('generated/external_audit/distance_table.npz')
t0=time.time()
if CACHE.exists():
    z=np.load(CACHE); table=cube2.DistanceTable.__new__(cube2.DistanceTable)
    table.perms=z['perms']; table.keys=z['keys']; table.dist=z['dist']; table.counts=np.bincount(table.dist).tolist()
else:
    # Independently enumerate corner placements; use bounded-memory BFS over the
    # resulting state set instead of the release's large frontier expansion.
    slots=[]
    for s in cube2.CORNER_SLOTS:
        s=list(s); s=[next(i for i in s if abs(cube2.STICKER_NRM[i,1])==1)]+[i for i in s if cube2.STICKER_NRM[i,1]==0]
        if np.linalg.det(cube2.STICKER_NRM[s])<0: s[1],s[2]=s[2],s[1]
        slots.append(s)
    slots=np.array(slots); fixed=next(i for i,s in enumerate(slots) if set(s)==set(cube2.DBL_SLOT)); free=[i for i in range(8) if i!=fixed]
    place=np.empty((8,8,3,3),np.uint8)
    for si,s in enumerate(slots):
        for pi,p in enumerate(slots):
            rr=[r[s] for r in cube2.WHOLE_ROTATIONS if set(r[s])==set(p) and r[s][0]==p[0]]
            assert len(rr)==1
            for k in range(3): place[si,pi,k]=np.roll(rr[0],k)
    twists=np.array(list(itertools.product(range(3),repeat=6)),dtype=np.int8)
    twists=np.concatenate([twists,(-twists.sum(1)%3)[:,None]],1)
    perms=np.empty((cube2.GROUP_ORDER,24),np.uint8)
    for a,p in enumerate(itertools.permutations(free)):
        block=perms[a*729:(a+1)*729]
        block[:,slots[fixed]]=slots[fixed]
        for j,si in enumerate(free): block[:,slots[si]]=place[si,p[j],twists[:,j]]
    keys=cube2.perm_keys(perms); order=np.argsort(keys); keys=keys[order]; perms=perms[order]; del order
    assert np.all(np.diff(keys)>0)
    dist=np.full(len(keys),-1,np.int8)
    solved=int(np.searchsorted(keys,cube2.perm_keys(cube2.IDENTITY)[0])); dist[solved]=0
    frontier=np.array([solved],np.int64); d=0
    while len(frontier):
        chunks=[]
        for i in range(0,len(frontier),4096):
            nb=perms[frontier[i:i+4096]][:,cube2.MOVES_ARR].reshape(-1,24)
            k=cube2.perm_keys(nb); idx=np.searchsorted(keys,k)
            assert np.all(idx<len(keys)) and np.array_equal(keys[idx],k), 'enumerated set is not closed under moves'
            new=np.unique(idx[dist[idx]<0]); dist[new]=d+1; chunks.append(new)
        frontier=np.concatenate(chunks); d+=1
        print('bounded BFS depth',d,'new',len(frontier),'seconds',round(time.time()-t0,1),flush=True)
    table=cube2.DistanceTable.__new__(cube2.DistanceTable); table.perms=perms; table.keys=keys; table.dist=dist; table.counts=np.bincount(dist).tolist()
    table.check(); np.savez(CACHE,perms=perms,keys=keys,dist=dist)
table.by_distance=[np.flatnonzero(table.dist==d) for d in range(12)]
table.check(); print('TABLE CHECK PASSED',table.counts,flush=True)

# Directly execute the released sampler and instrument its component identities.
# The gi_u / gi_n marker uses indices, not inferred distance categories.
sampler=md.PairSampler(table)
source=(ROOT/'code/cube2mid_v11/midpoint_data.py').read_text(encoding='utf-8')
source=source.replace('As, Gs = [], []','As, Gs, Cs = [], [], []')
source=source.replace('As.append(A[keep]); Gs.append(G[keep])','As.append(A[keep]); Gs.append(G[keep]); Cs.append((np.arange(m)<n_uni)[keep] if dist_mode != "natural" else np.zeros(keep.sum(), bool))')
source=source.replace('A, G = A[perm], G[perm]','A, G = A[perm], G[perm]\n        component = np.concatenate(Cs)[:n][perm]')
source=source.replace('"moves": moves}', '"moves": moves, "audit_uniform_component": component}')
ns={'__name__':'audited_sampler'}; exec(compile(source,'instrumented_release_sampler','exec'),ns)
sampler=ns['PairSampler'](table)
measurements=[]
for bs in [256,512,1024]:
    for min_d in [0,1]:
        rng=np.random.default_rng(123); count=np.zeros(12,int); comp=0; total=0
        for _ in range(50):
            b=sampler.sample(bs,'train',rng,dist_mode='mix',min_d=min_d,max_d=11)
            count+=np.bincount(b['D'],minlength=12); comp+=int(b['audit_uniform_component'].sum()); total+=bs
        measurements.append(dict(microbatch=bs,min_d=min_d,n=total,uniform_component=comp/total,distance_counts=count.tolist(),D8_10_fraction=float(count[8:11].sum()/total)))
        print('SAMPLER',measurements[-1],flush=True)
(OUT/'sampler_measurements.json').write_text(json.dumps(measurements,indent=2),encoding='utf-8')

# Reproduce shared test set and check split isolation and exact labels.
cube2.WAYPOINT_K=0; cube2.MID_ROUND='floor'
ev=md.make_eval_sets(md.PairSampler(table),20000)
data=ev['test_heldout_G/uniform']
assert np.all(md.bucket_of_keys(cube2.perm_keys(cube2.relative(data['A'],data['B'])))==9)
assert np.isin(md.bucket_of_keys(cube2.perm_keys(data['A'])),np.arange(8)).all()
assert cube2.verify_midpoints(table,data['A'],data['B'],data['C'])['strict'].all()
print('SHARED TEST COUNTS',np.bincount(data['D'],minlength=12).tolist(),flush=True)
np.savez('generated/external_audit/shared_eval.npz',**{k:v for k,v in data.items()})

# Independent, slow shortest-path enumeration for sampled targets.
rng=np.random.default_rng(708)
for D in [6,7,8,9]:
    inds=np.flatnonzero(data['D']==D)
    for i in inds[:5]:
        allc,d=cube2.all_midpoints(table,data['A'][i],data['B'][i])
        assert int(cube2.perm_keys(data['C'][i])[0]) in set(cube2.perm_keys(allc).tolist())
print('LABEL AND SPLIT CHECKS PASSED',round(time.time()-t0,1),'seconds',flush=True)

if '--no-inference' in sys.argv: sys.exit(0)
import torch
import midpoint_model as mm
torch.set_num_threads(2)
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
checks={}
for name in ['frontier8_wide_anypath_seed0','frontier8_wide_anypath_seed1','frontier8_xwide_anypath_seed0','frontier8_anypath_waypoint3_seed0']:
    print('LOADING',name,device,flush=True)
    ck=torch.load(ROOT/'checkpoints'/f'{name}_best.pt',map_location='cpu',weights_only=False)
    model=mm.MidpointTransformer(mm.ModelConfig(**ck['model_cfg'])); model.load_state_dict(ck['model']); model=model.to(device).eval()
    cfg=ck['train_cfg']; mm.set_out_init(cfg.get('out_init','A')); cube2.WAYPOINT_K=cfg.get('waypoint',0); cube2.MID_ROUND=cfg.get('mid_round','floor')
    saved=json.loads((ROOT/'results'/name/'results.json').read_text(encoding='utf-8'))
    checks[name]={'step':ck['step'],'train_cfg':cfg,'distances':{}}
    for D in [7,8,9]:
        ix=np.flatnonzero(data['D']==D)
        # Full D8 slice; other distances sampled to control runtime.
        if D!=8: ix=ix[:200]
        b={k:v[ix] for k,v in data.items()}
        pred=mm.predict_colors(model,cube2.perms_to_color_ids(b['A']),cube2.perms_to_color_ids(b['B']),device,batch_size=16)
        perm,parse=mm.colors_to_perms(pred)
        v=cube2.verify_midpoints(table,b['A'],b['B'],perm)
        # Recompute acceptance explicitly, without using v['midpoint'].
        legal=parse & v['legal']; geo=legal & (v['dAC']+v['dCB']==D)
        midpoint=geo & (np.abs(v['dAC']-v['dCB'])<=1)
        waypoint=geo & (v['dAC']==3)
        rr=dict(n=len(ix),legal=int(legal.sum()),midpoints=int(midpoint.sum()),waypoints3=int(waypoint.sum()),stored_accuracy=saved['test_heldout_G/uniform']['per_distance'][str(D)]['valid_midpoint'])
        checks[name]['distances'][D]=rr; print(name,D,rr,flush=True)
    del model,ck; gc.collect()
    if device.type=='cuda': torch.cuda.empty_cache()
    (OUT/'checkpoint_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
print('RUNTIME AUDIT COMPLETE',round(time.time()-t0,1),'seconds',flush=True)
