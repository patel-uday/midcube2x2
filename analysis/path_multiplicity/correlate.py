import sys, json, numpy as np, torch
sys.path.insert(0, './analysis-workspace/cube2mid')
import cube2, midpoint_model as mm
torch.set_num_threads(2)
T = cube2.DistanceTable(verbose=False)
geod=np.load('./analysis-workspace/struct/geod.npy'); down=np.load('./analysis-workspace/struct/down.npy'); side=np.load('./analysis-workspace/struct/side.npy')
rng=np.random.default_rng(0)
sel={d: rng.choice(T.by_distance[d], size=4000, replace=False) for d in (6,7,8)}
res={}
for name,path in [('seed0','./checkpoints/frontier8_seed0_best.pt'),('seed1','./checkpoints/frontier8_seed1_best.pt')]:
    ck=torch.load(path,map_location='cpu',weights_only=False)
    model=mm.MidpointTransformer(mm.ModelConfig(**ck['model_cfg'])); model.load_state_dict(ck['model']); model.eval()
    for d,idx in sel.items():
        G=T.perms[idx]; A=np.broadcast_to(cube2.IDENTITY,(len(G),24)).copy()
        cols=mm.predict_colors(model, cube2.perms_to_color_ids(A), cube2.perms_to_color_ids(G), torch.device('cpu'), batch_size=512)
        C,ok=mm.colors_to_perms(cols)
        good=np.zeros(len(G),bool)
        o=np.flatnonzero(ok & (T.index_of(C)>=0))
        if len(o):
            a=T.pair_distance(A[o],C[o]); b=T.pair_distance(C[o],G[o])
            good[o]=(a+b==d)&(np.abs(a-b)<=1)
        g=geod[idx]; dn=down[idx]; sd=side[idx]
        r={'acc':float(good.mean())}
        r['by_geodesics']={lab:[float(good[m].mean()) if m.any() else None,int(m.sum())] for lab,m in [('1',g==1),('2',g==2),('3-5',(g>=3)&(g<=5)),('6+',g>=6)]}
        r['by_side_deg']={str(s):[float(good[sd==s].mean()),int((sd==s).sum())] for s in np.unique(sd) if (sd==s).sum()>=100}
        res[f'{name}/D{d}']=r
        print(name,d,json.dumps(r),flush=True)
json.dump(res,open('./analysis-workspace/struct/correlate.json','w'),indent=1)
