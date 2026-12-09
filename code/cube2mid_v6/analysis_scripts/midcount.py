import sys, numpy as np, torch
sys.path.insert(0,'./analysis-workspace/cube2mid')
import cube2, midpoint_model as mm
torch.set_num_threads(2)
T=cube2.DistanceTable(verbose=False); geod=np.load('./analysis-workspace/struct/geod.npy')
rng=np.random.default_rng(0)
ck=torch.load('./checkpoints/frontier8_seed0_best.pt',map_location='cpu',weights_only=False)
model=mm.MidpointTransformer(mm.ModelConfig(**ck['model_cfg'])); model.load_state_dict(ck['model']); model.eval()
for d in (6,7):
    pool=T.by_distance[d]; multi=pool[geod[pool]>=2]
    idx=rng.choice(multi,1500,replace=False)
    G=T.perms[idx]; A=np.broadcast_to(cube2.IDENTITY,(len(G),24)).copy()
    nmid=np.array([len(cube2.all_midpoints(T,cube2.IDENTITY,g)[0]) for g in G])
    cols=mm.predict_colors(model,cube2.perms_to_color_ids(A),cube2.perms_to_color_ids(G),torch.device('cpu'),batch_size=512)
    C,ok=mm.colors_to_perms(cols); good=np.zeros(len(G),bool); o=np.flatnonzero(ok&(T.index_of(C)>=0))
    a=T.pair_distance(A[o],C[o]); b=T.pair_distance(C[o],G[o]); good[o]=(a+b==d)&(abs(a-b)<=1)
    # did the model output the canonical midpoint when right?
    Cc,_,_=cube2.canonical_midpoints(T,A,G)
    canon=(C==Cc).all(1)&good
    for lab,m in [('midpoint unique',nmid==1),('2+ midpoints',nmid>=2)]:
        print(f"D{d} multi-path pairs, {lab}: n={m.sum()} valid={good[m].mean():.3f} canonical-share-of-correct={canon[m].sum()/max(1,good[m].sum()):.2f}")
