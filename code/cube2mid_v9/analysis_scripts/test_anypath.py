import sys, time, numpy as np, torch
sys.path.insert(0,'./analysis-workspace/cube2mid')
import cube2, midpoint_data as md_, midpoint_model as mm
T=cube2.DistanceTable(verbose=False); S=md_.PairSampler(T); rng=np.random.default_rng(1)
b=S.sample(1024,'train',rng,max_d=8)
t=time.time(); y=mm._path_targets(T,b,8,4,rng,'cpu'); print('targets s',time.time()-t)
# all targets valid states along geodesics, final pass target is a valid midpoint
D=b['D'].astype(int)
for r in range(4):
    C=np.array([0])
    cols=y[7,r,:,:24].numpy().astype(np.uint8)
    P,ok=mm.colors_to_perms(cols); assert ok.all()
    v=cube2.verify_midpoints(T,b['A'],b['B'],P)
    print(r, 'valid midpoint', np.mean(v['midpoint'] if isinstance(v,dict) else v), 'dup frac', y[:, r, :, 24].float().mean().item())
# multi-geodesic share and distinct-target counts at final pass
distinct=1+(1-y[7,1:,:,24]).sum(0).numpy()
for d in range(2,9): print(d, 'mean distinct midpoints among 4 paths', distinct[D==d].mean().round(2))
# loss equals CE when all duplicates
lg=torch.randn(1024,24,6)
l1=mm._any_path_loss(lg,y[7]); print('loss',l1.item())
y1=y[7].clone(); y1[1:,:,24]=1
import torch.nn.functional as F
print('dup-masked equals CE:', torch.allclose(mm._any_path_loss(lg,y1), F.cross_entropy(lg.reshape(-1,6), y1[0,:,:24].reshape(-1)), atol=1e-5))
