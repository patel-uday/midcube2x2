import sys, json, time, numpy as np
sys.path.insert(0, './analysis-workspace/cube2mid')
import cube2
t0=time.time()
T = cube2.DistanceTable(verbose=False); T.check()
P = T.perms; N=len(P); dist=T.dist.astype(np.int8)
nb = np.empty((N,9), np.int32)
for m in range(9):
    for i in range(0,N,500000):
        nb[i:i+500000,m] = T.index_of(cube2.compose(P[i:i+500000], np.broadcast_to(cube2.MOVES_ARR[m], (min(500000,N-i),24))))
assert (nb>=0).all()
nd = dist[nb]                        # neighbour distances
down = (nd == dist[:,None]-1).sum(1); side=(nd==dist[:,None]).sum(1); up=(nd==dist[:,None]+1).sum(1)
# number of shortest paths from identity
cnt = np.zeros(N, np.float64); cnt[dist==0]=1
for d in range(1, dist.max()+1):
    idx = np.flatnonzero(dist==d)
    c = np.zeros(len(idx))
    for m in range(9):
        j = nb[idx,m]; ok = dist[j]==d-1
        c += np.where(ok, cnt[j], 0)
    cnt[idx]=c
out={}
for d in range(dist.max()+1):
    m = dist==d
    out[d]=dict(n=int(m.sum()), cum_frac=float((dist<=d).mean()),
        down_mean=float(down[m].mean()), frac_multi_down=float((down[m]>=2).mean()),
        side_mean=float(side[m].mean()), up_mean=float(up[m].mean()),
        geodesics_median=float(np.median(cnt[m])), geodesics_mean=float(cnt[m].mean()))
np.save('./analysis-workspace/struct/geod.npy', cnt); np.save('./analysis-workspace/struct/down.npy', down); np.save('./analysis-workspace/struct/side.npy', side)
json.dump(out, open('./analysis-workspace/struct/levels.json','w'), indent=1)
print(f"{'d':>2} {'states':>9} {'cum%':>6} {'down':>5} {'multi':>6} {'side':>5} {'up':>5} {'geod med':>9} {'geod mean':>10} {'growth':>6}")
prev=None
for d,v in out.items():
    g = v['n']/prev if prev else float('nan'); prev=v['n']
    print(f"{d:2d} {v['n']:9d} {100*v['cum_frac']:6.2f} {v['down_mean']:5.2f} {v['frac_multi_down']:6.3f} {v['side_mean']:5.2f} {v['up_mean']:5.2f} {v['geodesics_median']:9.0f} {v['geodesics_mean']:10.1f} {g:6.2f}")
print(f"{time.time()-t0:.0f}s")
