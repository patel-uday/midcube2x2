import sys, numpy as np
sys.path.insert(0,'./analysis-workspace/cube2mid')
import cube2
T=cube2.DistanceTable(verbose=False); rng=np.random.default_rng(3)
for d in (6,7,8):
    idx=rng.choice(T.by_distance[d],600,replace=False); G=T.perms[idx]
    A=np.broadcast_to(cube2.IDENTITY,(len(G),24)).copy()
    sets=[set() for _ in G]
    for r in range(4):
        C,_,_=cube2.canonical_midpoints(T,A,G,rng=None if r==0 else rng)
        for i,c in enumerate(C): sets[i].add(c.tobytes())
    nall=[];cov=[]
    for i,g in enumerate(G):
        M=cube2.all_midpoints(T,cube2.IDENTITY,g)[0]; n=len(M); nall.append(n); cov.append(len(sets[i])/n)
    nall=np.array(nall);cov=np.array(cov)
    print(f"D{d}: valid midpoints per pair mean {nall.mean():.2f}, max {nall.max()}, share with 1: {(nall==1).mean():.2f}; share of valid midpoints covered by the 4 training paths {cov.mean():.2f}; pairs fully covered {(cov==1).mean():.2f}")
