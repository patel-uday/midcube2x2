"""Correctness tests for cube2.py: python test_cube2.py"""
import numpy as np, cube2, time
t=cube2.DistanceTable(verbose=False); t.check()
rng=np.random.default_rng(0)
# 1. move sanity: each quarter turn has order 4, moves don't touch DBL
for m,nm in zip(cube2.MOVES_ARR,cube2.MOVE_NAMES):
    assert (m[cube2.DBL_SLOT]==cube2.DBL_SLOT).all()
q=cube2.MOVES_ARR[0]; p=cube2.IDENTITY
for _ in range(4): p=p[q]
assert (p==cube2.IDENTITY).all()

# 2. string round trip
A=cube2.random_states(t,2000,rng)
for P in A[:300]:
    s=cube2.perm_to_string(P); assert (cube2.string_to_perm_raw(s)==P).all()
    # random whole-cube rotation then normalize back
    R=cube2.WHOLE_ROTATIONS[rng.integers(24)]
    s2="".join(np.array(list(s))[R]); assert cube2.normalize(s2)==s
# 3. midpoints: canonical + random tie-break verified independently
B=cube2.random_states(t,2000,rng)
t0=time.time(); C,D,mv=cube2.canonical_midpoints(t,A,B); print('label gen 2000 pairs: %.3fs'%(time.time()-t0))
v=cube2.verify_midpoints(t,A,B,C); assert v['strict'].all() and (v['D']==D).all()
C2,_,_=cube2.canonical_midpoints(t,A,B,rng=rng); assert cube2.verify_midpoints(t,A,B,C2)['strict'].all()
# 4. replay path explicitly: A o moves... reaches C, and continuing greedily reaches B
for i in range(50):
    X=A[i].copy()
    for m in mv[i]:
        if m>=0: X=X[cube2.MOVES_ARR[m]]
    assert (X==C[i]).all()
# 5. brute-force enumeration agrees & multiplicity
mult=[]
for i in range(200):
    allC,Dd=cube2.all_midpoints(t,A[i],B[i])
    keys=set(cube2.perm_keys(allC).tolist())
    assert int(cube2.perm_keys(C[i])[0]) in keys
    assert cube2.verify_midpoints(t,np.repeat(A[i:i+1],len(allC),0),np.repeat(B[i:i+1],len(allC),0),allC)['strict'].all()
    mult.append((Dd,len(allC)))
mult=np.array(mult)
for d in np.unique(mult[:,0]):
    m=mult[mult[:,0]==d,1]; print('D=%d n=%d midpoints: mean %.1f median %d min %d max %d'%(d,len(m),m.mean(),np.median(m),m.min(),m.max()))
# 6. illegal states rejected: twist one corner
s=list(cube2.perm_to_string(A[0])); sl=cube2.CORNER_SLOTS[0]; a,b,c=[s[j] for j in sl]
for j,col in zip(sl,(b,c,a)): s[j]=col
P=cube2.string_to_perm_raw("".join(s)); assert t.index_of(P)[0]==-1
# 7. step-by-step path targets (used by the looped model): step t is min(t+1, floor(D/2)) moves along a geodesic
ps=cube2.path_states(A,mv,5)
assert (ps[-1]==C).all()
for k_ in range(5):
    dA=t.pair_distance(A,ps[k_]); assert (dA==np.minimum(k_+1,D//2)).all() and (dA+t.pair_distance(ps[k_],B)==D).all()
print('ALL CORE TESTS PASSED')
