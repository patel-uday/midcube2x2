import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
N=1800
# unseen-displacement valid fractions, any-path floor-label 8-pass models (handoff/tracker)
data = {  # (width, seed): {D: acc}
 (64,0):{3:.744,4:.063,5:0}, (64,1):{3:.656,4:0,5:0},
 (128,0):{5:.951,6:.001,7:0}, (128,1):{5:.636,6:0,7:0},
 (192,0):{5:.974,6:.352,7:0}, (192,1):{5:.995,6:.922,7:.147,8:0},
 (256,0):{5:.991,6:.988,7:.464,8:0}, (256,1):{5:.989,6:.899,7:.227,8:0},
 (512,0):{6:.995,7:.933,8:0}, (512,1):{5:.994,6:.951,7:.232,8:0},
}
data[(1024,0)]={7:.993,8:.845,9:.017}   # added Dec 5 (held-out displacements)
for Ds in ([5,6,7],[5,6,7,8]):
    pts=[(np.log2(w),D,a) for (w,s),d in data.items() for D,a in d.items() if D in Ds]
    def nll(p):
        a=p[0]; c=dict(zip(Ds,p[1:])); L=0
        for x,D,y in pts:
            q=np.clip(expit(a*(x-c[D])),1e-9,1-1e-9); L-=N*(y*np.log(q)+(1-y)*np.log(1-q))
        return L
    r=minimize(nll,[4]+[6.8+0.8*i for i in range(len(Ds))],method="Nelder-Mead",options={"maxiter":40000,"xatol":1e-7,"fatol":1e-7})
    a=r.x[0]; c=r.x[1:]
    print("distances",Ds,"slope %.2f"%a,"50% widths:",{D:round(2**ci) for D,ci in zip(Ds,c)})
