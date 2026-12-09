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
print("Your sequence = value one distance below each wall (W-1):")
for (w,s),d in sorted(data.items()):
    W=min(k for k,v in d.items() if v<.05); print(f"  width {w:3d} seed {s}: wall W={W}, D{W-1}={100*d[W-1]:.1f}%, D{W}={100*d[W]:.1f}%")
# common-slope logistic in log2(width), one centre per distance
Ds=[5,6,7]
pts=[(np.log2(w),D,a) for (w,s),d in data.items() for D,a in d.items() if D in Ds]
def nll(p):
    a=p[0]; c=dict(zip(Ds,p[1:])); L=0
    for x,D,y in pts:
        q=np.clip(expit(a*(x-c[D])),1e-9,1-1e-9); L-=N*(y*np.log(q)+(1-y)*np.log(1-q))
    return L
r=minimize(nll,[4,6.8,7.6,8.3],method="Nelder-Mead",options={"maxiter":20000,"xatol":1e-6,"fatol":1e-6})
a,c5,c6,c7=r.x
print(f"\nfit: slope {a:.2f}; width where each distance reaches 50%: D5 {2**c5:.0f}, D6 {2**c6:.0f}, D7 {2**c7:.0f}")
step=np.mean([c6-c5,c7-c6]); c8=c7+step
print(f"each distance needs {2**step:.2f}x more width; trend puts D8's 50% width at {2**c8:.0f}")
p8=expit(a*(9-c8)); print(f"trend prediction for D8 at width 512: {100*p8:.1f}%  (observed 0 of 1,821; exhaustive 2 of 870,072)")
# seed scatter: residual logit spread at the edge
res=[]
for x,D,y in pts:
    if .02<y<.98: res.append(logit(y)-a*(x-{5:c5,6:c6,7:c7}[D]))
sd=np.std(res,ddof=1); print(f"seed scatter (logit sd at edge cells): {sd:.2f} from {len(res)} cells")
from scipy.stats import norm
mu=a*(9-c8)
print(f"if the trend held, chance a 512 seed gives D8 < 0.2%: {100*norm.cdf((logit(.002)-mu)/sd):.2g}%")
# under a cap: how far can seed scatter push a cell that is at 0?
print("\nseed pairs where a distance at ~0 in one seed was >5% in the other:")
for w in (64,128,192,256):
    d0,d1=data[(w,0)],data[(w,1)]
    for D in sorted(set(d0)&set(d1)):
        if min(d0[D],d1[D])<.01 and max(d0[D],d1[D])>.05: print(f"  width {w}: D{D} {100*d0[D]:.1f}% vs {100*d1[D]:.1f}%")
