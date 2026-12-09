from pathlib import Path
import json, itertools, math
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit
OUT=Path('generated/external_audit')
rows=[]
import csv
for r in csv.DictReader((OUT/'width_counts.csv').open()): rows.append({k:(float(v) if k=='accuracy' else int(v) if k in ['width','seed','distance','n','k'] else v) for k,v in r.items()})

def fit(rs,Ds,objective='binomial'):
    q=[r for r in rs if r['distance'] in Ds]
    x=np.array([math.log2(r['width']) for r in q]); ids=np.array([Ds.index(r['distance']) for r in q]); n=np.array([r['n'] for r in q]); k=np.array([r['k'] for r in q]); y=k/n
    def loss(p):
        z=p[0]*(x-p[1:][ids])
        return float(np.sum(n*np.logaddexp(0,z)-k*z)) if objective=='binomial' else float(np.sum((expit(z)-y)**2))
    r=minimize(loss,[4]+[6.8+.8*i for i in range(len(Ds))],method='L-BFGS-B',bounds=[(.01,100)]+[(0,20)]*len(Ds))
    a=r.x[0]; c=r.x[1:]; step=np.mean(np.diff(c)); c8=c[-1]+step
    return dict(slope=float(a),centers=np.exp2(c).tolist(),extrapolated_distance=Ds[-1]+1,next_p512=float(expit(a*(9-c8))),next_p1024=float(expit(a*(10-c8))),average_ratio=float(2**step))

fits=[]
for seeds in itertools.product([0,1],repeat=5):
    choose=dict(zip([64,128,192,256,512],seeds))
    rs=[r for r in rows if r['width']<=512 and r['seed']==choose[r['width']]]
    fits.append(dict(seed_choice=seeds,**fit(rs,[5,6,7])))
points={}
for obj in ['binomial','mse']:
    points[obj]=dict(pre=fit([r for r in rows if r['width']<=512],[5,6,7],obj),post=fit(rows,[5,6,7,8],obj))

summary=json.loads((OUT/'math_summary.json').read_text())
p=summary['fits']['pre1024_all_D5_7']['next_prediction']['512']
a=summary['fits']['pre1024_all_D5_7']['slope']
hi0=summary['D8_conditional_CIs']['frontier8_wide_anypath_seed0']['hi']
lo1=summary['D8_conditional_CIs']['frontier8_xwide_anypath_seed0']['lo']
out=dict(seed_selection_sensitivity={'note':'32 one-run-per-width combinations; descriptive sensitivity, NOT a confidence interval and not a bootstrap of unseen 1024 seeds','D8p1024_range':[min(v['next_p1024'] for v in fits),max(v['next_p1024'] for v in fits)],'average_ratio_range':[min(v['average_ratio'] for v in fits),max(v['average_ratio'] for v in fits)],'all_fits':fits},objectives=points,conditional_curve_miss={'pre_fit_p512':p,'expected_successes':1821*p,'log10_P_zero_if_fixed_binomial_p':1821*math.log10(1-p),'note':'Conditional diagnostic of a fixed probability curve, NOT a p-value for a population scaling law with training randomness.'},conditional_D8_steepness={'illustrative_slope_using_marginal_CI_bounds':float(logit(lo1)-logit(hi0)),'common_slope_D5_7':a,'note':'Bounds are per fixed trained model, not a confidence interval for average performance over training seeds.'},parameter_ratio_1024_to512=25258002/6337554,log_width_doublings_256to1024=2)
(OUT/'sensitivity.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in out.items() if k!='seed_selection_sensitivity'},indent=2)); print('SELECTION RANGES',out['seed_selection_sensitivity']['D8p1024_range'],out['seed_selection_sensitivity']['average_ratio_range'])
