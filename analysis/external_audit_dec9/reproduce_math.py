from pathlib import Path
import json, csv, math, zipfile, hashlib
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[2]
OUT = Path('generated/external_audit'); OUT.mkdir(parents=True, exist_ok=True)
runs=[]
for p in sorted((ROOT/'results').glob('*/results.json')):
    j=json.loads(p.read_text(encoding='utf-8'))
    name=p.parent.name
    if name.startswith(('frontier8_tiny_anypath_seed','frontier8_small_anypath_seed','frontier8_mid_anypath_seed','frontier8_wide_anypath_seed','frontier8_xwide_anypath_seed')) or name in ['frontier8_anypath_seed0','frontier8_anypath_seed1']:
        runs.append((name,j))
rows=[]
for name,j in runs:
    for d,v in j['test_heldout_G/uniform']['per_distance'].items():
        n=int(v['n']); k=round(n*v['valid_midpoint'])
        rows.append(dict(run=name,width=j['model_cfg']['d_model'],seed=j['train_cfg']['seed'],distance=int(d),n=n,k=k,accuracy=k/n))
with (OUT/'width_counts.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def fit(rows,Ds):
    q=[r for r in rows if r['distance'] in Ds]
    x=np.array([math.log2(r['width']) for r in q]); idx=np.array([Ds.index(r['distance']) for r in q]); n=np.array([r['n'] for r in q]); k=np.array([r['k'] for r in q])
    def loss(p):
        z=p[0]*(x-p[1:][idx]); return np.sum(n*np.logaddexp(0,z)-k*z)
    res=minimize(loss,[4]+[6.8+.8*i for i in range(len(Ds))],method='L-BFGS-B',bounds=[(.01,100)]+[(0,20)]*len(Ds))
    a=res.x[0]; c=res.x[1:]; ratios=np.exp2(np.diff(c))
    step=float(np.mean(np.diff(c))); next_c=c[-1]+step
    return dict(Ds=Ds,slope=float(a),centers=dict(zip(map(str,Ds),np.exp2(c).tolist())),ratios=ratios.tolist(),geometric_ratio=2**step,next_center=2**next_c,next_prediction={str(w):float(expit(a*(math.log2(w)-next_c))) for w in [512,1024]},nll=float(res.fun),success=bool(res.success))

fits={}
for tag,rs,ds in [('pre1024_all_D5_7',[r for r in rows if r['width']<=512],[5,6,7]),('all_D5_8',rows,[5,6,7,8]),('all_D5_7',rows,[5,6,7])]:
    fits[tag]=fit(rs,ds)

# Exact two-sided Clopper-Pearson intervals, conditional on each trained model.
cis={}
for r in rows:
    if r['distance']==8 and r['width']>=256:
        n,k=r['n'],r['k']; cis[r['run']]={'n':n,'k':k,'lo':0 if k==0 else float(beta.ppf(.025,k,n-k+1)),'hi':1 if k==n else float(beta.ppf(.975,k+1,n-k))}

summary={'fits':fits,'D8_conditional_CIs':cis,'width_runs':[],'configuration':[]}
for name,j in runs:
    pd=j['test_heldout_G/uniform']['per_distance']; tc=j['train_cfg']
    ds={int(k):v['valid_midpoint'] for k,v in pd.items()}; wall=min(d for d in ds if ds[d]<.05); front=max(d for d in ds if ds[d]>=.5)
    summary['width_runs'].append(dict(run=name,width=j['model_cfg']['d_model'],W=wall,F=front,D5=ds[5],D6=ds[6],D7=ds[7],D8=ds[8],D9=ds[9]))
    summary['configuration'].append(dict(run=name,best_step=j['best_step'],model=j['model_cfg'],train=tc,curriculum=j.get('curriculum')))

# Apply known collection bug to synthetic acceptance to expose expected mixture.
rng=np.random.default_rng(618)
mix=[]
for n in [256,512,1024]:
    fr=[]
    for _ in range(3000):
        need=n; parts=[]
        while need>0:
            m=int(need*1.6)+16; nu=round(m*.5)
            component=np.arange(m)<nu
            kept=component[rng.random(m)<.8]
            parts.extend(kept.tolist()); need-=len(kept)
        fr.append(np.mean(parts[:n]))
    mix.append(dict(microbatch=n,nominal_uniform=.5,observed_uniform_component=float(np.mean(fr)),assumed_endpoint_acceptance=.8))
summary['synthetic_sampler_mixture']=mix

# Verify released code versions contain same ordering/truncation and global parameter handling.
versions={}
for v in [2,4,5,6,7,8,9,10,11]:
    zp=ROOT/'code'/f'midcube2x2_v{v}.zip'
    if not zp.exists(): continue
    with zipfile.ZipFile(zp) as z:
        versions[v]={}
        for base in ['midpoint_data.py','midpoint_model.py','cube2.py']:
            ns=[n for n in z.namelist() if n.endswith('/'+base) or n==base]
            if len(ns)!=1: versions[v][base]={'matches':ns}; continue
            b=z.read(ns[0]); t=b.decode('utf-8-sig')
            versions[v][base]={'sha256':hashlib.sha256(b).hexdigest(),'prefix_truncation':('gi = np.concatenate([gi_u, gi_n])' in t and 'np.concatenate(As)[:n]' in t),'gate_fixed_sample':('_gate_sets' in t)}
summary['version_checks']=versions
(OUT/'math_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in summary.items() if k not in ['configuration','version_checks']},indent=2))
print('VERSION CHECKS',json.dumps(versions,indent=2))
