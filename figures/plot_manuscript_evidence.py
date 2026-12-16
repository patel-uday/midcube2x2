"""Build probe and training-history figures from saved public JSONs only.

No training, checkpoint loading, model inference, or probe refitting.
Run from any directory: python figures/plot_manuscript_evidence.py
"""
from pathlib import Path
import hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=HERE/'generated'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'legend.fontsize':7,'pdf.fonttype':42})
sources={}
def read(name):
    p=ROOT/name
    sources[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    return json.loads(p.read_text(encoding='utf-8'))
def save(fig,name):
    for ext in ['pdf','png']:
        fig.savefig(OUT/(name+'.'+ext),dpi=220,metadata={'CreationDate':None} if ext=='pdf' else None)
    plt.close(fig)
def clean(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(alpha=.18)
    ax.set_axisbelow(True)

fig,axes=plt.subplots(1,2,figsize=(7.0,3.0),layout='constrained')
probe_rows=[]
for w,suffix,col,marker in [(64,'tiny_anypath','#8b9cbd','o'),(128,'small_anypath','#6083aa','s'),(192,'mid_anypath','#34639b','^'),(256,'anypath','#156c71','D'),(512,'wide_anypath','#b35c37','P')]:
    run='frontier8_'+suffix+'_seed0'
    name='analysis/analysis_frontier8_'+suffix+'/results.json'
    pr=read(name)
    assert pr['checkpoint']['model_cfg']['n_loops']==8
    assert pr['checkpoint']['model_cfg']['d_model']==w
    assert Path(pr['checkpoint']['path']).name==run+'_best.pt'
    assert read('results/'+run+'/results.json')['train_cfg']['path_samples']==4
    pp=pr['probe']['by_pass'][-1]['test_heldout_G']['by_distance']
    rr=read('results/'+run+'/results.json')['test_heldout_G/uniform']['per_distance']
    ds=range(3,12)
    x=[100*pp[str(d)] for d in ds]
    y=[100*rr[str(d)]['valid_midpoint'] for d in ds]
    axes[0].scatter(x,y,s=28,color=col,marker=marker,label=f'Width {w}',alpha=.8,edgecolors='white',linewidths=.35)
    probe_rows.append({'run':run,'sample_pairing':'probe evaluation and main test are different samples','points':[{'distance':d,'probe_accuracy':pp[str(d)],'midpoint_accuracy':rr[str(d)]['valid_midpoint']} for d in ds]})
for seed,col,marker,filename in [(0,'#2565a2','o','analysis/cloud_workspace/x1024/A_frontier8_xwide_anypath_seed0.json'),(1,'#bb7234','s','analysis/analysis_frontier8_xwide_anypath_seed1/interval_probe_seed2026.json')]:
    pr=read(filename)
    assert pr['width']==1024 and pr['passes']==8
    rows=[v for v in pr['rows'] if v['D']>=3]
    axes[1].scatter([100*v['probe_right'] for v in rows],[100*v['valid'] for v in rows],s=28,color=col,marker=marker,label=f'Seed {seed}',alpha=.8)
    for d in [8,9]:
        v=next(v for v in rows if v['D']==d)
        offset=(-6,6 if seed==0 else -11) if d==8 else (-38,34 if seed==0 else 17)
        axes[1].annotate(f'D{d}, s{seed}',(100*v['probe_right'],100*v['valid']),xytext=offset,textcoords='offset points',ha='right',fontsize=7,color=col)
    probe_rows.append({'run':f'frontier8_xwide_anypath_seed{seed}','sample_pairing':'paired 800 examples per distance; interval/probe sample','points':[{'distance':v['D'],'n':v['n'],'probe_accuracy':v['probe_right'],'midpoint_accuracy':v['valid']} for v in rows]})
for ax,title in zip(axes,['(a) Eight-pass any-path models, seed 0','(b) Width 1024, both seeds']):
    clean(ax);ax.set(xlabel='Final-pass distance probe accuracy (%)',ylabel='Valid midpoints (%)',xlim=(-3,104),ylim=(-3,104),title=title)
    ax.legend(loc='upper left')
save(fig,'fig_probe_matched_recipe')

fig,axes=plt.subplots(1,2,figsize=(7,2.9),layout='constrained')
history_rows=[]
conditions=[('frontier8_wide_anypath_seed0','512, seed 0','#62768d','-'),('frontier8_wide_anypath_seed1','512, seed 1','#62768d','--'),('frontier8_wide_anypath_sched1024_seed0','512, schedule replay','#168274','-'),('frontier8_xwide_anypath_seed0','1024, seed 0','#2465ad','-'),('frontier8_xwide_anypath_seed1','1024, seed 1','#bd7334','-')]
for run,label,color,ls in conditions:
    data=read('results/'+run+'/history.json')
    hist=data['history']
    unlock=next(x['step'] for x in data['curriculum']['unlocks'] if x['from_d']==7)
    for ax,split in zip(axes,['val/uniform','val/natural']):
        x=[v['step']/1000 for v in hist]
        y=[100*v[split]['valid_midpoint'] for v in hist]
        ax.plot(x,y,color=color,ls=ls,lw=1.35,label=label)
        # The opening step is shown exactly, not rounded to an evaluation step.
        ax.axvline(unlock/1000,color=color,ls=':',lw=.75,alpha=.48)
    history_rows.append({'run':run,'D8_unlock_step':unlock,'history':hist})
for ax,title in zip(axes,['(a) Distance-balanced validation','(b) Natural-distance validation']):
    clean(ax);ax.set(xlabel='Optimizer updates (thousands)',ylabel='Valid midpoints (%)',xlim=(0,61),ylim=(-1,101),title=title)
axes[0].legend(loc='lower right')
save(fig,'fig_training_dynamics')
(HERE/'manuscript_evidence_data.json').write_text(json.dumps({'source_sha256':sources,'probe_points':probe_rows,'training_histories':history_rows},indent=2)+'\n',encoding='utf-8')
print('Saved two figure PDFs/PNGs and their exact input values and hashes.')
