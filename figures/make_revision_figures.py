"""Generate manuscript figures exclusively from saved diagnostic result files."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
A=ROOT.parent/'analysis/checkpoint_diagnostics'
F=ROOT/'generated';F.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'axes.labelsize':8,'legend.fontsize':7,'pdf.fonttype':42,'ps.fonttype':42})
def load(path):return json.loads(path.read_text(encoding='utf-8'))
def clean(ax):
    ax.spines[['top','right']].set_visible(False);ax.set_ylim(-2,105);ax.set_yticks([0,25,50,75,100]);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig,ax=plt.subplots(1,2,figsize=(6.5,2.7),layout='constrained');figdata={}
for seed,color in [(0,'#2463a6'),(1,'#c16b1c')]:
    run=f'frontier8_xwide_anypath_seed{seed}';r=load(A/(run+'_fresh_n512.json'))['pass_trajectories']['8'];r=[x for x in r if x['pass']>=4]
    x=[v['pass'] for v in r]
    for key,style,label in [('raw_valid','-','raw'),('MAP_valid','--','legal MAP')]:ax[0].plot(x,[100*v[key]/v['n'] for v in r],style,marker='o',markersize=3,color=color,label=f'Seed {seed}: {label}',linewidth=1.4)
    figdata[run]={'D8_pass4_8':r}
d=load(A/'additional_inspections/antigravity_D1_logit_inspection.json')['models']['frontier8_xwide_anypath_seed1']['per_pass'];h=load(A/'confirm_D1_results.json')['frontier8_xwide_anypath_seed1'];x=list(range(1,9))
ax[1].plot(x,[100*v['raw_valid']/512 for v in d],'-o',markersize=3,color='#c16b1c',label='Raw midpoint validity')
ax[1].plot(x,[100*v['MAP_valid']/512 for v in d],'--o',markersize=3,color='#2463a6',label='Exact legal MAP')
ax[1].plot(x,[100*v['distance_head_correct']/512 for v in h],':',linewidth=1.6,color='#398060',label='Distance head correct')
figdata['D1_seed1']=[{'pass':v['pass'],'raw':v['raw_valid'],'MAP':v['MAP_valid'],'distance_correct':w['distance_head_correct']} for v,w in zip(d,h)]
for a,title in zip(ax,['(a) Distance 8: both width-1024 seeds','(b) Held-out U2: width 1024, seed 1']):
    clean(a);a.set_title(title);a.set_xlabel('Recurrent pass');a.set_ylabel('Correct (%)');a.legend(loc='lower right')
ax[0].set_xticks(range(4,9));ax[1].set_xticks(range(1,9))
for ext in ['pdf','png']:fig.savefig(F/('fig7_recurrent_readout.'+ext),dpi=240)
plt.close(fig)
c=load(A/'additional_inspections/confirm_pass3_results.json');screen=load(A/'additional_inspections/causal_pass3_results.json');fig,ax=plt.subplots(1,2,figsize=(6.5,2.65),layout='constrained')
keys=['normal','zero_branch_1','noise_branch_1'];vals=[c['conditions'][k]['pass8_correct'] for k in keys]
bars=ax[0].bar(range(3),100*np.array(vals)/256,color=['#65748a','#347b73','#b28046'],width=.65)
ax[0].set_xticks(range(3),['Original','Remove FF','Random\nperturbation']);ax[0].set_title('(a) U2 confirmation: 256 disjoint pairs')
for b,v in zip(bars,vals):ax[0].text(b.get_x()+b.get_width()/2,b.get_height()+2,f'{v}/256',ha='center',fontsize=7)
for i,(seed,col) in enumerate([(0,'#2463a6'),(1,'#c16b1c')]):
    r=screen[f'frontier8_xwide_anypath_seed{seed}']['conditions'];v=[r[k]['distance8'][-1]['valid'] for k in ['normal','zero_branch_1']];xx=np.array([0,1])+(i-.5)*.32;b=ax[1].bar(xx,np.array(v)*100/64,width=.3,color=col,label=f'Seed {seed}')
    for bb,n in zip(b,v):ax[1].text(bb.get_x()+bb.get_width()/2,bb.get_height()+2,f'{n}/64',ha='center',fontsize=7)
ax[1].set_xticks([0,1],['Original','Remove FF']);ax[1].set_title('(b) D8 screening: 64 pairs');ax[1].legend(loc='upper right')
for a in ax:clean(a);a.set_ylabel('Final midpoint validity (%)')
for ext in ['pdf','png']:fig.savefig(F/('fig8_intervention_tradeoff.'+ext),dpi=240)
plt.close(fig)
(ROOT/'figure_data_v4.10.json').write_text(json.dumps(figdata,indent=2),encoding='utf-8')
print('Created two vector figures and PNG previews from saved results.')
