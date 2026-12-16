"""Standalone scientific figure from saved intervention counts."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
fig,axes=plt.subplots(1,2,figsize=(9,3.8),layout='constrained')
for ax,labels,counts,n,title in [(axes[0],['Original','Remove FF','Random\nperturbation'],[90,242,61],256,'Held-out U2: disjoint-pair confirmation'),(axes[1],['Original','Remove FF'],[40,0],64,'D8: exploratory screening control')]:
    bars=ax.bar(labels,[100*x/n for x in counts],color=['#52637e','#347b73','#ad8350'][:len(labels)])
    ax.set_ylim(0,110);ax.set_yticks([0,25,50,75,100]);ax.set_ylabel('Correct at final pass (%)');ax.set_title(title,fontsize=10)
    for b,x in zip(bars,counts):ax.text(b.get_x()+b.get_width()/2,b.get_height()+3,f'{x}/{n}',ha='center',fontsize=10)
    ax.spines[['top','right']].set_visible(False)
fig.suptitle('Removing one pass-3 update preserves an easy answer but harms D8',fontsize=12)
fig.savefig(P/'causal_inspection_figure.png',dpi=180);fig.savefig(P/'causal_inspection_figure.pdf')
(P/'causal_inspection_chart.html').write_text('''<!doctype html><html><head><meta charset="utf-8"><style>img{max-width:100%;height:auto}p{font-size:13px;color:var(--muted-foreground)}</style></head><body><img src="'''+str(P/'causal_inspection_figure.png')+'''" alt="Final accuracy: U2 original 90 of 256, removal 242 of 256, random perturbation 61 of 256. D8 original 40 of 64, removal zero."><p>Width 1024, seed 1. Removal affects the first encoder layer's feed-forward update at pass 3 only. Exploratory intervention; not a general model fix.</p></body></html>''',encoding='utf-8')
