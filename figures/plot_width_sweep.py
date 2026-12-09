"""Plot the archived ordinary width sweep; write only to generated/figures."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
GROUPS={64:'frontier8_tiny_anypath',128:'frontier8_small_anypath',192:'frontier8_mid_anypath',
        256:'frontier8_anypath',512:'frontier8_wide_anypath',1024:'frontier8_xwide_anypath'}
if __name__=='__main__':
    fig,ax=plt.subplots(figsize=(7,4))
    for width,prefix in GROUPS.items():
        records=[]
        for p in sorted((ROOT/'results').glob(prefix+'_seed*/results.json')):
            d=json.loads(p.read_text())
            cells=d['test_heldout_G/uniform']['per_distance']
            records.append([100*cells[str(i)]['valid_midpoint'] for i in range(1,12)])
        ys=np.array(records)
        mean=ys.mean(0)
        line,=ax.plot(range(1,12),mean,marker='o',label=f'width {width} ({len(ys)} runs)')
        if len(ys)>1:ax.fill_between(range(1,12),ys.min(0),ys.max(0),color=line.get_color(),alpha=.12)
    ax.set(xlabel='Exact distance d(A,B)',ylabel='Valid midpoints (%)',xticks=range(1,12),ylim=(-2,102))
    ax.legend(fontsize=8);fig.tight_layout()
    out=ROOT/'generated/figures';out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/'width_sweep.png',dpi=180)
    fig.savefig(out/'width_sweep.pdf')
    print('Wrote generated/figures/width_sweep.png and .pdf')
