"""Generate report tables, scientific figures and an offline interactive summary."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

O=Path(__file__).resolve().parent
RUNS=['frontier8_anypath_seed0','frontier8_wide_anypath_seed0','frontier8_wide_anypath_seed1','frontier8_wide_anypath_sched1024_seed0','frontier8_xwide_anypath_seed0','frontier8_xwide_anypath_seed1']
LABELS=['256, seed 0','512, seed 0','512, seed 1','512, schedule replay','1024, seed 0','1024, seed 1']

def main():
    data={r:json.loads((O/(r+'_fresh_n512.json')).read_text()) for r in RUNS}
    d1=json.loads((O/'confirm_D1_results.json').read_text());rows=[]
    for r in RUNS:
        for d,v in data[r]['by_distance'].items():rows.append({'run':r,'distance':d,'n':v['n'],'raw_correct':v['raw_valid'],'legal_MAP_correct':v['legal_MAP_valid'],'reversal_correct_confounded':v['reverse_valid']})
    with (O/'fresh_summary.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':220})
    fig,axes=plt.subplots(1,3,figsize=(16,4.7),gridspec_kw={'width_ratios':[1.25,1.1,1.05]})
    y=np.arange(len(RUNS));a=axes[0]
    raw=[100*data[r]['by_distance']['8']['raw_valid']/512 for r in RUNS];rep=[100*data[r]['by_distance']['8']['legal_MAP_valid']/512 for r in RUNS]
    a.barh(y-.17,raw,.32,label='Original output',color='#8b97a7');a.barh(y+.17,rep,.32,label='External legal MAP',color='#2166ac');a.set_yticks(y,LABELS);a.invert_yaxis();a.set_xlim(0,105);a.set_xlabel('Exact D8 midpoints (%)');a.set_title('A. Legality helps some models, not all',loc='left',fontsize=11)
    for yy,x0,x1 in zip(y,raw,rep):
        a.text(x0+.7,yy-.17,f'{x0:.1f}',va='center',fontsize=8);a.text(x1+.7,yy+.17,f'{x1:.1f}',va='center',fontsize=8)
    a.legend(loc='upper right',fontsize=8)
    a=axes[1]
    for r,color,label in [(RUNS[-2],'#2166ac','1024 seed 0'),(RUNS[-1],'#d6604d','1024 seed 1')]:
        tr=data[r]['pass_trajectories']['8'];a.plot(range(1,9),[x['raw_valid']/512*100 for x in tr],'o--',color=color,label=label+' raw',markersize=4);a.plot(range(1,9),[x['MAP_valid']/512*100 for x in tr],'s-',color=color,label=label+' legal MAP',markersize=4)
    a.set(xticks=range(1,9),ylim=(-2,103),xlabel='Recurrent pass',ylabel='Exact D8 midpoints (%)');a.set_title('B. Useful scores precede coherent output',loc='left',fontsize=11);a.legend(fontsize=7.5,loc='upper left')
    a=axes[2];tr=d1[RUNS[-1]]
    a.plot(range(1,9),[x['valid']/512*100 for x in tr],'o-',color='#b2182b',label='1024 seed 1: answer correct')
    a.plot(range(1,9),[x['distance_head_correct']/512*100 for x in tr],'s--',color='#1b7837',label='1024 seed 1: distance correct')
    a.plot(range(1,9),[x['valid']/512*100 for x in d1[RUNS[-2]]],':',color='#777777',label='1024 seed 0: answer correct')
    a.set(xticks=range(1,9),ylim=(-2,104),xlabel='Recurrent pass',ylabel='Held-out U2 D1 pairs (%)');a.set_title('C. Extra passes can destroy a correct answer',loc='left',fontsize=11);a.legend(fontsize=7.5,loc='lower right')
    for a in axes:a.grid(alpha=.15);a.set_axisbelow(True)
    fig.tight_layout(rect=(0,.08,1,1));fig.text(.5,.025,'Exploratory saved-checkpoint analysis; 512 fresh pairs per condition. Legal MAP adds an external cube-constraint optimizer. Original paper results are unchanged.',ha='center',fontsize=9)
    fig.savefig(O/'summary_figure.png');fig.savefig(O/'summary_figure.pdf');plt.close(fig)
    payload={'runs':RUNS,'labels':LABELS,'results':data,'d1':d1}
    template='''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>
body{margin:0;font-family:var(--font-sans,Arial,sans-serif);color:var(--foreground,#202633)}p{line-height:1.5}section{margin:0 0 24px}h3{font-size:16px;margin:12px 0}select{font:inherit;padding:5px;background:var(--card,#fff);color:inherit;border:1px solid var(--border,#bbb);border-radius:var(--radius,5px)}svg{width:100%;height:290px;overflow:visible}svg text{fill:var(--foreground,#202633);font-size:12px}small{color:var(--muted-foreground,#647080);line-height:1.5;display:block}.legend{font-size:13px;display:flex;gap:16px;flex-wrap:wrap}.dot{display:inline-block;width:10px;height:10px;margin-right:5px;border-radius:2px}.raw{background:var(--chart-2,#8b97a7)}.map{background:var(--chart-1,#2166ac)}button{font:inherit;padding:5px 10px;background:var(--secondary,#eee);color:inherit;border:1px solid var(--border,#bbb);border-radius:5px;margin-right:6px;cursor:pointer}button[aria-pressed=true]{outline:2px solid var(--primary,#2166ac)}
</style></head><body>
<section><h3>Original predictions and an external legality decoder</h3><label>Distance <select id="distance"><option>8</option><option>7</option><option>9</option></select></label><div class="legend"><span><i class="dot raw"></i>Original output</span><span><i class="dot map"></i>External legal MAP</span></div><svg id="bars" viewBox="0 0 720 290" role="img" aria-label="Correct midpoint rates by checkpoint"></svg><small>512 fresh held-out-displacement pairs per distance. The decoder uses sticker scores and cube legality, never the endpoints or midpoint answer. Its performance is a diagnostic, not the original search-free benchmark.</small></section>
<section><h3>What happens across recurrent passes?</h3><div><button id="mode8" aria-pressed="true">Distance 8, width 1024 seed 0</button><button id="mode1" aria-pressed="false">Held-out U2, width 1024 seed 1</button></div><svg id="lines" viewBox="0 0 720 290" role="img" aria-label="Per-pass accuracy"></svg><small id="explain"></small></section>
<script>const D=PAYLOAD;const ns='http://www.w3.org/2000/svg';function el(tag,a,text){let n=document.createElementNS(ns,tag);for(let k in a)n.setAttribute(k,a[k]);if(text!==undefined)n.textContent=text;return n}function add(s,tag,a,text){s.appendChild(el(tag,a,text))}function bars(){let s=document.getElementById('bars');s.replaceChildren();let d=document.getElementById('distance').value;const x0=190,w=460;for(let t=0;t<=100;t+=20){let x=x0+w*t/100;add(s,'line',{x1:x,x2:x,y1:12,y2:247,stroke:'var(--border,#ddd)'});add(s,'text',{x,y:270,'text-anchor':'middle'},t+'%')}D.runs.forEach((r,i)=>{let v=D.results[r].by_distance[d],y=28+i*37;add(s,'text',{x:180,y:y+6,'text-anchor':'end'},D.labels[i]);[['raw_valid','var(--chart-2,#8b97a7)',-8],['legal_MAP_valid','var(--chart-1,#2166ac)',7]].forEach(([k,col,dy])=>{let pct=v[k]/v.n*100;add(s,'rect',{x:x0,y:y+dy,width:w*pct/100,height:12,fill:col});add(s,'text',{x:x0+w*pct/100+5,y:y+dy+10},v[k]+'/'+v.n)})})}let mode=8;function line(){let s=document.getElementById('lines');s.replaceChildren();let vals,labels;if(mode===8){let a=D.results[D.runs[4]].pass_trajectories['8'];vals=[a.map(x=>x.raw_valid),a.map(x=>x.MAP_valid)];labels=['Original output','External legal MAP'];document.getElementById('explain').textContent='At pass 4: 146/512 original outputs are correct; legality-constrained decoding recovers 395/512. Passes 1–3 have different supervised targets, so their final-midpoint scores should not be read as failed intermediate steps.'}else{let a=D.d1[D.runs[5]];vals=[a.map(x=>x.valid),a.map(x=>x.distance_head_correct)];labels=['Answer correct','Distance head correct'];document.getElementById('explain').textContent='A separate fresh sample: 508/512 correct after pass 2, falling to 182/512 after pass 8, while the distance head reads D=1 correctly for all 512 pairs from pass 2. This is a diagnostic of one checkpoint and held-out move, not a validated early-exit policy.'}let X=i=>60+i*85,Y=v=>235-v/512*205;for(let t=0;t<=100;t+=25){let y=235-t/100*205;add(s,'line',{x1:60,x2:655,y1:y,y2:y,stroke:'var(--border,#ddd)'});add(s,'text',{x:50,y:y+4,'text-anchor':'end'},t+'%')}for(let i=0;i<8;i++)add(s,'text',{x:X(i),y:256,'text-anchor':'middle'},i+1);add(s,'text',{x:360,y:283,'text-anchor':'middle'},'Recurrent pass');vals.forEach((a,k)=>{let col=k?'var(--chart-1,#2166ac)':'var(--chart-2,#8b97a7)';add(s,'polyline',{points:a.map((v,i)=>X(i)+','+Y(v)).join(' '),fill:'none',stroke:col,'stroke-width':3});a.forEach((v,i)=>add(s,'circle',{cx:X(i),cy:Y(v),r:4,fill:col}));add(s,'text',{x:75+k*255,y:15,style:'fill:'+col},labels[k])});document.getElementById('mode8').setAttribute('aria-pressed',mode===8);document.getElementById('mode1').setAttribute('aria-pressed',mode===1)}document.getElementById('distance').onchange=bars;document.getElementById('mode8').onclick=()=>{mode=8;line()};document.getElementById('mode1').onclick=()=>{mode=1;line()};bars();line();</script></body></html>'''
    (O/'interactive_summary.html').write_text(template.replace('PAYLOAD',json.dumps(payload)),encoding='utf-8')
    print('Saved summary CSV, PNG, PDF and interactive HTML.')

if __name__=='__main__':main()
