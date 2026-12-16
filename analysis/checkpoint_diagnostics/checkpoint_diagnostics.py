"""Exploratory saved-checkpoint diagnostics. No training; original artifacts untouched.

The legal decoder is external postprocessing, not the original search-free model.
It maximizes sticker likelihood subject only to physical cube legality, never
using A, B, distance or midpoint validity in its objective.
"""
from pathlib import Path
import argparse,gc,hashlib,itertools,json,sys,time,os
import numpy as np
import torch

W=Path(__file__).resolve().parents[2]
R=Path(os.environ.get('MIDCUBE_REPO',str(W)))
sys.path.insert(0,str(R/'code/cube2mid_v12'))
import cube2,midpoint_data as md,midpoint_model as mm
OUT=Path(__file__).resolve().parent
CK=Path(os.environ.get('MIDCUBE_CHECKPOINT_DIR',str(W/'checkpoints')))
TABLE_PATH=Path(os.environ.get('MIDCUBE_TABLE',str(W/'data/cube_table.npz')))
SHARED_PATH=Path(os.environ.get('MIDCUBE_SHARED_EVAL',str(W/'data/shared_eval.npz')))
RUNS=['frontier8_anypath_seed0','frontier8_wide_anypath_seed0','frontier8_wide_anypath_seed1','frontier8_wide_anypath_sched1024_seed0','frontier8_xwide_anypath_seed0','frontier8_xwide_anypath_seed1']

def atomic_npz(path,**payload):
    path=Path(path);temp=path.with_name('.'+path.stem+'.partial.npz')
    np.savez_compressed(temp,**payload);os.replace(temp,path)

def table_load():
    z=np.load(TABLE_PATH)
    t=cube2.DistanceTable.__new__(cube2.DistanceTable)
    t.perms=z['perms'];t.keys=z['keys'];t.dist=z['dist'];t.counts=np.bincount(t.dist).tolist()
    assert t.counts==cube2.KNOWN_HTM_COUNTS
    t.by_distance=[np.flatnonzero(t.dist==d) for d in range(12)]
    return t

def layout():
    slots=[]
    for s in cube2.CORNER_SLOTS:
        s=list(s);s=[next(i for i in s if abs(cube2.STICKER_NRM[i,1])==1)]+[i for i in s if cube2.STICKER_NRM[i,1]==0]
        if np.linalg.det(cube2.STICKER_NRM[s])<0:s[1],s[2]=s[2],s[1]
        slots.append(s)
    slots=np.array(slots);fixed=next(i for i,s in enumerate(slots) if set(s)==set(cube2.DBL_SLOT));free=[i for i in range(8) if i!=fixed]
    place=np.empty((8,8,3,3),np.uint8)
    for si,s in enumerate(slots):
        for pi,p in enumerate(slots):
            rots=[r[s] for r in cube2.WHOLE_ROTATIONS if set(r[s])==set(p) and r[s][0]==p[0]]
            assert len(rots)==1
            for k in range(3):place[si,pi,k]=np.roll(rots[0],k)
    return slots,fixed,free,place

SLOTS,FIXED,FREE,PLACE=layout()
PLACE_COL=cube2.SOLVED_COLOR_IDS[PLACE]

def legal_dp(logits,need_mass=True,twist_constrained=True):
    """Exact max-product and optional sum-product over 7! * 3**6 states."""
    lp=logits.astype(np.float64)
    lp=lp-np.logaddexp.reduce(lp,axis=-1,keepdims=True)
    b=len(lp);local=np.zeros((b,7,7,3))
    for j,si in enumerate(FREE):
        for q,pi in enumerate(FREE):
            for ori in range(3):
                local[:,j,q,ori]=sum(lp[:,pos,col] for pos,col in zip(SLOTS[si],PLACE_COL[si,pi,ori]))
    fixed_score=sum(lp[:,pos,cube2.SOLVED_COLOR_IDS[pos]] for pos in SLOTS[FIXED])
    val=np.full((b,128,3),-np.inf);val[:,0,0]=0
    mass=val.copy() if need_mass else None
    back=np.zeros((b,128,3),np.int16)
    for mask in range(1,128):
        j=mask.bit_count()-1;pcs=[q for q in range(7) if mask>>q&1]
        cand=[];sm=[]
        for q in pcs:
            prev=mask^(1<<q)
            for ori in range(3):
                ix=(np.arange(3)-ori)%3
                cand.append(val[:,prev,ix]+local[:,j,q,ori,None])
                if need_mass:sm.append(mass[:,prev,ix]+local[:,j,q,ori,None])
        stack=np.stack(cand,axis=-1);val[:,mask]=stack.max(-1);choice=stack.argmax(-1)
        codes=np.array([q*3+ori for q in pcs for ori in range(3)])
        back[:,mask]=codes[choice]
        if need_mass:mass[:,mask]=np.logaddexp.reduce(np.stack(sm,axis=-1),axis=-1)
    end_tw=np.zeros(b,dtype=int) if twist_constrained else val[:,127].argmax(1)
    rows=np.arange(b);best_score=val[rows,127,end_tw]+fixed_score
    logmass=(mass[:,127,0] if twist_constrained else np.logaddexp.reduce(mass[:,127],axis=1)) if need_mass else None
    p=np.tile(cube2.IDENTITY,(b,1));masks=np.full(b,127);tw=end_tw.copy()
    for j in range(6,-1,-1):
        code=back[rows,masks,tw];q=code//3;ori=code%3
        p[:,SLOTS[FREE[j]]]=PLACE[FREE[j],np.array(FREE)[q],ori]
        masks^=1<<q;tw=(tw-ori)%3
    return p,best_score,(logmass+fixed_score if need_mass else None)

def legality_categories(colors,t):
    # Ordered precedence yields disjoint classes, not exclusive physical causes.
    # Independent flags/free-sticker statistics are in extended_cached_analysis.py.
    n=len(colors);proper=np.zeros((n,8),bool);piece=np.full((n,8),-1);ori=np.full((n,8),-1);physical=np.zeros((n,8),bool)
    for si in range(8):
        triples=colors[:,SLOTS[si]]
        for pi in range(8):
            physical[:,si]|=(np.sort(triples,axis=1)==np.sort(PLACE_COL[si,pi,0])).all(1)
            for k in range(3):
                hit=(triples==PLACE_COL[si,pi,k]).all(1);proper[hit,si]=True;piece[hit,si]=pi;ori[hit,si]=k
    fixed=(colors[:,SLOTS[FIXED]]==cube2.SOLVED_COLOR_IDS[SLOTS[FIXED]]).all(1)
    distinct=(np.sort(piece,axis=1)==np.arange(8)).all(1)
    twist=np.mod(ori.sum(1),3)==0
    flags=[~fixed,~physical.all(1),~proper.all(1),~distinct,~twist]
    labels=['fixed_corner_wrong','nonphysical_corner','reflected_corner','repeated_or_missing_corner','twist_constraint','legal']
    category=np.full(n,5)
    for k in range(4,-1,-1):category[flags[k]]=k
    p,parsed=mm.colors_to_perms(colors);actual=parsed & (t.index_of(p)>=0)
    assert np.array_equal(category==5,actual),'Corner decomposition disagrees with exact group membership'
    return category,labels,proper.mean(1),physical.mean(1)

def score(t,A,B,C):
    p,parsed=mm.colors_to_perms(C);v=cube2.verify_midpoints(t,A,B,p)
    legal=parsed&v['legal'];valid=legal&v['true_midpoint']
    return {'legal':legal,'valid':valid,'dA':np.where(legal,v['dAC'],-1),'dB':np.where(legal,v['dCB'],-1)}

def verify_decoder(t):
    rng=np.random.default_rng(9217)
    ix=rng.integers(len(t.perms),size=20);colors=cube2.perms_to_color_ids(t.perms[ix]);logits=np.full((20,24,6),-7.)
    np.put_along_axis(logits,colors[...,None],7.,axis=-1)
    p,_,_=legal_dp(logits);assert np.array_equal(p,t.perms[ix])
    logits=rng.normal(size=(1,24,6));p,best,mass=legal_dp(logits)
    lp=logits[0]-np.logaddexp.reduce(logits[0],axis=-1,keepdims=True)
    vmax=-np.inf;lse=-np.inf;winner=None
    for lo in range(0,len(t.perms),8192):
        c=cube2.perms_to_color_ids(t.perms[lo:lo+8192]);s=lp[np.arange(24)[None],c].sum(1)
        if float(s.max())>vmax:vmax=float(s.max());winner=t.perms[lo+int(s.argmax())].copy()
        lse=np.logaddexp(lse,np.logaddexp.reduce(s))
    assert abs(vmax-best[0])<1e-8,(vmax,best)
    assert abs(lse-mass[0])<1e-8,(lse,mass)
    assert np.array_equal(p[0],winner),'Backtracked permutation differs from exhaustive unique Gaussian argmax'
    legality_categories(colors,t)
    test=np.tile(cube2.SOLVED_COLOR_IDS,(6,1));si=FREE[0];pi=FREE[1]
    test[0,SLOTS[FIXED][0]]=(test[0,SLOTS[FIXED][0]]+1)%6
    test[1,SLOTS[si]]=0
    test[2,SLOTS[si]]=test[2,SLOTS[si]][[0,2,1]]
    test[3,SLOTS[si]]=PLACE_COL[si,pi,0]
    test[4,SLOTS[si]]=PLACE_COL[si,si,1]
    cat,_,_,_=legality_categories(test,t);assert np.array_equal(cat,np.arange(6)),cat
    res={'known_state_recovery':20,'max_product_matches_exhaustive_3674160':True,'sum_product_matches_exhaustive_3674160':True,'backtracked_state_matches_exhaustive_argmax':True,'illegal_category_cases':6,'objective_uses_A_B_distance_or_target':False}
    (OUT/'decoder_validation.json').write_text(json.dumps(res,indent=2));print('Decoder validation passed',flush=True)

@torch.inference_mode()
def inference(model,A,B,device,bs=8):
    outs=[];dist=[];start=time.time()
    for lo in range(0,len(A),bs):
        x=torch.from_numpy(mm.encode_inputs(cube2.perms_to_color_ids(A[lo:lo+bs]),cube2.perms_to_color_ids(B[lo:lo+bs]))).to(device)
        with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
            lg,dl=model(x,all_loops=True)
        outs.append(torch.stack(lg,dim=1).float().cpu().numpy());dist.append(dl.float().cpu().numpy())
        if lo and lo%(bs*16)==0:print('  inference',lo,'/',len(A),'seconds',round(time.time()-start,1),flush=True)
    return np.concatenate(outs),np.concatenate(dist)

def summarize(t,data,lg,rev):
    A,B,D=data['A'],data['B'],data['D'];last=lg[:,-1];raw=last.argmax(-1).astype(np.uint8)
    raw_s=score(t,A,B,raw);p,lp,lmass=legal_dp(last);assert (t.index_of(p)>=0).all()
    repaired=cube2.perms_to_color_ids(p);fixed_s=score(t,A,B,repaired)
    r=score(t,B,A,rev[:,-1].argmax(-1).astype(np.uint8));cats,labels,local,physical=legality_categories(raw,t)
    probability=torch.softmax(torch.from_numpy(last).float(),-1).numpy();entropy=-(probability*np.log(probability+1e-30)).sum(-1).mean(1)
    out={}
    for d in np.unique(D):
        m=D==d;n=int(m.sum());ls=lmass[m]
        out[int(d)]={'n':n,'raw_valid':int(raw_s['valid'][m].sum()),'raw_legal':int(raw_s['legal'][m].sum()),'legal_MAP_valid':int(fixed_s['valid'][m].sum()),'MAP_rescues':int((~raw_s['valid']&fixed_s['valid']&m).sum()),'MAP_harms':int((raw_s['valid']&~fixed_s['valid']&m).sum()),'reverse_valid':int(r['valid'][m].sum()),'both_directions_valid':int((raw_s['valid']&r['valid']&m).sum()),'forward_only_valid':int((raw_s['valid']&~r['valid']&m).sum()),'reverse_only_valid':int((~raw_s['valid']&r['valid']&m).sum()),'raw_failure_categories':{label:int((cats[m]==i).sum()) for i,label in enumerate(labels)},'mean_proper_corner_fraction':float(local[m].mean()),'mean_physical_corner_fraction':float(physical[m].mean()),'mean_sticker_entropy_nats':float(entropy[m].mean()),'median_log_probability_legal':float(np.median(ls)),'mean_probability_legal':float(np.exp(ls).mean()),'MAP_depth_from_A_histogram':np.bincount(fixed_s['dA'][m],minlength=12).tolist(),'MAP_geodesic_slack_mean':float((fixed_s['dA'][m]+fixed_s['dB'][m]-D[m]).mean()),'mean_stickers_changed_by_MAP':float((raw[m]!=repaired[m]).sum(1).mean())}
        # A legal raw maximum is optimal, but equal-score ties can select another
        # legal state. Record harms rather than assuming a tie cannot occur.
    # Recoverability at intermediate passes is a diagnostic with external decoding.
    trajectories={}
    for d in [7,8,9]:
        m=D==d
        if not m.any():continue
        traj=[]
        for j in range(lg.shape[1]):
            rawj=score(t,A[m],B[m],lg[m,j].argmax(-1).astype(np.uint8));pj,_,_=legal_dp(lg[m,j],need_mass=False);sj=score(t,A[m],B[m],cube2.perms_to_color_ids(pj))
            traj.append({'pass':j+1,'raw_valid':int(rawj['valid'].sum()),'MAP_valid':int(sj['valid'].sum()),'n':int(m.sum())})
        trajectories[d]=traj
    return {'by_distance':out,'pass_trajectories':trajectories}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--n',type=int,default=128);ap.add_argument('--runs',nargs='*',default=RUNS);ap.add_argument('--validate-only',action='store_true');ap.add_argument('--fresh',action='store_true');ap.add_argument('--distances',nargs='+',type=int,default=[6,7,8,9,10]);args=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(20261216);t=table_load()
    if args.validate_only:verify_decoder(t);return
    assert (OUT/'decoder_validation.json').exists(),'Validate the decoder first.'
    rng=np.random.default_rng(20261217 if args.fresh else 20261216)
    if args.fresh:
        sampler=md.PairSampler(t);chunks=[sampler.sample(args.n,'test_heldout_G',rng,dist_mode='uniform',min_d=d,max_d=d) for d in args.distances]
        data={k:np.concatenate([c[k] for c in chunks]) for k in ['A','B','C','D']};idx=np.arange(len(data['D']));del sampler,chunks;gc.collect()
    else:
        z=np.load(SHARED_PATH);idx=np.concatenate([rng.choice(np.flatnonzero(z['D']==d),size=args.n,replace=False) for d in args.distances]);data={k:z[k][idx] for k in ['A','B','C','D']}
    assert (md.bucket_of_keys(cube2.perm_keys(cube2.relative(data['A'],data['B'])))==9).all()
    label='fresh' if args.fresh else 'shared_subset'
    np.savez(OUT/f'{label}_n{args.n}.npz',**data,source_indices=idx)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for run in args.runs:
        path=CK/(run+'_best.pt');stem=OUT/(run+('_fresh' if args.fresh else '')+f'_n{args.n}');cache=stem.with_suffix('.npz');result=stem.with_suffix('.json')
        if cache.exists():q=np.load(cache);lg,rev=q['logits'],q['reverse_logits'];step=int(q['step']);sha=str(q['checkpoint_sha256'])
        else:
            print('Loading',run,flush=True)
            with path.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
            ck=torch.load(path,map_location='cpu',weights_only=False);cfg=ck['model_cfg'];step=ck['step'];mm.set_out_init(ck['train_cfg'].get('out_init','A'));cube2.WAYPOINT_K=0;cube2.MID_ROUND='floor'
            model=mm.MidpointTransformer(mm.ModelConfig(**cfg));model.load_state_dict(ck['model']);del ck;gc.collect();model=model.to(device).eval()
            start=time.time();lg,dl=inference(model,data['A'],data['B'],device);rev,rd=inference(model,data['B'],data['A'],device)
            atomic_npz(cache,logits=lg,reverse_logits=rev,distance_logits=dl,reverse_distance_logits=rd,step=step,checkpoint_sha256=sha)
            print('Cached forward/reverse',run,'seconds',round(time.time()-start,1),flush=True);del model;gc.collect();torch.cuda.empty_cache()
        report=summarize(t,data,lg,rev);report.update({'run':run,'checkpoint_sha256':sha,'step':step,'n_per_distance':args.n,'sample':'fresh heldout-G sample; RNG 20261217' if args.fresh else 'fixed subset of existing held-out-G main evaluation; RNG 20261216','precision':'fp16 model evaluation, float64 structured decoder','exploratory':True,'new_training':False,'decoder_uses_truth':False})
        result.write_text(json.dumps(report,indent=2),encoding='utf-8')
        print('RESULT',run,json.dumps({d:{k:v[k] for k in ['n','raw_valid','legal_MAP_valid','reverse_valid']} for d,v in report['by_distance'].items()}),flush=True)
        del lg,rev;gc.collect()

if __name__=='__main__':main()
