"""Correctly score supervised intermediate depths and independent error flags.
Uses cached logits only. No checkpoint inference or training.
"""
import json
import numpy as np
import checkpoint_diagnostics as cd

def corner_flags(c):
    b=len(c);prop=np.zeros((b,8),bool);phys=prop.copy();piece=np.full((b,8),-1)
    for si in range(8):
        triple=c[:,cd.SLOTS[si]]
        for pi in range(8):
            phys[:,si]|=(np.sort(triple,1)==np.sort(cd.PLACE_COL[si,pi,0])).all(1)
            for k in range(3):
                hit=(triple==cd.PLACE_COL[si,pi,k]).all(1);prop[hit,si]=True;piece[hit,si]=pi
    repeated=np.stack([(piece==pi).sum(1)>1 for pi in range(8)],1).any(1)
    flags={'any_nonphysical_corner':~phys.all(1),'any_reflected_corner':(phys&~prop).any(1),'repeated_identity_among_recognized_proper_corners':repeated}
    return prop,phys,flags

def main():
    t=cd.table_load();sample=dict(np.load(cd.OUT/'fresh_n512.npz'));result={}
    free=sorted(set(range(24))-set(cd.cube2.DBL_SLOT));rng=np.random.default_rng(20261223)
    u=np.tile(cd.cube2.SOLVED_COLOR_IDS,(20000,1));u[:,free]=rng.integers(0,6,size=(len(u),21));up,uph,_=corner_flags(u)
    uniform={'n_monte_carlo':len(u),'proper_movable_corner_probability_exact':24/216,'physical_movable_corner_probability_exact':48/216,'proper_movable_corner_fraction_monte_carlo':float(up[:,cd.FREE].mean()),'physical_movable_corner_fraction_monte_carlo':float(uph[:,cd.FREE].mean()),'free_sticker_max_entropy_nats':float(np.log(6)),'all24_entropy_if_DBL_fixed_and_other_stickers_uniform':float(21/24*np.log(6)),'log_probability_legal_under_fixed_DBL_uniform_free_stickers':float(np.log(cd.cube2.GROUP_ORDER)-21*np.log(6))}
    (cd.OUT/'uniform_baselines.json').write_text(json.dumps(uniform,indent=2),encoding='utf-8')
    for run in cd.RUNS:
        q=np.load(cd.OUT/(run+'_fresh_n512.npz'));lg=q['logits'];raw=lg[:,-1].argmax(-1).astype(np.uint8);A,B=sample['A'],sample['B'];pr=cd.score(t,A,B,raw)
        mp,_,mass=cd.legal_dp(lg[:,-1]);mc=cd.cube2.perms_to_color_ids(mp);ps=cd.score(t,A,B,mc)
        lp=lg[:,-1].astype(float);lp-=np.logaddexp.reduce(lp,-1,keepdims=True);pp=np.exp(lp);ent=-(pp*lp).sum(-1)[:,free].mean(1)
        prop,phys,flags=corner_flags(raw);ca=cd.cube2.perms_to_color_ids(A);cb=cd.cube2.perms_to_color_ids(B)
        matchesA=np.stack([(raw[:,cd.SLOTS[si]]==ca[:,cd.SLOTS[si]]).all(1) for si in cd.FREE],1)
        matchesB=np.stack([(raw[:,cd.SLOTS[si]]==cb[:,cd.SLOTS[si]]).all(1) for si in cd.FREE],1)
        r={}
        for D in [7,8,9]:
            ix=sample['D']==D;n=int(ix.sum());pf=prop[ix][:,cd.FREE];row={'n':n,'independent_flags':{k:int(v[ix].sum()) for k,v in flags.items()},'mean_proper_movable_corner_fraction':float(pf.mean()),'mean_physical_movable_corner_fraction':float(phys[ix][:,cd.FREE].mean()),'proper_corner_copy_A_fraction':float((matchesA[ix]&pf).sum()/pf.sum()) if pf.any() else None,'proper_corner_copy_B_fraction':float((matchesB[ix]&pf).sum()/pf.sum()) if pf.any() else None,'proper_corner_copy_either_input_fraction':float(((matchesA[ix]|matchesB[ix])&pf).sum()/pf.sum()) if pf.any() else None,'free_sticker_entropy_mean_nats':float(ent[ix].mean()),'groups':{}}
            for label,m in [('raw_valid',ix&pr['valid']),('MAP_rescued',ix&~pr['valid']&ps['valid']),('MAP_failed',ix&~ps['valid'])]:
                row['groups'][label]={'n':int(m.sum()),'mean_free_entropy':float(ent[m].mean()) if m.any() else None,'median_log_Plegal':float(np.median(mass[m])) if m.any() else None,'mean_MAP_slack':float((ps['dA'][m]+ps['dB'][m]-D).mean()) if m.any() else None}
            trajectory=[];previous=None;lost=np.zeros(n,bool)
            for k in range(8):
                logits=lg[ix,k];rawk=cd.score(t,A[ix],B[ix],logits.argmax(-1).astype(np.uint8));p,_,lm=cd.legal_dp(logits);maps=cd.score(t,A[ix],B[ix],cd.cube2.perms_to_color_ids(p));depth=min(k+1,D//2)
                onpath_raw=rawk['legal']&(rawk['dA']+rawk['dB']==D);onpath_map=maps['legal']&(maps['dA']+maps['dB']==D)
                trackraw=onpath_raw&(rawk['dA']==depth);trackmap=onpath_map&(maps['dA']==depth)
                if previous is not None:lost|=previous&~trackmap
                previous=trackmap
                trajectory.append({'pass':k+1,'trained_depth_from_A':depth,'raw_legal':int(rawk['legal'].sum()),'raw_on_geodesic':int(onpath_raw.sum()),'raw_at_trained_depth':int(trackraw.sum()),'raw_final_midpoint':int(rawk['valid'].sum()),'MAP_on_geodesic':int(onpath_map.sum()),'MAP_at_trained_depth':int(trackmap.sum()),'MAP_final_midpoint':int(maps['valid'].sum()),'median_log_Plegal':float(np.median(lm))})
            row['supervised_depth_trajectory']=trajectory;row['pairs_losing_MAP_ontrack_at_a_later_pass']=int(lost.sum());r[D]=row
        result[run]=r;(cd.OUT/'extended_cached_results.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print('EXTENDED',run,'D8 depth-track',[(v['pass'],v['raw_at_trained_depth'],v['MAP_at_trained_depth']) for v in r[8]['supervised_depth_trajectory']],flush=True)

if __name__=='__main__':main()
