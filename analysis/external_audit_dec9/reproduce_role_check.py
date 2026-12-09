from pathlib import Path
import json,sys,numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code/cube2mid_v11'))
import cube2,midpoint_data as md
z=np.load('generated/external_audit/distance_table.npz'); t=cube2.DistanceTable.__new__(cube2.DistanceTable)
t.perms=z['perms']; t.keys=z['keys']; t.dist=z['dist']; t.counts=np.bincount(t.dist).tolist(); t.by_distance=[np.flatnonzero(t.dist==d) for d in range(12)]
s=md.PairSampler(t); rng=np.random.default_rng(9001)
tot=0; c8=0; c9=0; inp8=0; g9=0
for i in range(10):
    b=s.sample(1024,'train',rng,dist_mode='mix',min_d=0,max_d=11)
    cb=md.bucket_of_keys(cube2.perm_keys(b['C'])); ab=md.bucket_of_keys(cube2.perm_keys(b['A'])); gb=md.bucket_of_keys(cube2.perm_keys(cube2.relative(b['A'],b['B'])))
    tot+=len(cb); c8+=int((cb==8).sum()); c9+=int((cb==9).sum()); inp8+=int((ab==8).sum()); g9+=int((gb==9).sum())
out=dict(training_pairs=tot,training_targets_in_heldout_input_state_bucket_8=c8,training_targets_in_bucket_9=c9,training_A_in_bucket8=inp8,training_input_displacement_in_bucket9=g9)
Path('generated/external_audit/heldout_role_check.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out,indent=2),flush=True)
