"""Verify review follow-up from saved predicted colors, without model inference."""
from pathlib import Path
import sys,json
import numpy as np
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent))
import checkpoint_diagnostics as cd
from inspect_review_confounds import summary
def main():
    table=cd.table_load();z=np.load(P/'low_distance_sample.npz');A=z['A'];B=z['B'];D=z['D'];assert np.array_equal(table.pair_distance(A,B),D)
    assert (cd.md.bucket_of_keys(cd.cube2.perm_keys(cd.cube2.relative(A,B)))==9).all()
    rows=json.loads((P/'low_distance_results.json').read_text());hashes={}
    for run,r in rows.items():
        p=np.load(P/(run+'_low_distance_predictions.npz'))
        for d,v in r.items():
            m=D==int(d);assert m.sum()==128
            for c,stages in v.items():
                for k,expected in enumerate(stages):assert summary(table,A[m],B[m],p[c][m,k])==expected
                assert stages[-1]['copy_A']==0
        hashes[run]=json.loads((cd.OUT/(run+'_fresh_n512.json')).read_text())['checkpoint_sha256']
    geometry=json.loads((P/'rescued_output_geometry.json').read_text())
    for run,r in geometry.items():
        assert len(r['rescued_pairs'])==r['MAP_rescues']==sum(r['MAP_rescued_raw_to_selected_correct_MAP_corner_changes_histogram'])
    r=geometry['frontier8_wide_anypath_sched1024_seed0'];assert (r['Hamming_valid'],r['Hamming_and_MAP_valid'],r['MAP_rescues_also_Hamming_valid'])==(40,38,28)
    result={'verified':True,'new_training':False,'new_neural_inference_for_verification':False,'models_sha256':hashes,'RNG':20261227,'D2_D3_D4_distinct_displacements':{str(d):int(np.unique(cd.cube2.perm_keys(cd.cube2.relative(A[D==d],B[D==d]))).size) for d in [2,3,4]},'all_low_distance_rows_recomputed':True,'rescued_pair_histograms_verified':True}
    (P/'review_verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
