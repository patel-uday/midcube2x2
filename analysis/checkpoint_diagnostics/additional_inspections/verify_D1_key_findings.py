"""Independent arithmetic check of the additional D1 report, cached scores only."""
from pathlib import Path
import sys,json
import numpy as np
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent))
import checkpoint_diagnostics as cd

def main():
    sample=np.load(P.parent/'confirm_D1_sample.npz');A=sample['A'];B=sample['B'];target=cd.cube2.perms_to_color_ids(A)
    logits=np.load(P.parent/(cd.RUNS[5]+'_confirm_D1_logits.npz'))['logits'];table=cd.table_load();rows=[]
    moved=cd.cube2.MOVES_ARR[cd.cube2.MOVE_NAMES.index('U2')]!=cd.cube2.IDENTITY
    for p,expected in [(2,485),(7,489)]:
        predicted,_,_=cd.legal_dp(logits[:,p]);count=int((cd.cube2.perms_to_color_ids(predicted)==target).all(1).sum());assert count==expected
        wrong=logits[:,p].argmax(-1)!=target;rows.append({'pass':p+1,'MAP_correct_A':count,'wrong_stickers':int(wrong.sum()),'wrong_on_U2_moved_stickers':int(wrong[:,moved].sum()),'UBL_wrong_pairs':int(wrong[:,[0,16,21]].any(1).sum())})
    assert rows[0]['wrong_stickers']==784 and rows[0]['wrong_on_U2_moved_stickers']==782 and rows[0]['UBL_wrong_pairs']==407
    assert rows[1]['wrong_stickers']==576 and rows[1]['UBL_wrong_pairs']==318
    (P/'D1_key_findings_verified.json').write_text(json.dumps({'verified':True,'rows':rows},indent=2));print(rows)

if __name__=='__main__':main()
