"""Verify intervention arithmetic and write a bounded interpretation."""
import json,sys
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent))
import checkpoint_diagnostics as cd

def main():
    for file in P.glob('*.npz'):
        with np.load(file) as arrays:
            for key in arrays.files:
                if arrays[key].dtype.kind in 'fc':assert np.isfinite(arrays[key]).all(),(file,key)
    results=json.loads((P/'causal_pass3_results.json').read_text());sample=np.load(P/'causal_pass3_sample.npz');table=cd.table_load()
    for run,r in results.items():
        assert r['validation']['manual_max_abs_error']==0 and r['validation']['normal_original_mismatches']==0
        z=np.load(P/(run+'_causal_pass3_predictions.npz'))
        for condition,groups in r['conditions'].items():
            pred=z[condition]
            if pred.ndim==2:pred=pred[:,None]
            for g,name in enumerate(r['groups']):
                m=sample['group']==g
                for k,row in enumerate(groups[name]):assert int(cd.score(table,sample['A'][m],sample['B'][m],pred[m,k])['valid'].sum())==row['valid']
    q=np.load(P/'confirm_pass3_sample.npz');assert not np.intersect1d(q['confirm_indices'],sample['confirm_indices']).size
    pred=np.load(P/'confirm_pass3_predictions.npz');target=cd.cube2.perms_to_color_ids(q['A']);confirm=json.loads((P/'confirm_pass3_results.json').read_text());base=(pred['normal'][:,-1]==target).all(1)
    for c,r in confirm['conditions'].items():
        ok=(pred[c]==target[:,None]).all(-1);assert int(ok[:,0].sum())==r['pass3_correct'] and int(ok[:,1].sum())==r['pass8_correct'];assert int((ok[:,1]&~base).sum())==r['rescued_vs_normal_final'];assert int((~ok[:,1]&base).sum())==r['harmed_vs_normal_final']
    cached=np.load(P.parent/(cd.RUNS[5]+'_confirm_D1_logits.npz'))['logits'][q['confirm_indices'],-1].argmax(-1)
    precision={'fp16_cached_correct':int((cached==target).all(1).sum()),'fp32_normal_correct':int(base.sum()),'examples_with_any_precision_argmax_difference':int((cached!=pred['normal'][:,-1]).any(1).sum()),'unique_A_confirmation':int(np.unique(cd.cube2.perm_keys(q['A'])).size)}
    (P/'causal_verification.json').write_text(json.dumps({'verified':True,'precision_comparison':precision},indent=2))
    report='''# Third-pass causal intervention: bounded finding

Inference only, 16 December 2026. No training or original artifact edits.

## Finding in plain language

For the second width-1024 checkpoint, a specific feed-forward update at pass 3
contributes to spoiling the correct answer on the held-out one-move U2 task.
Removing that update substantially preserves the answer. However, the same removal
destroys distance-8 performance on the tested sample. This is a selective tradeoff,
not a repaired model or a complete explanation of the distance frontier.

## Intervention and controls

We screened 19 conditions on 64 U2 pairs, 64 familiar F2 pairs with the SAME start
states, and 64 D8 pairs, for width-1024 seeds 0 and 1 and ordinary width-512 seed 0.
All conditions share the original frozen state after pass 2. Only pass 3 changes;
the unmodified pass markers and shared blocks resume for passes 4 through 8.

The selected intervention zeros the residual update from the FIRST encoder layer's
feed-forward sublayer at pass 3, after that layer's attention update. It does not
zero the whole layer, alter weights, remove all FF layers, or change the pass marker.
The other branch numbering is 0=layer0 attention, 1=layer0 FF, 2=layer1 attention,
3=layer1 FF. Model evaluation is deterministic fp32 on CUDA. The manual encoder
agrees exactly with the native encoder and full-forward baseline on the tested
batches: max absolute hidden difference 0; output argmax mismatches 0 in all three
checkpoints. Dropout is disabled. Random-perturbation controls add one fixed random
direction per branch/batch, scaled per example to the removed update's L2 norm.
This is one random-control realization, not an exhaustive perturbation distribution.

On the screening U2 sample (n=64), seed 1 pass-2 validity is 64/64. Original
pass-3/final validity is 4/64 then 18/64. Removing layer0 FF at pass 3 gives 61/64
at both readouts. Equal-norm random perturbation of that update gives 9/64 then
8/64. Removing layer1 FF gives 2/64 then 0/64. Simply skipping the entire pass
gives 64/64 immediately but only 7/64 finally: preserving an immediate readout
does not guarantee stability under later unmodified iterations.

For seed 1, familiar F2 remains 64/64 at the final pass under the selected removal,
but D8 falls from 40/64 to 0/64. Width-1024 seed 0 is 64/64 on U2 both normally and
after removal; ordinary width-512 seed 0 changes from 64/64 to 62/64. These are
small checkpoint/task controls, not evidence that the operation universally harms
one task and universally benefits another.

## Disjoint-pair confirmation

After selecting layer0 FF removal from the screen, we recorded confirm_pass3_plan.json
and tested 256 OTHER U2 pairs (no screening-index overlap), RNG20261225, from the
existing confirmation pool. This is additional-pair confirmation on the SAME model
and SAME displacement, not a new model seed or independent mechanism replication.

| Condition | Correct after pass 3 | Correct after pass 8 |
|---|---:|---:|
| Original model | 51/256 | 90/256 |
| Remove layer0 FF update at pass 3 | 242/256 | 242/256 |
| Add norm-matched random perturbation there | 40/256 | 61/256 |
| Remove layer1 FF update at pass 3 | 38/256 | 0/256 |

The selected removal rescues 153 original final errors and harms 1 originally
correct pair: net +152/256, from 35.2% to 94.5%. Original pass-2 accuracy is
253/256. These are externally intervened outputs, NOT revised benchmark results.

## What it supports, and what it does not

It is causal evidence that this particular pass-3 update contributes to the
observed easy-displacement failure, conditional on this checkpoint and intervention.
The model's U2 final failure is not explained solely by an inability to produce
the right output earlier. One useful hard-task computation can also disrupt an
easy-task readout under continued recurrence.

The intervention is off-distribution and changes many residual coordinates. It
does not identify particular neurons, features, training examples, an internal
cube algorithm, or why the width-1024 seeds differ. The D8 drop establishes
sensitivity to removal, not what the FF block computes. The result does NOT show
that this block causes the width-512 D8 frontier. The pass marker contributes to
some changes, but the screen does not isolate a unique cause. No universal early
exit or condition-specific deployment policy has been evaluated.

Recommended inclusion: a short sentence after the D1 non-monotonicity result and
a compact appendix table plus the hard-task tradeoff. Keep the original broader
paper centered on the midpoint benchmark and recipe-dependent frontier.

## Reproducibility and plan deviations

causal_pass3_interventions.py, confirm_pass3_feedforward.py, the two sampling/plan
files, per-pair predicted colors, result JSONs and this summarizer are included.
summarize_causal_inspection.py recomputes all screening counts against exact BFS
and all confirmation counts against the required D1 answer A. No new model
inference is needed to verify those counts.

The initial intervention plan mentioned a per-pass distance-head readout; the new
intervention screen saved answer readouts only. Distance-head correctness in the
UNMODIFIED model was already tested by confirm_single_move.py. Do not imply it
was tested under every new intervention. The original plan did not specify fp32;
we used fp32 to avoid fused/manual fp16-rounding confounds. The cached original
fp16 benchmark/diagnostics are kept separate. A later confirmation plan was
written after screening and before confirmation inference; neither is an external
preregistration. Familiar F2 was chosen because R2 is bucket 8, while F2 is train
bucket 0; U2 is held-out bucket 9. Random seeds and sampled indices are saved.

Precision comparison on the 256 confirmation pairs:
'''
    report+='\n```json\n'+json.dumps(precision,indent=2)+'\n```\n'
    (P/'causal_inspection_report.md').write_text(report,encoding='utf-8')
    print(json.dumps(precision))

if __name__=='__main__':main()
