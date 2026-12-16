# frontier8_xwide_anypath_seed1 and frontier8_wide_anypath_sched1024_seed0 are complete

Both planned final training experiments finished and their artifacts are included.
No further training is scheduled for this paper; abandoned tracker ideas remain
historical rather than a new research agenda. Manuscript revisions can continue.

| Experiment | D7 correct / n | D8 correct / n | D9 correct / n |
|---|---|---|---|
| frontier8_xwide_anypath_seed1: width 1024, seed 1 | 1815 / 1835 | 1336 / 1821 (73.4%) | 8 / 1820 |
| frontier8_wide_anypath_sched1024_seed0: width 512, fixed original-1024 schedule | 1729 / 1835 | 38 / 1821 (2.1%) | 0 / 1820 |

The first width-1024 run scored 1538 / 1821 (84.5%) at D8. The second run also
solves most D8 pairs, while varying in accuracy and hardware/resume history.
The schedule replay improves width-512 D8 accuracy above the ordinary runs' zero,
but remains far below the two wider runs and below the paper's 5% wall threshold.
This control does not establish a pure causal width effect: compute and other
optimization differences remain. Two seeds do not estimate a precise success rate.

The frontier8_xwide_anypath_seed1 model also scores 706 / 1792 at D1 on the shared held-out sample; this must
not be hidden by reporting only D8. The supplied draft discusses the single held-out
move involved. The author-supplied [diagnostic output](../analysis/analysis_frontier8_xwide_anypath_seed1/single_move_check_output.txt) is now retained beside the script. Its historical `legal` field measures parsing success, not full group membership; see the diagnostic README for the distinction and the corrected script. See the complete result files and current figures for all distances.

Exact metrics and configs: [completed_width_runs.json](completed_width_runs.json).
Experiment entries: [T076](../experiments/entries/T076.md),
[T081](../experiments/entries/T081.md). Protocol: [FOLLOWUP_EXPERIMENTS.md](FOLLOWUP_EXPERIMENTS.md).
