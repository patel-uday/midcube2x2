# Experiment and research-activity index

This is a navigation map derived from the author's experiment tracker, not a new list of work to perform. **frontier8_xwide_anypath_seed1 and frontier8_wide_anypath_sched1024_seed0 are complete and their artifacts are included. No training follow-ups remain for this paper.** Other unchecked ideas are historical, abandoned, superseded or not pursued. No training is launched by this index.

The supplied tracker has 85 rows: 68 checked and 17 unchecked. frontier8_xwide_anypath_seed1/frontier8_wide_anypath_sched1024_seed0 were completed after that tracker snapshot, giving 70 activities with confirmed completion while preserving the original checkbox values. These include training, analyses, literature checks and manuscript work, not 70 independently trained models. Historical notes are not necessarily current scientific conclusions.

- [Completed entries only](COMPLETED.md)
- [Completed final experiments: frontier8_xwide_anypath_seed1 and frontier8_wide_anypath_sched1024_seed0](FOLLOWUPS.md)
- [Not pursued / superseded history](NOT_PURSUED.md)
- [Artifact gaps and private-note exclusions](ARTIFACT_GAPS.md)
- [Code-version history](../code/README.md)
- [Machine-readable catalog](catalog.json)

Open an entry to see its question, original tracker ID/status, code or notebook, exact available files, model downloads, and any limitations. Files are linked, not shuffled into duplicate experiment folders; historical run IDs remain stable.

## Baselines and early training

| ID | Experiment / activity | Status | Evidence |
|---|---|---|---|
| [T001](entries/T001.md) | Run 1: direct Transformer baseline | completed | Linked files |
| [T002](entries/T002.md) | Run 2: looped + step supervision + gated curriculum | completed | Linked files |
| [T004](entries/T004.md) | Distance-only prediction | completed | Linked files |
| [T006](entries/T006.md) | Distance-7 memorisation (K = 1k / 10k / 100k / all) | completed | Linked files |
| [T007](entries/T007.md) | Long focused distance-7 run (20k steps) | completed | Linked files |
| [T012](entries/T012.md) | Run 3a: 8 passes + patient curriculum (~1.6M) | completed | Linked files |
| [T014](entries/T014.md) | long_d8: focused distance-8 run from run 3a | completed | Linked files |
| [T016](entries/T016.md) | Run 3c: 5 passes + patient curriculum (ablation) | completed | Linked files |
| [T017](entries/T017.md) | Repeat seed of run 3a (seed 1) | completed | Linked files |

## Analysis and diagnostics

| ID | Experiment / activity | Status | Evidence |
|---|---|---|---|
| [T003](entries/T003.md) | Sticker-error analysis (60 pairs/distance) | completed | Linked files |
| [T008](entries/T008.md) | Legal-output projection | completed | Linked files |
| [T009](entries/T009.md) | Probing hidden states | completed | Linked files |
| [T010](entries/T010.md) | Sticker-error analysis, larger sample | completed | Linked files |
| [T011](entries/T011.md) | Speed test of run 3 configurations | completed | Linked files; scope notes |
| [T013](entries/T013.md) | Probe of run 3a, pass by pass | completed | Linked files |
| [T020](entries/T020.md) | Per-pass output analysis of run 3a and long_d8 | completed | Linked files |
| [T027](entries/T027.md) | Distance-table structure analysis + failure correlation | completed | Linked files; scope notes |
| [T032](entries/T032.md) | Per-pass outputs + probe of seed 1 | completed | Linked files |
| [T035](entries/T035.md) | Per-pass outputs, probe and path-structure split of run 3c | completed | Linked files |
| [T036](entries/T036.md) | Per-pass outputs, probe and path-structure split of the any-path run | completed | Linked files |
| [T037](entries/T037.md) | Per-pass outputs, probe and path-structure split of the no-step-supervision run | completed | Linked files |
| [T038](entries/T038.md) | Probe and path-structure split of the any-path repeat seed | completed | Linked files; scope notes |
| [T039](entries/T039.md) | Probe of the small any-path model | completed | Linked files |
| [T042](entries/T042.md) | Is distance a sum of pairwise pieces? (decomposability test) | completed | Linked files; scope notes |
| [T048](entries/T048.md) | Causal test of the distance representation (activation patching) | completed | Linked files |
| [T049](entries/T049.md) | How many dimensions does distance take? (representation size vs width) | completed | Linked files |
| [T044](entries/T044.md) | Re-score final models on a fresh never-seen test sample (new seed) | completed | Linked files |
| [T050](entries/T050.md) | Paper figures 1-6 | completed | Linked files |
| [T053](entries/T053.md) | Why is the wall at 8? Structure + output analysis | completed | Linked files |
| [T063](entries/T063.md) | Free CPU checks from the review | completed | Linked files |
| [T064](entries/T064.md) | Repeat the CPU checks on each new model as it finishes | completed | Linked files |

## Other-puzzle controls

| ID | Experiment / activity | Status | Evidence |
|---|---|---|---|
| [T005](entries/T005.md) | Permutation control puzzle (n = 10) | completed | Linked files |
| [T021](entries/T021.md) | Pancake puzzle control (n = 10, prefix reversals) | completed | Linked files |
| [T041](entries/T041.md) | Looped 8-pass model on the pancake puzzle | completed | Linked files |

## Width and seed sweep

| ID | Experiment / activity | Status | Evidence |
|---|---|---|---|
| [T015](entries/T015.md) | Run 3b: 8 passes, 2x wider (width 512, 6.34M), any-path loss | completed | Linked files |
| [T018](entries/T018.md) | Small model, 8 passes (~0.4M), any-path loss | completed | Linked files |
| [T033](entries/T033.md) | Repeat seed of the any-path run (seed 1) | completed | Linked files |
| [T034](entries/T034.md) | Any-path loss: run 3a with any shortest path accepted (frontier8_anypath) | completed | Linked files |
| [T040](entries/T040.md) | Repeat seed of the small any-path model (seed 1) | completed | Linked files |
| [T043](entries/T043.md) | Width sweep, part 1: any-path model at width 64 (0.10M) | completed | Linked files |
| [T046](entries/T046.md) | Width sweep, part 2: any-path model at width 192 (0.90M) | completed | Linked files |
| [T047](entries/T047.md) | Width 64, second seed (seed 1) | completed | Linked files |
| [T051](entries/T051.md) | Width 192, second seed (seed 1) | completed | Linked files |
| [T061](entries/T061.md) | Second width-512 seed, or width 1024 | completed | Linked files |
| [T067](entries/T067.md) | Width 1024: any-path, 8 passes, ~25M parameters (seed 0) | completed | Linked files |
| [T076](entries/T076.md) | frontier8_xwide_anypath_seed1: Width 1024, second seed (seed 1) - repeatability of the headline | completed | Linked files |

## Not pursued in this paper

| ID | Experiment / activity | Status | Evidence |
|---|---|---|---|
| [T019](entries/T019.md) | Fair distance-only run | not pursued / abandoned | No completed result claimed |
| [T024](entries/T024.md) | Continue long_d7 for 20k more steps | not pursued / abandoned | No completed result claimed |
| [T025](entries/T025.md) | Plain MLP baseline | not pursued / abandoned | No completed result claimed |
| [T026](entries/T026.md) | Symmetry-canonicalised model | not pursued / abandoned | No completed result claimed |
| [T054](entries/T054.md) | Intermediate-moves baseline (model writes the moves one by one) | not pursued / abandoned | No completed result claimed |
| [T059](entries/T059.md) | Pancake (looped) trained with the cube's gated curriculum and 60k steps | not pursued / abandoned | No completed result claimed |
| [T060](entries/T060.md) | long_d8 extended: more distance-8 training at constant learning rate, with a learning curve | not pursued / abandoned | No completed result claimed |
| [T069](entries/T069.md) | Exact-pair diagnostic: can width 256 fit fixed distance-8 training pairs? | not pursued / abandoned | No completed result claimed |
| [T082](entries/T082.md) | E3: Matched pancake control | not pursued / abandoned | No completed result claimed |
| [T083](entries/T083.md) | E4: Small learning-rate study | not pursued / abandoned | No completed result claimed |
| [T084](entries/T084.md) | E5: Extra seeds for one ablation | not pursued / abandoned | No completed result claimed |

## Training ablations and target interventions

| ID | Experiment / activity | Status | Evidence |
|---|---|---|---|
| [T022](entries/T022.md) | Step-supervision ablation: run 3a without step supervision | completed | Linked files |
| [T031](entries/T031.md) | Run 3d: 12 passes, any-path, width 256 (~1.6M) | completed | Linked files |
| [T052](entries/T052.md) | No-curriculum baseline: width 256, 8 passes, any-path, all distances mixed from step 0 | completed | Linked files |
| [T057](entries/T057.md) | Label-depth test: width 256 any-path, odd-D labels ceil(D/2) moves from A (D7 label 4 moves from A instead of 3) | completed | Linked files |
| [T058](entries/T058.md) | No distance head: width 256 any-path with dist_loss_weight 0 | completed | Linked files; scope notes |
| [T065](entries/T065.md) | Label test, second seed (seed 1) | completed | Linked files |
| [T066](entries/T066.md) | Blank-start control: output slots start empty instead of as a copy of A (floor labels, width 256, any-path) | completed | Linked files |
| [T068](entries/T068.md) | Waypoint test (Stage 1, exploratory): answer 3 moves from A at distances 8-11 (width 256, any-path, gated; D8 target 3 from A, 5 from B; D1-7 unchanged) | completed | Linked files |
| [T081](entries/T081.md) | frontier8_wide_anypath_sched1024_seed0: Width 512 replaying the width-1024 unlock schedule | completed | Linked files |

## Writing, review and release history

| ID | Experiment / activity | Status | Evidence |
|---|---|---|---|
| [T023](entries/T023.md) | Related work to verify and cite | completed | Linked files; scope notes |
| [T028](entries/T028.md) | Verify theory citations | completed | Linked files; scope notes |
| [T029](entries/T029.md) | Read arXiv 2607.26241 | completed | Linked files; scope notes |
| [T030](entries/T030.md) | Draft the paper | superseded administrative entry | Linked files |
| [T045](entries/T045.md) | First draft of the paper | superseded administrative entry | Linked files |
| [T055](entries/T055.md) | Independent review of the draft by a separate reviewer agent | completed | Linked files; scope notes |
| [T056](entries/T056.md) | Final paper: LaTeX (TMLR template) with figures and compiled PDF; arXiv version with author details | superseded administrative entry | Linked files |
| [T062](entries/T062.md) | Fix the draft errors found by the independent review | completed | Linked files |
| [T070](entries/T070.md) | Paper v3.8: scope wording from the review notes | completed | Linked files |
| [T071](entries/T071.md) | Paper v3.8: fix the pass-target formula | completed | Linked files |
| [T072](entries/T072.md) | Paper v3.8: name the evaluation sample behind every table | completed | Linked files |
| [T073](entries/T073.md) | Paper v3.8: gate timing in the label test | completed | Linked files |
| [T074](entries/T074.md) | Paper v3.8: second width-512 seed and refitted trend | completed | Linked files |
| [T075](entries/T075.md) | Paper v3.9: user's revision checklist (8 items) | completed | Linked files |
| [T077](entries/T077.md) | Paper v4.0: rewrite around a width-dependent wall | completed | Linked files |
| [T078](entries/T078.md) | Paper v4.1-v4.2: review pass | completed | Linked files |
| [T079](entries/T079.md) | Paper v4.3: external audit handoff (C1-C14, W1-W5) | completed | Linked files |
| [T080](entries/T080.md) | Release folder for GitHub and Zenodo | historical release-planning entry; current artifacts are published | Linked files |
| [T085](entries/T085.md) | Paper v4.4: 13-point wording checklist | completed | Linked files |



## Completed saved-checkpoint analyses

See [the separate analysis tracker](checkpoint_analysis_tracker.json). These are completed diagnostics, not additional training runs or changes to historical abandoned-run statuses.
