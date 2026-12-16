> Historical version documentation. See the root README and code/KNOWN_ISSUES.md for current claim scope and corrections. Account setup examples require your own credentials.

# Running frontier8_xwide_anypath_seed1 and frontier8_wide_anypath_sched1024_seed0 (Dec 9, 2026)

frontier8_xwide_anypath_seed1 = second width-1024 seed (Colab, code v10, about 125–140 T4 hours, about 6 days).
frontier8_wide_anypath_sched1024_seed0 = width 512 with width 1024's unlock schedule (Kaggle, code v12, about 32–47 T4 hours).
They use different clouds, so they can run at the same time. Nothing below touches v10/v11 runs or folders.

Before you start, write down the expected outcomes in the research log (Claude can add them): see the end of this file.

## 0. Put code v12 on the server (laptop PowerShell)

```powershell
scp "$env:USERPROFILE\Downloads\midcube2x2_v12.zip" ace@<VPS>:~/midcube2x2/
```

On the server:

```bash
cd ~/midcube2x2 && unzip -o midcube2x2_v12.zip && ls cube2mid_v12   # new folder; v10/v11 untouched
md5sum cube2mid_v12/midpoint_data.py                                  # must start 237e7dc5
```

## 1. frontier8_xwide_anypath_seed1: width 1024, seed 1, on Colab (same as the seed-0 run)

```bash
colab usage                       # sign in check; must not ask for a code a second time
tmux new -s frontier8_xwide_anypath_seed1                    # or: tmux attach -t frontier8_xwide_anypath_seed1
cd ~/midcube2x2/cube2mid_v10
SEED=1 ./watchdog.sh frontier8_xwide_anypath
```
Detach with `Ctrl-b d`. Results: `~/midcube2x2/runs/frontier8_xwide_anypath_seed1/`.
A new folder, so seed 0's folder is not touched. No quick test needed: this exact preset already ran end to end.
Remember: when it says RUN COMPLETE the watchdog stops the runtime; check `colab list` once afterwards so nothing keeps running.

## 2. frontier8_wide_anypath_sched1024_seed0: width 512 with the width-1024 schedule, on Kaggle

First a 10-minute check of the whole chain (new preset, so worth it):

```bash
tmux new -s frontier8_wide_anypath_sched1024_seed0
cd ~/midcube2x2/kaggle
QUICK=1 CODE_DIR=~/midcube2x2/cube2mid_v12 ./kaggle_watchdog.sh frontier8_wide_anypath_sched1024
```
In the log you should see `[gate] ... (fixed schedule)` lines and then `RUN COMPLETE`. Then the real run:

```bash
CODE_DIR=~/midcube2x2/cube2mid_v12 ./kaggle_watchdog.sh frontier8_wide_anypath_sched1024
```
Results: `~/midcube2x2/runs/frontier8_wide_anypath_sched1024_seed0/`.

Kaggle gives 30 GPU hours a week, so frontier8_wide_anypath_sched1024_seed0 needs about two weeks of Kaggle quota. If you want it faster, when the
Kaggle quota runs out stop the Kaggle watchdog (Ctrl-c in its window) and continue the same run on Modal, as the
second width-512 seed did (`ADOPT_EXISTING=1` makes it resume from the Kaggle checkpoint in the run folder):

```bash
cd ~/midcube2x2/modal
ADOPT_EXISTING=1 GPU=T4 CODE_DIR=~/midcube2x2/cube2mid_v12 ./modal_watchdog.sh frontier8_wide_anypath_sched1024
```
Use GPU=T4 if you can, so the run stays on one GPU type (L4 is faster but adds a hardware change to report).

## 3. When each finishes

```bash
cd ~/midcube2x2/runs
zip -r ~/E1_results.zip frontier8_xwide_anypath_seed1 -x '*/checkpoints/*'
cp frontier8_xwide_anypath_seed1/checkpoints/best.pt ~/frontier8_xwide_anypath_seed1_best.pt
zip -r ~/E2_results.zip frontier8_wide_anypath_sched1024_seed0 -x '*/checkpoints/*'
cp frontier8_wide_anypath_sched1024_seed0/checkpoints/best.pt ~/frontier8_wide_anypath_sched1024_seed0_best.pt
```
Laptop: `scp ace@<VPS>:~/E1_results.zip "$env:USERPROFILE\Downloads\"` (same for the other three files).
Then tell Claude; it runs the same analyses as for seed 0 (answer depth, interval and seed-4242 samples, probes)
and updates every table, figure, claim and limitation, whatever the result.

## Outcomes to record before the results (proposed)

frontier8_xwide_anypath_seed1 (held-out distance 8, 1,821 pairs):
- (a) at least 50%: width 1024 reliably moves the wall to 9 (main claim holds with two seeds);
- (b) 5–50%: partly reproducible; the paper says the shift depends on the run;
- (c) below 5%: not reproduced; the paper reports one of two width-1024 runs solving distance 8.

frontier8_wide_anypath_sched1024_seed0 (held-out distance 8):
- (a) at least 50%: the earlier unlock explains much of the 512-vs-1024 gap; width alone is not the cause;
- (b) 5–50%: timing contributes, width matters too;
- (c) below 5%: the schedule does not explain the width-512 failure (with one seed, this does not rule out a small effect).
