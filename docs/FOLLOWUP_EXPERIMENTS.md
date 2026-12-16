# Completed frontier8_xwide_anypath_seed1/frontier8_wide_anypath_sched1024_seed0 experiment protocols

Both planned experiments are complete. [Results and interpretation](width_replication_and_schedule_replay.md) are included with histories, analyses and best/last checkpoints. The commands below retain the recipes selected before the results; they are reproduction instructions, not a request for more training. The original sampler is retained.

## frontier8_xwide_anypath_seed1: second width-1024 seed

```bash
cd code/cube2mid_v10
python run_experiment.py --preset frontier8_xwide_anypath --seed 1 --base ../../generated/frontier8_xwide_anypath_seed1
```

This repeats the original nominal recipe with a new seed. The second run scored 1336/1821 (73.4%) at D8, compared with 1538/1821 (84.5%) in seed 0. Two seeds do not establish a precise reliability rate.

## frontier8_wide_anypath_sched1024_seed0: width 512 with the original 1024 schedule

```bash
cd code/cube2mid_v12
python run_experiment.py --preset frontier8_wide_anypath_sched1024 --seed 0 --base ../../generated/frontier8_wide_anypath_sched1024_seed0
```

The complete fixed schedule from width-1024 seed 0 introduces D3 through D11 at updates 1000, 1500, 2000, 3000, 5500, 10500, 18500, 26500 and 34500. Width 512, eight passes, effective batch 1024, original losses, LR schedule, and 60,000 updates are retained. The gate is measured but no longer determines unlocking for this preset.

The completed run scored 38/1821 (2.1%) at D8 and 1729/1835 (94.2%) at D7. This particular schedule improved D8 above the ordinary runs but did not reach 5% or reproduce the wider models. It does not rule out every optimization explanation or prove a minimum-capacity threshold.
