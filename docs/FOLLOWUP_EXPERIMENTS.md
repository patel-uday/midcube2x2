# Follow-up configurations (outcomes not included)

These commands specify experiments; this snapshot contains no completed E1/E2 results. Keep the legacy sampler. Save all outcomes, including failed or unstable runs. Do not select a favorable 1024 schedule after seeing E1.

## E1: second width-1024 seed

```bash
cd code/cube2mid_v10
python run_experiment.py --preset frontier8_xwide_anypath --seed 1 --base ../../generated/e1
```

This repeats the original nominal recipe with a new seed. A second success strengthens repeatability; a failure leaves one demonstrated successful model and reveals instability. Two seeds do not establish a precise reliability rate.

## E2: width 512 with the original 1024 schedule

```bash
cd code/cube2mid_v12
python run_experiment.py --preset frontier8_wide_anypath_sched1024 --seed 0 --base ../../generated/e2
```

The complete fixed schedule from width-1024 seed 0 introduces D3 through D11 at updates 1000, 1500, 2000, 3000, 5500, 10500, 18500, 26500 and 34500. Width 512, eight passes, effective batch 1024, original losses, LR schedule, and 60,000 updates are retained. The gate is measured but no longer determines unlocking for this preset.

A positive result supports a contribution from schedule/exposure in this comparison. A negative result means this particular schedule did not rescue this width-512 run; it does not rule out every optimization explanation or prove a minimum-capacity threshold. Intermediate results remain informative. E1 and E2 can run independently on separate compute resources.
