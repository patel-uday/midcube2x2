# Figures

Current Figure 1 (`fig1_accuracy_by_distance_width.*`) and Figure 2
(`fig2_wall_frontier.*`) include both width-1024 seeds. The ordinary width sweep
has two seeds per width. The frontier8_wide_anypath_sched1024_seed0 schedule replay is a control, not another ordinary
width-512 seed; it is reported separately in the paper and completion summary.

Regenerate the supplied current plots from the repository root:

```bash
python figures/fig1_v47.py results generated/figures
python figures/fig2_v47.py generated/figures
```

The Figure 1 script now takes its results directory from its argument rather than
private workspace paths. Figure 2 retains the supplied per-seed W/F values, which
are checked against the stored results during release validation. `figure_data.csv`
contains the current width-series means and a separate schedule-control row;
the pre-frontier8_xwide_anypath_seed1/frontier8_wide_anypath_sched1024_seed0 summary is preserved in `legacy/figure_data_before_width_replication.csv`.

Other figure assets describe their original analyses. `legacy/` and
`older_fig_scripts/` contain historical generators/plots with historical layout
assumptions. `plot_width_sweep.py` is an alternative portable width plot reading
all ordinary seed folders. None of these plotting commands trains a model.
