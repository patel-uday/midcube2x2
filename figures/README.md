# Figures

PDF/PNG assets are the supplied paper figures. `legacy/` preserves the original generators after removing private workspace paths. Those generators expect historical opaque result-file prefixes and analysis folder aliases; configure their input layout before rerunning. `make_figures.py` predates the complete 1024/second-seed sweep; `fig1_v40.py` and `fig2_v40.py` are the later width-1024 updates. They are retained as provenance, not interchangeable commands for regenerating the entire latest paper.

For a portable new plot of the current ordinary width-sweep results, run `python figures/plot_width_sweep.py` from the repository root. It reads the archived JSON files and writes to `generated/figures/`; it does not overwrite paper figures or imply additional training seeds.
