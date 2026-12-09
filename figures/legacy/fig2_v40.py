"""Figure 2 (v4.0: width 1024 added, one seed): wall W (first distance <5% valid) and frontier F (last distance >=50% valid) against width, log2 axis.
Values are from Table 2 (per seed). Usage: python fig2_wall_frontier.py OUT_DIR"""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
INK, INK2, GRID = "#1f1f1e", "#5f5e5a", "#e6e5e0"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.6,
                     "savefig.dpi": 300, "pdf.fonttype": 42})
W = {64: [5, 4], 128: [6, 6], 192: [7, 8], 256: [8, 8], 512: [8, 8], 1024: [9]}
F = {64: [3, 3], 128: [5, 5], 192: [5, 6], 256: [6, 6], 512: [7, 6], 1024: [8]}
ws = sorted(W)
fig, ax = plt.subplots(figsize=(4.4, 3.1))
for data, col, mk, lab in ((W, "#0b3366", "o", "wall W (first distance < 5% valid)"), (F, "#4f94e6", "s", "frontier F (last distance ≥ 50% valid)")):
    ax.plot(ws, [np.mean(data[w]) for w in ws], color=col, marker=mk, ms=5, label=lab, zorder=3)
    for w in ws:
        ax.plot([w] * len(data[w]), data[w], ls="none", marker=mk, ms=8, mfc="none", mec=col, mew=0.9, zorder=2)
ax.set_xscale("log", base=2); ax.set_xticks(ws); ax.set_xticklabels([str(w) for w in ws]); ax.minorticks_off()
ax.set_xlim(54, 1250); ax.set_ylim(2, 10.4)
ax.set_xlabel("model width (d_model, log scale)"); ax.set_ylabel("distance")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig2_wall_frontier.{ext}"), bbox_inches="tight")
