"""Paper figures from the results files. Usage: python figures/fig1_v47.py RESULTS_DIR OUT_DIR"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)


def load(h):
    return json.load(open(glob.glob(os.path.join(R, h + "*"))[0]))


# ---- style: recessive axes, thin marks, text in ink colors
INK, INK2, GRID, SURF = "#1f1f1e", "#5f5e5a", "#e6e5e0", "#ffffff"
BLUE = {64: "#9cc4f2", 128: "#5f9fe8", 192: "#2a78d6", 256: "#1a56a3", 512: "#0e3a73", 1024: "#e05a1f"}   # ordinal ramp, validated
MARK = {64: "o", 128: "s", 192: "^", 256: "D", 512: "v", 1024: "P"}
CAT = ["#2a78d6", "#eb6834", "#1baf7a"]                                   # categorical slots 1-3
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "lines.linewidth": 1.6, "savefig.dpi": 300,
    "pdf.fonttype": 42})


def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)


def per_d(r, split="test_heldout_G/uniform"):
    pd = r[split]["per_distance"]
    return np.array([pd[str(d)]["valid_midpoint"] if str(d) in pd else np.nan for d in range(1, 12)])


RR = R
NAMES = {64: "frontier8_tiny_anypath", 128: "frontier8_small_anypath", 192: "frontier8_mid_anypath", 256: "frontier8_anypath", 512: "frontier8_wide_anypath", 1024: "frontier8_xwide_anypath"}
def res(run):
    import os
    p = f"{RR}/{run}/results.json"
    return json.load(open(p))
D = np.arange(1, 12)
acc = {w: np.stack([per_d(res(f"{n}_seed{s}")) for s in (0, 1)]) for w, n in NAMES.items()}
table_rows = []

# ---- Figure 1: accuracy by distance, one line per width (unseen displacements)
fig, ax = plt.subplots(figsize=(5.6, 3.0))
for w, a in acc.items():
    m = a.mean(0) * 100
    ax.plot(D, m, color=BLUE[w], marker=MARK[w], ms=4.5, label=f"width {w}" + (f" ({len(a)} seeds)" if len(a) > 1 else " (1 seed)"))
    if len(a) > 1:
        ax.vlines(D, a.min(0) * 100, a.max(0) * 100, color=BLUE[w], lw=1.0, alpha=0.6)
    table_rows.append([f"width {w}"] + [f"{v:.1f}" for v in m])
ax.axhline(5, color=INK2, lw=0.8, ls=":")
ax.text(11.2, 5, "5%", va="center", ha="left", color=INK2, fontsize=8)
ax.set_xlabel("distance d(A, B)  (quarter- and half-turns)")
ax.set_ylabel("valid midpoints (%)")
ax.set_xticks(D); ax.set_ylim(-3, 103); ax.set_xlim(0.6, 11.4)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
save(fig, "fig1_accuracy_by_distance_width")


print({w: [round(float(x),1) for x in a.mean(0)*100] for w,a in acc.items()})
