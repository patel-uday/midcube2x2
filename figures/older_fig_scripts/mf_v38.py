"""Paper figures from the results files. Usage: python make_figures.py RESULTS_DIR OUT_DIR"""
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
AN = "./analysis-workspace"


def load(h):
    return json.load(open(glob.glob(os.path.join(R, h + "*"))[0]))


# ---- style: recessive axes, thin marks, text in ink colors
INK, INK2, GRID, SURF = "#1f1f1e", "#5f5e5a", "#e6e5e0", "#ffffff"
BLUE = {64: "#86b6ef", 128: "#4f94e6", 192: "#2a78d6", 256: "#1a56a3", 512: "#0b3366"}   # ordinal ramp, validated
MARK = {64: "o", 128: "s", 192: "^", 256: "D", 512: "v"}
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


WIDTH_RUNS = {64: ["661091ae", "0d7cb8eb"], 128: ["ad7f0332", "f3adbde6"], 192: ["2838a9af", "3bdd51c4"], 256: ["bbb4c230", "12738ad7"], 512: ["a7dd210c", "1e205306"]}
D = np.arange(1, 12)
acc = {w: np.stack([per_d(load(h)) for h in hs]) for w, hs in WIDTH_RUNS.items()}
table_rows = []

# ---- Figure 1: accuracy by distance, one line per width (unseen displacements)
fig, ax = plt.subplots(figsize=(5.6, 3.0))
for w, a in acc.items():
    m = a.mean(0) * 100
    ax.plot(D, m, color=BLUE[w], marker=MARK[w], ms=4.5, label=f"width {w}" + (f" ({len(a)} seeds)" if len(a) > 1 else ""))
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

# ---- Figure 2: the wall vs width, with the predictions recorded before width 512 ran
def wall(a):
    m = a.mean(0)
    return next(d for d in D if m[d - 1] < 0.05)


ws = np.array(sorted(acc))
Wseed = {w: [next(d for d in D if a[d - 1] < 0.05) for a in acc[w]] for w in ws}   # wall of each seed
Ws = np.array([np.mean(Wseed[w]) for w in ws])
fig, ax = plt.subplots(figsize=(4.2, 3.0))
xx = np.array([256, 512]); ax.plot(xx, 8 + (xx - 256) / 64, color=INK2, lw=0.9, ls="--", label="linear extrapolation")
preds = [(12, "linear: 12"), (9, "per doubling: 9"), (8, "cap: 8")]
for y, lab in preds:
    ax.plot([512], [y], marker="o", ms=11, mfc="none", mec=INK2, mew=1.2, ls="none")
    ax.annotate(lab, (512, y), textcoords="offset points", xytext=(9, -3), color=INK2, fontsize=8)
ax.plot([], [], marker="o", ms=9, mfc="none", mec=INK2, ls="none", label="predictions recorded before 512 ran")
ax.plot(ws, Ws, color=CAT[0], marker="o", ms=6, label="measured W (mean of seeds)", zorder=3)
for w in ws:
    if len(set(Wseed[w])) > 1:
        ax.plot([w] * len(Wseed[w]), Wseed[w], color=CAT[0], marker="_", ms=10, mew=1.5, ls="none")
        ax.vlines(w, min(Wseed[w]), max(Wseed[w]), color=CAT[0], lw=1.0)
    lab = "-".join(str(v) for v in sorted(set(Wseed[w])))
    off = (7, -10) if len(set(Wseed[w])) > 1 else ((-4, -14) if w == 512 else (-14, 6))
    ax.annotate(lab, (w, np.mean(Wseed[w])), textcoords="offset points", xytext=off, color=INK, fontsize=8)
ax.set_xlabel("model width (d_model)")
ax.set_ylabel("wall W (first distance < 5% valid)")
ax.set_xticks([64, 128, 192, 256, 512]); ax.set_xlim(30, 640); ax.set_ylim(3.5, 13)
ax.legend(loc="upper left", fontsize=8)
save(fig, "fig2_wall_vs_width")

# ---- Figure 3: reading distance vs producing midpoints (last pass, unseen displacements)
PROBES = [(64, f"{AN}/an_tiny/results.json", "661091ae"), (64, f"{AN}/an_tiny1/results.json", "0d7cb8eb"),
          (128, f"{AN}/an_small/results.json", "ad7f0332"), (128, f"{AN}/an_small1/results.json", "f3adbde6"),
          (192, f"{AN}/an_mid/results.json", "2838a9af"), (256, "696f4260", "f8946362"),
          (512, f"{AN}/an_wide/results.json", "a7dd210c")]
fig, ax = plt.subplots(figsize=(4.2, 3.4))
ax.axvline(80, color=INK2, lw=0.8, ls=":")
ax.text(79, 52, "80%", rotation=90, ha="right", va="center", color=INK2, fontsize=8)
seen_w = set()
for w, pf, rh in PROBES:
    pr = json.load(open(pf)) if pf.startswith("/") else load(pf)
    pr = pr.get("probe", pr)
    last = pr["by_pass"][-1]["test_heldout_G"]["by_distance"]
    x = np.array([last[str(d)] for d in D]) * 100
    y = per_d(load(rh)) * 100
    keep = D >= 2
    lab = None if w in seen_w else f"width {w}" + (" (run 2)" if w == 256 else "")
    seen_w.add(w)
    ax.scatter(x[keep], y[keep], s=26, marker=MARK[w], color=BLUE[w], edgecolor=SURF, lw=0.8, label=lab, zorder=3)
ax.set_xlabel("distance probe accuracy at d (%)")
ax.set_ylabel("valid midpoints at d (%)")
ax.set_xlim(-3, 103); ax.set_ylim(-3, 103)
ax.legend(loc="upper left", fontsize=8)
save(fig, "fig3_read_vs_produce")

# ---- Figure 4: cube vs pancake (unseen displacements, uniform)
def pank(r):
    bd = r["test_heldout_G/uniform"]["by_distance"]
    return np.array([bd[str(d)]["valid"] if str(d) in bd else np.nan for d in D])


fig, ax = plt.subplots(figsize=(4.6, 3.0))
series = [("2x2x2 cube, looped, 1.6M", per_d(load("bbb4c230"))), ("pancake n=10, looped, 1.6M", pank(load("431af8bd"))),
          ("pancake n=10, standard, 4.8M", pank(load("a935738b")))]
for (lab, y), c, mk in zip(series, CAT, ["o", "s", "^"]):
    ax.plot(D, y * 100, color=c, marker=mk, ms=4.5, label=lab)
    table_rows.append([lab] + [f"{v*100:.1f}" for v in y])
ax.set_xlabel("distance d(A, B)")
ax.set_ylabel("valid midpoints (%)")
ax.set_xticks(D); ax.set_ylim(-3, 103); ax.set_xlim(0.6, 11.4)
ax.legend(loc="lower left", fontsize=8)
save(fig, "fig4_cube_vs_pancake")

with open(os.path.join(OUT, "figure_data.csv"), "w") as f:
    f.write("series," + ",".join(f"d{d}" for d in D) + "\n")
    for row in table_rows:
        f.write(",".join(row) + "\n")
print("wrote", sorted(os.listdir(OUT)))

# ---- Figure 5: distance becomes readable pass by pass (probe accuracy after each pass, unseen displacements)
RAMP6 = ["#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
for ax, (title, src) in zip(axes, [("width 256 (run 2)", load("696f4260")),
                                   ("width 128 (any-path, seed 0)", json.load(open(f"{AN}/an_small/results.json"))["probe"])]):
    bp = src["by_pass"]
    P = [b["pass"] for b in bp]
    for d, c in zip(range(3, 9), RAMP6):
        y = [b["test_heldout_G"]["by_distance"][str(d)] * 100 for b in bp]
        ax.plot(P, y, color=c, marker="o", ms=3.5, label=f"d = {d}")
        if y[-1] < 95:
            ax.annotate(f"d={d}", (P[-1], y[-1]), textcoords="offset points", xytext=(5, -3), fontsize=7, color=INK2)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xlabel("pass (0 = embeddings)"); ax.set_xticks(P); ax.set_xlim(-0.3, P[-1] + 0.9)
axes[0].set_ylabel("distance probe accuracy (%)"); axes[0].set_ylim(-3, 103)
axes[0].legend(loc="upper left", fontsize=7, ncol=2)
save(fig, "fig5_probe_by_pass")
print("fig5 done")

# ---- Figure 6: the task (a real never-seen pair at distance 6 and its midpoint)
import cube2
import midpoint_data as md_
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

STICK = {"U": "#ffffff", "R": "#c8102e", "F": "#009b48", "D": "#ffd500", "L": "#ff5800", "B": "#0046ad"}
NET = {"U": (0, 2), "L": (2, 0), "F": (2, 2), "R": (2, 4), "B": (2, 6), "D": (4, 2)}   # (row, col) of face top-left
_t = cube2.DistanceTable(verbose=False)
_b = md_.PairSampler(_t).sample(4, "test_heldout_G", np.random.default_rng(3), dist_mode="uniform", min_d=6, max_d=6)
s = {k: cube2.perms_to_strings(_b[k][:1])[0] if hasattr(cube2, "perms_to_strings") else
     "".join(cube2.SOLVED_COLORS[_b[k][0]]) for k in ("A", "C", "B")}


def net(ax, x0, y0, st, u=0.32):
    for fi, f in enumerate("URFDLB"):
        r0, c0 = NET[f]
        for k in range(4):
            r, c = r0 + k // 2, c0 + k % 2
            ax.add_patch(Rectangle((x0 + c * u, y0 - r * u), u, u, fc=STICK[st[4 * fi + k]], ec="#3a3a38", lw=0.6))


fig, ax = plt.subplots(figsize=(7.2, 2.9))
ax.set_xlim(0, 10.6); ax.set_ylim(-2.65, 2.2); ax.axis("off"); ax.grid(False)
xs = [0.1, 3.85, 7.6]
for x, key, lab in zip(xs, "ACB", ["start A", "midpoint C (what the model must output)", "goal B"]):
    net(ax, x, 1.3, s[key])
    ax.text(x + 1.28, 1.85, lab, ha="center", color=INK, fontsize=9)
for x0, x1 in [(2.75, 3.75), (6.5, 7.5)]:
    ax.add_patch(FancyArrowPatch((x0, 0.65), (x1, 0.65), arrowstyle="-|>", mutation_scale=10, color=INK2, lw=1.0))
    ax.text((x0 + x1) / 2, 0.8, "3 moves", ha="center", color=INK2, fontsize=8)
ax.annotate("", xy=(0.1, -0.5), xytext=(10.2, -0.5), arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.8))
ax.text(5.15, -0.62, "d(A, B) = 6 (shortest solution, half-turn metric)", ha="center", va="top", color=INK2, fontsize=8)
ax.add_patch(FancyBboxPatch((0.4, -2.55), 9.8, 1.3, boxstyle="round,pad=0.02,rounding_size=0.08", fc="#f0efec", ec="none"))
ax.text(5.3, -1.6, "Input: the 24 stickers of A and the 24 stickers of B.  Output: the 24 stickers of C, in one forward pass.",
        ha="center", color=INK, fontsize=8)
ax.text(5.3, -1.98, "Model: looped Transformer, 2 layers applied 8 times with shared weights. No search, no move list.",
        ha="center", color=INK, fontsize=8)
ax.text(5.3, -2.36, "Correct if d(A, C) + d(C, B) = d(A, B) and |d(A, C) - d(C, B)| <= 1, checked against the exact distance table.",
        ha="center", color=INK2, fontsize=8)
save(fig, "fig6_task")
print("fig6 done", s)
