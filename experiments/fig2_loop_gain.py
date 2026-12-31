"""Figure 2: how often RCoT detects the sigma-only dependency, by loop length and link weight.

Run from the repository root after reference loop probe results exist:
    python experiments/fig2_loop_gain.py
Reads results/loops_part*.jsonl, writes outputs/figures/fig2_loop_gain.png.
"""
import glob, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
d = pd.DataFrame([json.loads(l) for f in sorted(glob.glob(str(ROOT / "results" / "loops_part*.jsonl"))) for l in open(f)])
d = d[d.weak.isna() & d.kind.isin(["sin", "tanh"]) & (d.n == 10000)]
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
colors = {2: "#1b4f8a", 3: "#4f86c6", 4: "#9bb7d9", 5: "#c9d6e8"}
markers = {2: "o", 3: "s", 4: "^", 5: "D"}
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
fig.subplots_adjust(wspace=0.06)
for ax, kind, title in zip(axes, ["sin", "tanh"], ["Sine links (strongly curved)", "tanh links (gently curved)"]):
    ends = {}
    for L in (2, 3, 4, 5):
        s = d[(d.kind == kind) & (d.length == L)].sort_values("weight")
        x, y = s.weight.values, 100 * s.rcot_detected.values / 40
        ax.plot(x, y, color=colors[L], marker=markers[L], ms=4, lw=1.4 if L == 2 else 1.1,
                mec="#333333" if L >= 4 else colors[L], mew=0.5)
        ends[L] = y[-1]
    ys = {L: max(v, 6) for L, v in ends.items()}
    order = sorted(ys, key=lambda L: (ys[L], -L))
    for a, b in zip(order, order[1:]):
        if ys[b] - ys[a] < 8:
            ys[b] = ys[a] + 8
    for L in (2, 3, 4, 5):
        ax.text(0.962, ys[L], f"{L} nodes", va="center", fontsize=8, color=colors[L] if L <= 3 else "#6B6B6B")
    ax.axhline(1, color="#6B6B6B", lw=0.7, ls=(0, (3, 2)))
    ax.set_title(title, loc="left")
    ax.set_xlabel("Weight of each loop link")
    ax.set_xlim(0.47, 1.06); ax.set_ylim(-4, 104)
    ax.set_xticks([0.5, 0.7, 0.8, 0.9, 0.95]); ax.set_xticklabels(["0.5", "0.7", "0.8", "0.9", ".95"])
axes[0].set_ylabel("Datasets where RCoT\nsees the dependency (%)")
axes[1].text(0.49, 92, "Dashed line: 1% expected\nby chance at \u03b1 = 0.01", fontsize=7, color="#6B6B6B", va="top")
for ax, letter, dx in ((axes[0], "a", -0.18), (axes[1], "b", -0.06)):
    ax.text(dx, 1.02, letter, transform=ax.transAxes, fontweight="bold", fontsize=10, ha="left", va="bottom")
(ROOT / "outputs" / "figures").mkdir(parents=True, exist_ok=True)
fig.savefig(ROOT / "outputs" / "figures" / "fig2_loop_gain.png")
