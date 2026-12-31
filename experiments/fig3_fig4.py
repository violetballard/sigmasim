"""Figures 3 and 4.

Figure 3: FCI-JCI variants under selection (a: exact answers, graphs with loops
and selection; b: context marks on data, n = 10,000).
Figure 4: wrong oriented marks on data by corner and sample size (RQ4 runs).
Run from the repository root: python experiments/fig3_fig4.py
Reads results/jci_oracle_summary.json, results/jci_partial_summary.json,
results/jci_pkg_part0.jsonl and results/finite_part*.jsonl.
"""
import glob, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = ROOT / "outputs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})


def letter(ax, s, dx):
    ax.text(dx, 1.02, s, transform=ax.transAxes, fontweight="bold", fontsize=10, ha="left", va="bottom")


# Figure 3 ------------------------------------------------------------------------
orc = pd.DataFrame(json.load(open(R / "jci_oracle_summary.json")))
par = pd.DataFrame(json.load(open(R / "jci_partial_summary.json"))).fillna(0).set_index("belief")
o = orc[orc.corner == "loops + selection"].set_index("variant").fillna(0)
rows = [("Plain FCI", o.loc["FCI"]), ("Usual JCI background", o.loc["JCI12"]),
        ("Context tails only", par.loc["none"]), ("Aware, half the facts", par.loc["half"]),
        ("Aware, all the facts", par.loc["true"]), ("Aware, one wrong belief", par.loc["one_wrong"])]
pk = pd.DataFrame([json.loads(l) for l in open(R / "jci_pkg_part0.jsonl")]).fillna(0)
pk = pk[pk.n == 10000]
pk["corner"] = (pk.cycles.ne("none").map({True: "Loops", False: "No loops"}) + ", "
                + pk.selection.ne("none").map({True: "selection", False: "no selection"}))
cg = pk.groupby(["corner", "variant"])[["ctx_wrong", "ctx_oriented"]].sum()
cg["rate"] = 100 * cg.ctx_wrong / cg.ctx_oriented
order = ["No loops, no selection", "No loops, selection", "Loops, no selection", "Loops, selection"]
ok_c, bad_c = "#1b4f8a", "#c0392b"
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.15, 2.9), gridspec_kw={"width_ratios": [1.1, 1], "wspace": 1.0})
ys = np.arange(len(rows))[::-1]
for y, (name, r) in zip(ys, rows):
    wrong = r.get("sys_wrong", 0); right = r.sys_oriented - wrong
    a1.barh(y, right, color=ok_c, height=0.62)
    if wrong:
        a1.barh(y, wrong, left=right, color="white", edgecolor=bad_c, hatch="////", height=0.62, lw=0.8)
        a1.text(r.sys_oriented + 100, y, f"{100 * wrong / r.sys_oriented:.0f}% wrong", va="center", fontsize=7, color=bad_c)
a1.set_yticks(ys); a1.set_yticklabels([n for n, _ in rows])
a1.set_xlabel("System marks oriented (360 graphs)")
a1.set_xlim(0, 7800); a1.set_xticks([0, 2000, 4000, 6000]); a1.set_xticklabels(["0", "2k", "4k", "6k"])
a1.set_title("Exact answers: usual JCI breaks", loc="left")
a1.legend(handles=[Patch(facecolor=ok_c, label="correct"), Patch(facecolor="white", edgecolor=bad_c, hatch="////", label="wrong")],
          loc="center right", bbox_to_anchor=(1.0, 0.42), frameon=False, handlelength=1.4)
yy = np.arange(len(order))[::-1]
vstyle = {"FCI": ("Plain FCI (5 to 21 marks)", "o", "#8a8a8a"), "JCI123": ("Usual JCI", "s", bad_c), "aware": ("Selection-aware", "D", ok_c)}
for v, (lab, mk, col) in vstyle.items():
    xs = [cg.loc[(c, v), "rate"] for c in order]
    a2.scatter(xs, yy, marker=mk, s=26, color=col if mk != "o" else "white", edgecolor=col, lw=1.0, label=lab, zorder=3)
for y in yy:
    a2.axhline(y, color="#e6e6e6", lw=0.6, zorder=0)
a2.set_yticks(yy); a2.set_yticklabels(order)
a2.set_xlim(-3, 103); a2.set_ylim(-0.6, len(order) + 0.7)
a2.set_xlabel("Context marks wrong (%), n = 10,000")
a2.set_title("Data: aware fixes contexts", loc="left")
a2.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.03), ncol=2, frameon=False, handletextpad=0.2, columnspacing=0.6)
letter(a1, "a", -0.72); letter(a2, "b", -0.8)
fig.savefig(OUT / "fig3_jci_selection.png")

# Figure 4 ------------------------------------------------------------------------
fr = pd.DataFrame([json.loads(l) for f in sorted(glob.glob(str(R / "finite_part*.jsonl"))) for l in open(f)])
m = fr[fr.study == "rq4"]
m = m.assign(corner=(m.cycles != "none").map({True: "Loops", False: "No loops"}) + ", "
             + (m.selection != "none").map({True: "selection", False: "no selection"}))
t = m.groupby(["corner", "kind", "n"])[["false_tail", "false_arrow", "tails", "arrows"]].sum()
t["pct"] = 100 * (t.false_tail + t.false_arrow) / (t.tails + t.arrows)
cols4 = {"No loops, no selection": "#8a8a8a", "No loops, selection": "#4f86c6",
         "Loops, no selection": "#d08c2e", "Loops, selection": "#c0392b"}
mk4 = {"No loops, no selection": "o", "No loops, selection": "s", "Loops, no selection": "^", "Loops, selection": "D"}
text4 = {"No loops, no selection": "#6B6B6B", "No loops, selection": "#3a6fae",
         "Loops, no selection": "#9a6214", "Loops, selection": "#c0392b"}
ns = [500, 2000, 10000]
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.75), sharey=True)
fig.subplots_adjust(wspace=0.06, top=0.8)
for ax, kind, title in zip(axes, ["tanh", "linear"], ["tanh links", "Linear links"]):
    for c in order:
        y = [t.loc[(c, kind, n), "pct"] for n in ns]
        ax.plot(ns, y, color=cols4[c], marker=mk4[c], ms=4, lw=1.3)
        if ax is axes[1]:
            ax.text(ns[-1] * 1.07, y[-1], c, va="center", fontsize=9, color=text4[c])
    ax.set_xscale("log"); ax.set_xticks(ns); ax.set_xticklabels(["500", "2k", "10k"]); ax.minorticks_off()
    ax.set_xlim(380, 14000); ax.set_xlabel("Rows of data"); ax.set_title(title, loc="left")
axes[0].set_ylim(0, 100); axes[0].set_ylabel("Oriented marks wrong (%)")
fig.suptitle("More data barely helps once loops or selection are present", x=0.125, ha="left", fontsize=9, y=0.98)
letter(axes[0], "a", -0.24); letter(axes[1], "b", -0.06)
fig.savefig(OUT / "fig4_finite_samples.png")
