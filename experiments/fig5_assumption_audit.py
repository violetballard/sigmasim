"""Figure 5: one true graph, and what FCI concludes under correct and wrong assumptions about it.

Every panel uses FCI's own edge marks. A plain end (tail) means that the variable affects the other, an
arrowhead means that it does not, and a circle means that FCI cannot tell. A loop is a line with two plain
ends. The example has a loop and a context that the system feeds, and no selection, so every tail or
arrowhead is a plain claim about cause. FCI gets exact sigma-separation answers, so every error comes from
the assumption. experiments/fig5_plain_arrows.py draws the same runs as ordinary cause and effect.
Run from the repository root:
    python experiments/fig5_assumption_audit.py [OUTPUT.png]
Writes outputs/figures/fig5_assumption_audit.png.
"""
import logging
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sigmasim.fci import fci
from sigmasim.graph import Graph
from sigmasim.oracle import Oracle
from sigmasim.pag import ARROW, CIRCLE, NONE, TAIL

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs" / "figures" / "fig5_assumption_audit.png"
RIGHT, WRONG, OPEN, HALO = "#1B4F8A", "#C0392B", "#8A8A8A", "#FFE27A"
W, H = 1.5, 0.62
FUNDING, ACCESS, ENROLLED, MAKEUP, SCORES = range(5)
NAMES = ["Funding", "Course\naccess", "Enrolled", "School\nmake-up", "Test\nscores"]
POS = [(0, 0.8), (2.5, 1.6), (2.5, 0), (5, 0), (5, 1.6)]
EDGES = {(FUNDING, ACCESS), (FUNDING, ENROLLED), (ACCESS, ENROLLED), (ENROLLED, ACCESS), (ENROLLED, MAKEUP), (MAKEUP, SCORES)}
G = Graph(["observed"] * 5, set(EDGES), set(), None, {})


def says(a, b):
    """Assert a affects b and not the reverse: arrowhead at b, tail at a."""
    return {(a, b): ARROW, (b, a): TAIL}


GOOD = says(MAKEUP, SCORES)
PANELS = [
    ("Correct assumption", "Assumed: make-up affects scores", GOOD, [(MAKEUP, SCORES)]),
    ("a  Direction reversed", "Assumed: scores affect make-up", says(SCORES, MAKEUP), [(MAKEUP, SCORES)]),
    ("b  Loop treated as one-way", "Assumed: access affects enrollment, not the reverse",
     {**GOOD, **says(ACCESS, ENROLLED)}, [(ACCESS, ENROLLED)]),
    ("c  Context treated as outside", "Assumed: enrollment doesn't affect make-up",
     {**GOOD, **says(MAKEUP, ENROLLED)}, [(ENROLLED, MAKEUP)]),
]


def run(bg):
    """For each link (a, b), FCI's mark at a and its mark at b."""
    p = fci(G.observed, Oracle(G), background=bg)
    return {(a, b): (int(p.amat[b, a]), int(p.amat[a, b]))
            for a in range(5) for b in range(a + 1, 5) if p.amat[a, b] != NONE}


def true_marks(links):
    """The marks the true graph implies: a tail where the variable affects the other, else an arrowhead."""
    reach = {v: {w for w in range(5) if w != v and v in G.ancestors({w})} for v in range(5)}
    return {(a, b): (TAIL if b in reach[a] else ARROW, TAIL if a in reach[b] else ARROW) for a, b in links}


def ends_of(a, b):
    p, q = np.array(POS[a], float), np.array(POS[b], float)
    d = q - p
    t = min(W / 2 / abs(d[0]) if d[0] else 9, H / 2 / abs(d[1]) if d[1] else 9)
    u = d / np.linalg.norm(d)
    return p + d * t + u * 0.05, q - d * t - u * 0.05


def half(ax, end, mid, mark, color, dotted=False):
    """Draw one half of a link, from its end to its middle, with the mark at that end."""
    u = (mid - end) / np.linalg.norm(mid - end)
    start = end + u * {CIRCLE: 0.2, ARROW: 0.16, TAIL: 0.0}[mark]
    ax.plot(*zip(start, mid), color=color, lw=1.6 if mark == CIRCLE else 2.0, ls=(0, (1.3, 0.8)) if dotted else "-",
            zorder=1, solid_capstyle="butt", dash_capstyle="butt")
    if mark == CIRCLE:
        ax.plot(*(end + u * 0.1), "o", ms=5.5, mfc="white", mec="#555555", mew=1.3, zorder=5)
    elif mark == ARROW:
        ax.annotate("", xy=end, xytext=end + u * 0.22, zorder=3,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8, mutation_scale=11, shrinkA=0, shrinkB=0))


def link(ax, p, q, marks, truth):
    """Draw a link. Marks that match the truth are blue, wrong ones are red and dotted, and circles are gray."""
    mid = (p + q) / 2
    for end, i in ((p, 0), (q, 1)):
        wrong = marks[i] not in (CIRCLE, truth[i])
        color = OPEN if marks[i] == CIRCLE else WRONG if wrong else RIGHT
        half(ax, end, mid, marks[i], color, dotted=wrong)


def boxes(ax):
    for v, (x, y) in enumerate(POS):
        ax.add_patch(plt.Rectangle((x - W / 2, y - H / 2), W, H, fc="#F3F3F3", ec="#6B6B6B", lw=0.8, zorder=2))
        ax.text(x, y, NAMES[v], ha="center", va="center", fontsize=8, linespacing=0.95, zorder=4)


def heading(ax, title, text, result=None, color=None):
    ax.text(-0.75, top + 1.3, title, fontsize=9, fontweight="bold", va="center")
    ax.text(-0.75, top + 0.92, text, fontsize=8, va="center")
    if result:
        ax.text(-0.75, top + 0.54, result, fontsize=8, va="center", color=color)


logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams.update({"font.size": 8, "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
fig, axes = plt.subplots(3, 2, figsize=(6.5, 5.1), gridspec_kw={"wspace": 0.08, "hspace": 0.04})
top = 1.6 + H / 2
links = {tuple(sorted(e)) for e in EDGES}
true = true_marks(links)
KEY = [((TAIL, ARROW), (TAIL, ARROW), "the plain end affects the arrowhead end"),
       ((TAIL, TAIL), (TAIL, TAIL), "each affects the other (a loop)"),
       ((CIRCLE, CIRCLE), (TAIL, TAIL), "linked, but FCI can't tell which way"),
       ((TAIL, ARROW), (ARROW, TAIL), "red and dotted: the mark is wrong")]
for i, ax in enumerate(axes.flat):
    ax.set_xlim(-0.95, 5.95); ax.set_ylim(-H / 2 - 0.35, top + 1.6); ax.axis("off")
    if i == 0:
        boxes(ax)
        for e in links:
            link(ax, *ends_of(*e), true[e], true[e])
        heading(ax, "The truth", "An illustrative example, the same for every panel.")
    elif i <= 4:
        title, text, bg, assumed = PANELS[i - 1]
        boxes(ax)
        found = run(bg)
        assert set(found) == links, "FCI's links differ from the true ones"
        for e, marks in found.items():
            if e in assumed:
                ax.plot(*zip(*ends_of(*e)), color=HALO, lw=17, zorder=0.4, solid_capstyle="butt")
            link(ax, *ends_of(*e), marks, true[e])
        pairs = [(m, t) for e in links for m, t in zip(found[e], true[e]) if m != CIRCLE]
        wrong = sum(m != t for m, t in pairs)
        heading(ax, title, text, f"FCI sets {len(pairs)} of 10 marks, {wrong} wrong", WRONG if wrong else RIGHT)
        print(f"{title}: set {len(pairs)}, wrong {wrong}")
    else:
        ax.text(-0.75, top + 1.3, "How to read the marks", fontsize=9, fontweight="bold", va="center")
        for k in range(5):
            y = top + 0.75 - 0.52 * k
            p, q = np.array([-0.7, y]), np.array([0.6, y])
            if k < 4:
                link(ax, p, q, *KEY[k][:2])
            else:
                ax.plot(*zip(p, q), color=HALO, lw=11, solid_capstyle="butt")
            ax.text(0.85, y, KEY[k][2] if k < 4 else "where the assumption was made", fontsize=8, va="center")
fig.savefig(OUT)
print("wrote", OUT.name)
