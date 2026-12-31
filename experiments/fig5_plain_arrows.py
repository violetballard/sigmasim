"""Plain-arrow version of Figure 5, for talks and teaching: one true graph, and what FCI concludes under correct and wrong assumptions about it.

FCI's output is drawn as ordinary cause and effect: an arrow where FCI says one variable affects the
other, two arrows for a loop, and "?" where it cannot tell. The example has a loop and a context that
the system feeds, and no selection, so every tail or arrowhead is a plain claim about cause.
FCI gets exact sigma-separation answers, so every error comes from the assumption.
Run from the repository root:
    python experiments/fig5_plain_arrows.py [OUTPUT.png]
Writes outputs/figures/fig5_plain_arrows.png.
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

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs" / "figures" / "fig5_plain_arrows.png"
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
    """For each link, does a affect b and does b affect a: True, False, or None when FCI cannot tell."""
    p = fci(G.observed, Oracle(G), background=bg)
    say = {CIRCLE: None, TAIL: True, ARROW: False}
    return {(a, b): (say[int(p.amat[b, a])], say[int(p.amat[a, b])])
            for a in range(5) for b in range(a + 1, 5) if p.amat[a, b] != NONE}


def ends_of(a, b, side=0.0):
    p, q = np.array(POS[a], float), np.array(POS[b], float)
    d = q - p
    t = min(W / 2 / abs(d[0]) if d[0] else 9, H / 2 / abs(d[1]) if d[1] else 9)
    u = d / np.linalg.norm(d)
    s = np.array([u[1], -u[0]]) * side
    return p + d * t + u * 0.05 + s, q - d * t - u * 0.05 + s


def arrow(ax, p, q, c, ls="-", cross=False, lw=1.7):
    u = (q - p) / np.linalg.norm(q - p)
    ax.plot(*zip(p, q - u * 0.16), color=c, lw=lw, ls=ls, zorder=1, solid_capstyle="butt")
    ax.annotate("", xy=q, xytext=q - u * 0.22, zorder=3,
                arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, mutation_scale=11, shrinkA=0, shrinkB=0))
    if cross:
        ax.plot(*((p + q) / 2 - u * 0.1), "x", ms=5.5, color=c, mew=1.7, zorder=5)


def unknown(ax, p, q):
    ax.plot(*zip(p, q), color=OPEN, lw=1.3, zorder=1)
    ax.text(*((p + q) / 2), "?", fontsize=10, fontweight="bold", color="#555555", ha="center", va="center", zorder=5,
            bbox=dict(boxstyle="circle,pad=0.12", fc="white", ec="none"))


def boxes(ax):
    for v, (x, y) in enumerate(POS):
        ax.add_patch(plt.Rectangle((x - W / 2, y - H / 2), W, H, fc="#F3F3F3", ec="#6B6B6B", lw=0.8, zorder=2))
        ax.text(x, y, NAMES[v], ha="center", va="center", fontsize=8, linespacing=0.95, zorder=4)


def draw(ax, links, assumed):
    decided = wrong = 0
    for (a, b), (ab, ba) in links.items():
        if (a, b) in assumed:
            ax.plot(*zip(*ends_of(a, b)), color=HALO, lw=17, zorder=0.4, solid_capstyle="butt")
        if ab is None and ba is None:
            unknown(ax, *ends_of(a, b))
            continue
        assert ab is not None and ba is not None, "half-decided link: needs its own symbol"
        true_ab, true_ba = b in reach[a], a in reach[b]
        decided += 1
        wrong += (ab, ba) != (true_ab, true_ba)
        if true_ab and true_ba:  # a real loop: draw both directions, dotted red where FCI ruled one out
            for x, y, yes in ((a, b, ab), (b, a, ba)):
                arrow(ax, *ends_of(x, y, 0.22), RIGHT if yes else WRONG, "-" if yes else (0, (1.2, 1)), cross=not yes)
        else:
            x, y = (a, b) if ab else (b, a)
            ok = (x, y) == ((a, b) if true_ab else (b, a))
            arrow(ax, *ends_of(x, y), RIGHT if ok else WRONG, cross=not ok)
    return decided, wrong


reach = {v: {w for w in range(5) if w != v and v in G.ancestors({w})} for v in range(5)}
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams.update({"font.size": 8, "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
fig, axes = plt.subplots(3, 2, figsize=(6.5, 5.1), gridspec_kw={"wspace": 0.08, "hspace": 0.04})
top = 1.6 + H / 2
for i, ax in enumerate(axes.flat):
    ax.set_xlim(-0.95, 5.95); ax.set_ylim(-H / 2 - 0.35, top + 1.6); ax.axis("off")
    if i == 0:
        boxes(ax)
        for a, b in EDGES:
            arrow(ax, *ends_of(a, b, 0.22 if (b, a) in EDGES else 0), "black")
        ax.text(-0.75, top + 1.3, "The truth", fontsize=9, fontweight="bold", va="center")
        ax.text(-0.75, top + 0.92, "An illustrative example, the same for every panel.", fontsize=8, va="center")
    elif i <= 4:
        title, text, bg, assumed = PANELS[i - 1]
        boxes(ax)
        d, w = draw(ax, run(bg), assumed)
        ax.text(-0.75, top + 1.3, title, fontsize=9, fontweight="bold", va="center")
        ax.text(-0.75, top + 0.92, text, fontsize=8, va="center")
        ax.text(-0.75, top + 0.54, f"FCI decides {d} of 5 links, {w} wrong", fontsize=8, va="center", color=WRONG if w else RIGHT)
        print(f"{title}: decided {d}, wrong {w}")
    else:
        ax.text(-0.75, top + 1.3, "How to read the FCI panels", fontsize=9, fontweight="bold", va="center")
        for k, (what, words) in enumerate((("right", "FCI says this causes that, and it's right"),
                                           ("wrong", "FCI has the direction backwards"),
                                           ("missed", "a real effect that FCI rules out"),
                                           ("open", "linked, but FCI can't tell which way"),
                                           ("halo", "where the assumption was made"))):
            y = top + 0.75 - 0.52 * k
            p, q = np.array([-0.7, y]), np.array([0.6, y])
            if what == "open":
                unknown(ax, p, q)
            elif what == "halo":
                ax.plot(*zip(p, q), color=HALO, lw=11, solid_capstyle="butt")
            else:
                arrow(ax, p, q, RIGHT if what == "right" else WRONG, (0, (1.2, 1)) if what == "missed" else "-", cross=what != "right")
            ax.text(0.85, y, words, fontsize=8, va="center")
fig.savefig(OUT)
print("wrote", OUT.name)
