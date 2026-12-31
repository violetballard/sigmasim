"""Graphviz DOT text for graphs and PAGs.

Returns DOT source only, so the package needs no Graphviz install. Notebooks
render it with the ``graphviz`` Python package or the ``dot`` command.

* Generating graph: observed nodes as circles, latent nodes dashed, selection
  nodes as double squares; each strongly connected component sits in a shaded
  cluster so cycles read at a glance.
* PAG or sigma-MAG: circle, arrowhead and tail marks drawn exactly; marks named
  in ``highlight`` (pairs (a, b) meaning the mark at b) are drawn in red.
"""
from __future__ import annotations

from .graph import LATENT, SELECTION, Graph
from .pag import ARROW, CIRCLE, PAG, TAIL

_HEAD = {ARROW: "normal", CIRCLE: "odot", TAIL: "none"}


def _node_attrs(role: str) -> str:
    if role == LATENT:
        return 'shape=circle style=dashed fontcolor="#666666"'
    if role == SELECTION:
        return "shape=doublecircle"
    return "shape=circle"


def graph_dot(g: Graph, title: str = "") -> str:
    lines = ["digraph G {", '  graph [rankdir=LR fontname="Helvetica" labelloc=t];',
             '  node [fontname="Helvetica" fontsize=11];']
    if title:
        lines.append(f'  label="{title}";')
    for k, comp in enumerate(c for c in g.components() if len(c) > 1):
        lines.append(f'  subgraph cluster_{k} {{ style=filled color="#eeeeee"; label="cycle";')
        for v in sorted(comp):
            lines.append(f'    n{v} [label="{g.name(v)}" {_node_attrs(g.roles[v])}];')
        lines.append("  }")
    in_cycle = {v for c in g.components() if len(c) > 1 for v in c}
    for v in range(g.n):
        if v not in in_cycle:
            label = ("S" if g.roles[v] == SELECTION else "L" if g.roles[v] == LATENT else "") + g.name(v)
            lines.append(f'  n{v} [label="{label}" {_node_attrs(g.roles[v])}];')
    for a, b in sorted(g.directed):
        style = " style=dashed" if g.roles[a] == LATENT else ""
        lines.append(f"  n{a} -> n{b}[{style.strip()}];")
    for e in sorted(sorted(x) for x in g.bidirected):
        lines.append(f"  n{e[0]} -> n{e[1]} [dir=both];")
    lines.append("}")
    return "\n".join(lines)


def pag_dot(p: PAG, title: str = "", highlight: set[tuple[int, int]] = frozenset()) -> str:
    lines = ["digraph P {", '  graph [rankdir=LR fontname="Helvetica" labelloc=t];',
             '  node [fontname="Helvetica" fontsize=11 shape=circle];']
    if title:
        lines.append(f'  label="{title}";')
    for v in p.nodes:
        lines.append(f'  n{v} [label="{v}"];')
    for a, b, mark_a, mark_b in p.edges():
        red = (a, b) in highlight or (b, a) in highlight
        color = ' color="#c0392b" penwidth=2' if red else ""
        lines.append(f"  n{a} -> n{b} [dir=both arrowtail={_HEAD[mark_a]} arrowhead={_HEAD[mark_b]}{color}];")
    lines.append("}")
    return "\n".join(lines)
