"""Context variables for Joint Causal Inference (Mooij, Magliacane and Claassen, 2020).

A context is an observed, exogenous regime indicator: a root node with binary
values that shifts one or more system variables. Contexts drawn independently
of everything else satisfy JCI Assumptions 1 (no system variable causes a
context) and 2 (no confounding between contexts and system), and FCI-JCI's
JCI123 setting treats them as one jointly designed set.

``add_contexts`` appends contexts to a generated graph; ``jci_sample`` draws
data with the contexts as Bernoulli(0.5) values.

``jci_background`` turns JCI's assumptions into background marks for ``fci``,
as FCI-JCI does. Under selection the marks mean ancestry of the edge's other
end *or of S* (Yao and Mooij, 2025, Definition 5), so JCI1's arrowhead at a
system variable X on an edge with a context holds only when X is not an
ancestor of a selection variable. pcalg's FCI-JCI refuses selectionBias=TRUE.
``jci_background(..., not_selection_ancestors=...)`` asserts the arrowhead only
for the system variables the analyst knows do not drive selection, which is
knowledge that comes from how the data were collected, not from the data.
``jci_truth`` reads off which assertions are true in a graph's sigma-MAG.
"""
from __future__ import annotations

import numpy as np

from .graph import OBSERVED, Graph
from .oracle import Oracle
from .pag import ARROW, NONE, TAIL
from .scm import SCM, _solve
from .sigma_mag import sigma_mag


def add_contexts(g: Graph, rng: np.random.Generator, n_contexts: int = 2, targets_per_context: int = 1,
                 target_loop_first: bool = True) -> Graph:
    """Append context nodes with edges into system variables.

    With ``target_loop_first``, the first context targets a loop member when the
    graph has one, which is the regime shift that should reveal feedback.
    """
    roles = list(g.roles)
    directed = set(g.directed)
    system = g.observed
    in_loop = sorted({v for c in g.cycles() for v in c} & set(system))
    contexts = []
    for i in range(n_contexts):
        c = len(roles)
        roles.append(OBSERVED)
        contexts.append(c)
        if i == 0 and target_loop_first and in_loop:
            targets = [int(rng.choice(in_loop))]
            others = [v for v in system if v not in targets]
            targets += [int(v) for v in rng.choice(others, targets_per_context - 1, replace=False)]
        else:
            targets = [int(v) for v in rng.choice(system, targets_per_context, replace=False)]
        directed |= {(c, t) for t in targets}
    out = Graph(roles, directed, set(g.bidirected), None, dict(g.meta))
    out.meta["contexts"] = contexts
    out.meta["system"] = list(system)
    return out


def jci_sample(scm: SCM, n: int, rng: np.random.Generator, *, keep: float = 0.5) -> np.ndarray:
    """Rows over the observed nodes (system and contexts), contexts as 0/1."""
    g = scm.graph
    contexts = g.meta.get("contexts", [])
    obs = g.observed
    sel = g.selection

    def draw(m: int) -> np.ndarray:
        e = rng.standard_normal((m, g.n)) * scm.noise_sd
        for c in contexts:
            e[:, c] = rng.integers(0, 2, m)
        return _solve(scm, e)

    if not sel:
        return draw(n)[:, obs]
    pilot = draw(20000)
    cut = np.quantile(pilot[:, sel], 1 - keep, axis=0)
    rows, have = [], 0
    while have < n:
        x = draw(int(np.ceil((n - have) / keep * 1.2)) + 10)
        ok = np.all(x[:, sel] > cut, axis=1)
        rows.append(x[ok][:, obs])
        have += int(ok.sum())
    return np.vstack(rows)[:n]


def jci_background(contexts: list[int], system: list[int], assumption: str = "123",
                   not_selection_ancestors: set[int] | None = None) -> tuple[dict, list]:
    """Background marks and fixed adjacencies for ``fci`` (node ids).

    "1": arrowhead at X on every context - system edge C *-> X.
    "12": also a tail at C (C -> X).
    "123": also keep contexts mutually adjacent with arrowheads at both ends.
    With ``not_selection_ancestors`` set, the JCI1 arrowhead is asserted only
    for those system variables (the selection-aware variant). The JCI2 tail at
    the context still holds under selection when contexts share no latent
    causes (an inducing path out of a root context starts C -> v, and its first
    collider, or X itself, is a descendant of C that is an ancestor of X or S),
    so it is kept. The JCI3 arrowheads between contexts are dropped: selection
    makes contexts that both drive it adjacent with tails (C - D).
    """
    bg: dict = {}
    fixed: list = []
    aware = not_selection_ancestors is not None
    for c in contexts:
        for x in system:
            if not aware or x in not_selection_ancestors:
                bg[(c, x)] = ARROW
            if "2" in assumption:
                bg[(x, c)] = TAIL
    if "3" in assumption and not aware:
        for i, c in enumerate(contexts):
            for d in contexts[i + 1:]:
                bg[(c, d)] = ARROW
                bg[(d, c)] = ARROW
                fixed.append((c, d))
    return bg, fixed


def jci_truth(g: Graph, oracle: Oracle | None = None) -> dict:
    """Counts of JCI's assertions and how many hold in the sigma-MAG of g."""
    h = sigma_mag(g, oracle or Oracle(g))
    pos = {v: k for k, v in enumerate(h.nodes)}
    contexts, system = g.meta["contexts"], g.meta["system"]
    sel_anc = g.ancestors(set(g.selection)) if g.selection else set()
    out = {"cs_edges": 0, "jci1_arrow_true": 0, "jci2_tail_true": 0,
           "cc_pairs": 0, "cc_adjacent": 0, "jci3_bidirected_true": 0,
           "system_on_edges_not_sel_anc": 0}
    for c in contexts:
        for x in system:
            i, j = pos[c], pos[x]
            if h.amat[i, j] == NONE:
                continue
            out["cs_edges"] += 1
            out["jci1_arrow_true"] += int(h.amat[i, j] == ARROW)
            out["jci2_tail_true"] += int(h.amat[j, i] == TAIL)
            out["system_on_edges_not_sel_anc"] += int(x not in sel_anc)
    for a in range(len(contexts)):
        for b in range(a + 1, len(contexts)):
            i, j = pos[contexts[a]], pos[contexts[b]]
            out["cc_pairs"] += 1
            if h.amat[i, j] != NONE:
                out["cc_adjacent"] += 1
                out["jci3_bidirected_true"] += int(h.amat[i, j] == ARROW and h.amat[j, i] == ARROW)
    return out
