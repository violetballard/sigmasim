"""Seeded random graphs for the design grid.

Each call builds one graph for one design cell:

1. a random DAG over the observed nodes, edge probability set by the expected
   degree;
2. planted cycles: a chosen set of nodes is joined in order and closed by a
   back edge;
3. latent confounders, each a parent of two observed nodes;
4. selection nodes, each a sink whose parents follow the chosen placement.

The settings that were actually realized (for example a placement that had to
fall back because the graph had no cycle) are stored in ``graph.meta``.
"""
from __future__ import annotations

import numpy as np

from .graph import LATENT, OBSERVED, SELECTION, Graph

CYCLES = ("none", "c2", "c3", "two_disjoint", "two_shared")
# Longer single loops ("c5" to "c8") are accepted too, for the long-loop questions;
# they are left out of the default design grid.


def _single_length(cycles: str) -> int | None:
    if cycles.startswith("c") and cycles[1:].isdigit() and int(cycles[1:]) >= 2:
        return int(cycles[1:])
    return None
SELECTIONS = ("none", "random1", "random2", "on_cycle", "downstream", "two_cycles", "cycle_and_acyclic")


def supported(cycles: str, selection: str) -> bool:
    """Whether a selection placement makes sense for a cycle structure.

    Placements tied to a cycle need a cycle; ``two_cycles`` needs two. Acyclic
    graphs take the random placements, which serve as the selection controls.
    """
    if selection in ("none", "random2"):
        return True
    if selection == "random1":
        return cycles == "none"
    if cycles == "none":
        return False
    if selection == "two_cycles":
        return cycles in ("two_disjoint", "two_shared")
    return True


def design_cells() -> list[tuple[str, str]]:
    """Every supported (cycles, selection) pair, in a fixed order."""
    return [(c, s) for c in CYCLES for s in SELECTIONS if supported(c, s)]


def _plant_cycle(edges: set, members: list[int]) -> None:
    """Join members in order and close the loop with a back edge."""
    for u, v in zip(members, members[1:]):
        edges.add((u, v))
    edges.add((members[-1], members[0]))


def random_graph(
    rng: np.random.Generator,
    n_obs: int = 7,
    cycles: str = "c3",
    n_latent: int = 1,
    selection: str = "on_cycle",
    degree: float = 2.0,
) -> Graph:
    if cycles not in CYCLES and _single_length(cycles) is None:
        raise ValueError(f"cycles must be one of {CYCLES} or 'c<length>'")
    if (_single_length(cycles) or 0) > n_obs:
        raise ValueError("a loop cannot be longer than the number of observed variables")
    if selection not in SELECTIONS:
        raise ValueError(f"selection must be one of {SELECTIONS}")
    if not supported(cycles, selection):
        raise ValueError(f"selection {selection!r} is not supported with cycles {cycles!r}")
    order = list(rng.permutation(n_obs))
    p_edge = min(1.0, degree / max(1, n_obs - 1))
    edges: set[tuple[int, int]] = set()
    for i in range(n_obs):
        for j in range(i + 1, n_obs):
            if rng.random() < p_edge:
                edges.add((int(order[i]), int(order[j])))

    # cycles ---------------------------------------------------------------
    pos = {v: k for k, v in enumerate(order)}
    planted: list[list[int]] = []

    def pick(k: int, avoid: set[int] = frozenset(), must: int | None = None) -> list[int]:
        pool = [v for v in range(n_obs) if v not in avoid and v != must]
        chosen = list(rng.choice(pool, size=k - (must is not None), replace=False))
        if must is not None:
            chosen.append(must)
        return sorted((int(v) for v in chosen), key=lambda v: pos[v])

    if _single_length(cycles):
        planted.append(pick(_single_length(cycles)))
    elif cycles == "two_disjoint":
        first = pick(2)
        planted += [first, pick(3, avoid=set(first))]
    elif cycles == "two_shared":
        first = pick(3)
        shared = int(rng.choice(first))
        planted += [first, pick(3, avoid=set(first) - {shared}, must=shared)]
    for members in planted:
        _plant_cycle(edges, members)

    # latent confounders ----------------------------------------------------
    n = n_obs
    roles = [OBSERVED] * n_obs
    for _ in range(n_latent):
        a, b = (int(v) for v in rng.choice(n_obs, size=2, replace=False))
        roles.append(LATENT)
        edges |= {(n, a), (n, b)}
        n += 1

    # selection ---------------------------------------------------------------
    g0 = Graph(list(roles), set(edges))
    cyc = [sorted(c) for c in g0.cycles()]
    realized = selection
    parents: list[int] = []
    in_cycle = sorted({v for c in cyc for v in c})
    if selection == "random1":
        parents = [int(rng.integers(n_obs))]
    elif selection == "random2":
        parents = [int(v) for v in rng.choice(n_obs, 2, replace=False)]
    elif selection == "on_cycle":
        if in_cycle:
            parents = [int(rng.choice(in_cycle))]
        else:
            realized, parents = "random", [int(rng.integers(n_obs))]
    elif selection == "downstream":
        down = sorted((g0.descendants(in_cycle) - set(in_cycle)) & set(range(n_obs))) if in_cycle else []
        if down:
            parents = [int(rng.choice(down))]
        elif in_cycle:
            # give a cycle member an observed child outside the cycle
            outside = [v for v in range(n_obs) if v not in in_cycle]
            if outside:
                src, dst = int(rng.choice(in_cycle)), int(rng.choice(outside))
                edges.add((src, dst))
                parents = [dst]
            else:
                realized, parents = "on_cycle", [int(rng.choice(in_cycle))]
        else:
            realized, parents = "random", [int(rng.integers(n_obs))]
    elif selection == "two_cycles":
        if len(cyc) >= 2:
            parents = [int(rng.choice(cyc[0])), int(rng.choice(cyc[1]))]
        elif in_cycle:
            realized, parents = "on_cycle", [int(rng.choice(in_cycle))]
        else:
            realized, parents = "random", [int(v) for v in rng.choice(n_obs, 2, replace=False)]
    elif selection == "cycle_and_acyclic":
        outside = [v for v in range(n_obs) if v not in in_cycle]
        if in_cycle and outside:
            parents = [int(rng.choice(in_cycle)), int(rng.choice(outside))]
        else:
            realized, parents = "random", [int(v) for v in rng.choice(n_obs, 2, replace=False)]
    if selection != "none":
        roles.append(SELECTION)
        edges |= {(p, n) for p in sorted(set(parents))}
        n += 1

    g = Graph(roles, edges)
    g.meta = {
        "n_obs": n_obs,
        "cycles": cycles,
        "n_latent": n_latent,
        "selection": selection,
        "selection_realized": realized,
        "degree": degree,
        "planted": planted,
        "cycles_realized": [sorted(c) for c in g.cycles()],
    }
    return g
