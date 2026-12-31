import itertools

import networkx as nx
import numpy as np

from sigmasim import Graph


def random_digraph(rng, n, p, cyclic=True):
    edges = set()
    for a, b in itertools.permutations(range(n), 2):
        if (cyclic or a < b) and rng.random() < p:
            edges.add((a, b))
    return Graph.from_edges(n, edges)


def to_networkx(g):
    """Directed graph for networkx; each bidirected edge becomes a latent parent."""
    G = nx.DiGraph()
    G.add_nodes_from(range(g.n))
    G.add_edges_from(g.directed)
    k = g.n
    for e in g.bidirected:
        a, b = sorted(e)
        G.add_edges_from([(k, a), (k, b)])
        k += 1
    return G


def random_queries(rng, n, count):
    for _ in range(count):
        x, y = (int(v) for v in rng.choice(n, 2, replace=False))
        rest = [v for v in range(n) if v not in (x, y)]
        k = int(rng.integers(0, len(rest) + 1))
        z = set(int(v) for v in rng.choice(rest, k, replace=False)) if k else set()
        yield x, y, z
