"""Grid runner for the oracle study.

One record per graph, written as JSON lines so a long run can stop and resume.
Notebooks read the file into pandas and write Parquet; the package itself stays
NumPy-only.

Seeds come from the cell's own settings, not its position in the grid, so a
cell gives the same graphs whatever else the grid holds.
"""
from __future__ import annotations

import json
import time
import zlib
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Iterator

import numpy as np

from .check import check
from .fci import fci
from .generate import design_cells, random_graph
from .oracle import Oracle
from .sigma_mag import missed_colliders, sigma_mag, validate

BASE_SEED = 20261220


@dataclass(frozen=True)
class Cell:
    n_obs: int
    cycles: str
    n_latent: int
    selection: str
    degree: float

    @property
    def key(self) -> str:
        return f"n{self.n_obs}|{self.cycles}|L{self.n_latent}|{self.selection}|d{self.degree:g}"

    def rng(self, k: int, base_seed: int = BASE_SEED) -> np.random.Generator:
        return np.random.default_rng([base_seed, zlib.crc32(self.key.encode()), k])


def grid(n_obs=(5, 7, 10), n_latent=(0, 1, 3), degree=(2.0, 3.0)) -> list[Cell]:
    """Every supported cell of the design."""
    return [
        Cell(n, c, L, s, d)
        for n, L, d in product(n_obs, n_latent, degree)
        for c, s in design_cells()
    ]


def run_graph(
    cell: Cell,
    k: int,
    *,
    base_seed: int = BASE_SEED,
    selection_rules: bool = True,
    complete_rules: bool = True,
    validate_mag: bool = True,
    max_mag_queries: int | None = 2000,
    oracle_kind: str = "sigma",
) -> dict:
    """Generate graph k of a cell, run FCI with the oracle, and check it.

    ``oracle_kind="d"`` answers with d-separation instead, the independence
    model of linear cyclic SCMs, which is not sigma-faithful.
    """
    g = random_graph(cell.rng(k, base_seed), cell.n_obs, cell.cycles, cell.n_latent, cell.selection, cell.degree)
    oracle = Oracle(g, kind=oracle_kind)
    t0 = time.perf_counter()
    pag = fci(g.observed, oracle, selection_rules=selection_rules, complete_rules=complete_rules)
    seconds = time.perf_counter() - t0
    rep = check(pag, g, oracle)
    mag = sigma_mag(g, Oracle(g))
    record = {
        "cell": cell.key,
        **asdict(cell),
        "k": k,
        "base_seed": base_seed,
        "oracle_kind": oracle_kind,
        "selection_rules": selection_rules,
        "complete_rules": complete_rules,
        "selection_realized": g.meta["selection_realized"],
        "n_cycles": len(g.cycles()),
        "largest_cycle": max((len(c) for c in g.cycles()), default=1),
        "fci_seconds": round(seconds, 5),
        "oracle_calls": oracle.calls,
        "conflicts": pag.meta["conflicts"],
        "rules_fired": pag.meta["rules_fired"],
        **rep.summary(),
        "sound": rep.sound,
        "missed_colliders": missed_colliders(pag, mag),
        "mag_undirected": int(sum(1 for _, _, ma, mb in mag.edges() if ma == mb == 3)),
    }
    if validate_mag and oracle_kind == "sigma":
        v = validate(mag, oracle, max_queries=max_mag_queries, rng=np.random.default_rng(k))
        record.update({f"mag_{key}": val for key, val in v.items()})
    if not rep.sound or record.get("mag_m_vs_sigma", 0) or record["conflicts"]:
        record["graph"] = g.to_dict()
        record["pag"] = pag.to_dict()
        record["violations"] = [vars(v) for v in rep.violations]
    return record


def run_grid(
    path: str | Path,
    cells: list[Cell] | None = None,
    graphs_per_cell: int = 200,
    *,
    time_budget: float | None = None,
    **kwargs,
) -> Iterator[dict]:
    """Run every cell, appending records to ``path``; cells already complete are skipped.

    ``time_budget`` (seconds) stops cleanly between graphs, so a run can be split
    across sessions.
    """
    path = Path(path)
    done: dict[str, set[int]] = {}
    if path.exists():
        with path.open() as f:
            for line in f:
                r = json.loads(line)
                done.setdefault(r["cell"], set()).add(r["k"])
    start = time.perf_counter()
    cells = cells if cells is not None else grid()
    with path.open("a") as f:
        for cell in cells:
            have = done.get(cell.key, set())
            for k in range(graphs_per_cell):
                if k in have:
                    continue
                if time_budget is not None and time.perf_counter() - start > time_budget:
                    return
                rec = run_graph(cell, k, **kwargs)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                yield rec
