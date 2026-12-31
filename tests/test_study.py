import json

from sigmasim.study import Cell, grid, run_graph, run_grid


def test_grid_size():
    assert len(grid()) == 25 * 3 * 3 * 2


def test_cell_seed_is_stable():
    c = Cell(6, "c3", 1, "on_cycle", 2.0)
    a, b = run_graph(c, 3), run_graph(c, 3)
    a.pop("fci_seconds"); b.pop("fci_seconds")
    assert a == b


def test_run_grid_resumes(tmp_path):
    path = tmp_path / "runs.jsonl"
    cells = [Cell(5, "c2", 0, "on_cycle", 2.0)]
    first = list(run_grid(path, cells, graphs_per_cell=3))
    again = list(run_grid(path, cells, graphs_per_cell=5))
    assert len(first) == 3 and len(again) == 2
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    assert sorted(r["k"] for r in lines) == [0, 1, 2, 3, 4]
