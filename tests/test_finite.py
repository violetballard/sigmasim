from sigmasim.finite import DataCell, run_data


def test_run_data_record_and_seeds():
    c = DataCell(6, "c3", 1, "on_cycle", 2.0, "tanh", 1000)
    a = run_data(c, 0)
    b = run_data(c, 0)
    for r in (a, b):
        r.pop("fci_seconds")
    assert a == b
    assert a["marks"] >= 0 and a["true_edges"] > 0


def test_sample_sizes_share_graphs():
    a = run_data(DataCell(6, "c3", 0, "none", 2.0, "linear", 500), 1)
    b = run_data(DataCell(6, "c3", 0, "none", 2.0, "linear", 5000), 1)
    assert a["true_edges"] == b["true_edges"]
