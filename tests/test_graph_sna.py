"""Check the SNA projection against small THG-Rec graphs with reverse edges and isolates."""

import numpy as np

from scripts.analyze_model_graphs import analyze, projection
from src.graphs.mind_graph import build_snapshots
from test_thg_graph import CONTENT, CUTOFF, EVAL, SOURCE


def test_projection_collapses_reverse_edges_and_retains_isolates():
    snapshots = build_snapshots(SOURCE, EVAL, CONTENT, cutoff=CUTOFF)
    matrix, types, offsets = projection(snapshots, "G1")
    assert types == ("user", "news")
    assert matrix.shape == (9, 9)
    assert matrix.nnz == 18
    assert (matrix != matrix.T).nnz == 0
    assert not matrix.diagonal().any()
    isolated_news = offsets["news"] + snapshots.indices["news"]["N4"]
    assert matrix[isolated_news].nnz == 0


def test_sna_histograms_cover_every_model_node_including_degree_zero():
    snapshots = build_snapshots(SOURCE, EVAL, CONTENT, cutoff=CUTOFF)
    summary, histogram = analyze(snapshots, "G2", CONTENT, split="validation")
    assert summary["nodes"] == 6 and summary["undirected_edges"] == 3
    assert summary["isolated_nodes"] == 2
    assert summary["connected_components"] == 3 and summary["largest_component_nodes"] == 4
    assert np.isclose(summary["density"], 0.2)
    assert summary["labeled_news"] == 5 and summary["connected_labeled_news"] == 4
    assert sum(row["node_count"] for row in histogram) == 6
    assert sum(row["degree"] * row["node_count"] for row in histogram) == 6
    assert next(row["node_count"] for row in histogram if row["degree"] == 0) == 2
    assert 0 <= summary["nmi_all_labeled_news"] <= 1
    assert 0 <= summary["nmi_connected_labeled_news"] <= 1

