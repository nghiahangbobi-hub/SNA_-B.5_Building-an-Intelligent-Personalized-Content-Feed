"""Measure SNA on the exact scoring snapshots used by the THG-Rec graph configurations."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import gc
import json
from pathlib import Path

import networkx as nx
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import normalized_mutual_info_score

from scripts.run_baselines import fingerprint
from src.data_loader.mind_reader import read_behaviors
from src.data_loader.temporal_split import TEST_START, VALIDATION_START, global_temporal_split
from src.graphs.mind_graph import (
    active_node_types, build_snapshots, read_news_content, select_edges, summarize_snapshots,
)

GRAPHS = ("G1", "G2", "G3", "G5")


def projection(snapshot, graph, phase="score"):
    """Simple undirected binary projection, retaining every active model node and its isolates."""
    types = active_node_types(graph)
    offsets, size = {}, 0
    for kind in types:
        offsets[kind] = size
        size += len(snapshot.nodes[kind])
    selected = select_edges(getattr(snapshot, phase), graph)
    sources, destinations = [], []
    for (source_type, _, destination_type), edges in selected.items():
        sources.append(edges[0] + offsets[source_type])
        destinations.append(edges[1] + offsets[destination_type])
    src, dst = np.concatenate(sources), np.concatenate(destinations)
    matrix = sparse.coo_matrix((np.ones(len(src), dtype=bool), (src, dst)), shape=(size, size)).tocsr()
    matrix = matrix.maximum(matrix.T)
    matrix.setdiag(False)
    matrix.eliminate_zeros()
    matrix.sort_indices()
    return matrix, types, offsets


def analyze(snapshot, graph, content, *, split, community_seed=42):
    adjacency, types, offsets = projection(snapshot, graph)
    degree = np.diff(adjacency.indptr)
    n = adjacency.shape[0]
    edge_count = int(adjacency.nnz // 2)
    components, membership = connected_components(adjacency, directed=False)
    component_sizes = np.bincount(membership)
    projected = nx.from_scipy_sparse_array(adjacency, create_using=nx.Graph)
    if edge_count:
        communities = nx.community.louvain_communities(projected, weight=None, seed=community_seed)
        modularity = nx.community.modularity(projected, communities, weight=None)
    else:
        communities = [{node} for node in range(n)]
        modularity = None
    community_ids = np.empty(n, dtype=np.int64)
    for index, community in enumerate(communities):
        community_ids[list(community)] = index
    news_offset = offsets["news"]
    labeled_news = [(news_offset + index, content[news_id].category)
                    for index, news_id in enumerate(snapshot.nodes["news"])
                    if content[news_id].category]
    connected_news = [(index, category) for index, category in labeled_news if degree[index] > 0]

    def nmi(news):
        if not news:
            return None
        return float(normalized_mutual_info_score(
            [category for _, category in news], [int(community_ids[index]) for index, _ in news],
        ))

    summary = {
        "split": split, "graph": graph, "phase": "score", "cutoff": snapshot.cutoff.isoformat(),
        "nodes": n, "undirected_edges": edge_count, "isolated_nodes": int((degree == 0).sum()),
        "density": 2 * edge_count / (n * (n - 1)) if n > 1 else 0.0,
        "average_degree": float(degree.mean()) if n else 0.0,
        "connected_components": int(components), "largest_component_nodes": int(component_sizes.max()),
        "largest_component_share": float(component_sizes.max() / n),
        "louvain_communities": len(communities), "louvain_modularity": modularity,
        "nmi_all_labeled_news": nmi(labeled_news), "nmi_connected_labeled_news": nmi(connected_news),
        "labeled_news": len(labeled_news), "connected_labeled_news": len(connected_news),
        "community_seed": community_seed,
    }
    histograms = []
    for kind in types:
        start = offsets[kind]
        values = degree[start:start + len(snapshot.nodes[kind])]
        summary[f"nodes_{kind}"] = len(values)
        for value, count in sorted(Counter(values.tolist()).items()):
            histograms.append(dict(split=split, graph=graph, phase="score", node_type=kind,
                                   degree=value, node_count=count))
    del projected, communities, adjacency
    gc.collect()
    return summary, histograms


def save_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = args.output_dir / "manifest.json"
    manifest = {
        "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
        "projection": "undirected binary; reverse and repeated edges collapsed; self loops removed",
        "node_policy": "all active node types and every node in each type, including isolates",
        "phase": "score", "graphs": list(GRAPHS), "community_seed": args.community_seed,
        "inputs": [fingerprint(Path(path)) for path in
                   (args.train_behaviors, args.dev_behaviors, *args.news)],
        "code": [fingerprint(Path(__file__)),
                 fingerprint(Path(__file__).resolve().parents[1] / "src/graphs/mind_graph.py")],
        "networkx_version": nx.__version__, "completed_graphs": [],
    }

    def save_manifest():
        manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    save_manifest()
    try:
        data = global_temporal_split(
            read_behaviors(args.train_behaviors, source="MINDsmall_train"),
            read_behaviors(args.dev_behaviors, source="MINDsmall_dev"),
        )
        content = read_news_content(args.news)
        summaries, histograms, coverage = [], [], {}
        for split, source, cutoff in (("validation", data.train, VALIDATION_START),
                                     ("test", data.final_train(), TEST_START)):
            rows = getattr(data, split)
            snapshots = build_snapshots(source, rows, content, cutoff=cutoff)
            for graph in GRAPHS:
                print(f"SNA {split}/{graph}", flush=True)
                model = summarize_snapshots(snapshots, rows, graph)
                summary, histogram = analyze(snapshots, graph, content, split=split,
                                              community_seed=args.community_seed)
                assert summary["nodes"] == sum(model["nodes"].values())
                summaries.append(summary)
                histograms.extend(histogram)
                coverage[f"{split}/{graph}"] = model
                save_csv(args.output_dir / "summary.csv", summaries)
                save_csv(args.output_dir / "degree_distribution.csv", histograms)
                (args.output_dir / "model_graphs.json").write_text(
                    json.dumps(coverage, indent=2, allow_nan=False) + "\n", encoding="utf-8",
                )
                manifest["completed_graphs"].append(f"{split}/{graph}")
                save_manifest()
                print(json.dumps(summary), flush=True)
            del snapshots
            gc.collect()
        manifest.update(status="completed", finished_utc=datetime.now(timezone.utc).isoformat(),
                        artifacts=[fingerprint(args.output_dir / name) for name in
                                   ("summary.csv", "degree_distribution.csv", "model_graphs.json")])
        save_manifest()
    except Exception as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        save_manifest()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-behaviors", type=Path, default=Path("data/raw/train/behaviors.tsv"))
    parser.add_argument("--dev-behaviors", type=Path, default=Path("data/raw/dev/behaviors.tsv"))
    parser.add_argument("--news", nargs="+", type=Path,
                        default=[Path("data/raw/train/news.tsv"), Path("data/raw/dev/news.tsv")])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--community-seed", type=int, default=42)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("--output-dir must be new")
    if args.community_seed < 0:
        parser.error("--community-seed must be nonnegative")
    run(args)


if __name__ == "__main__":
    main()

