"""Build THG-Rec snapshots for validation and test; write label-free statistics as JSON.

Fails unless every evaluation user and candidate has a node (coverage 1).
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.run_baselines import fingerprint
from src.data_loader.mind_reader import read_behaviors
from src.data_loader.temporal_split import TEST_START, VALIDATION_START, global_temporal_split
from src.graphs.mind_graph import E3_GRAPHS, GRAPH_CONFIGS, build_snapshots, read_news_content, summarize_snapshots


def build_summary(*, train_path, dev_path, news_paths, graphs, r4_top_k=10, min_entity_confidence=0.0) -> dict:
    partitions = global_temporal_split(read_behaviors(train_path, source="MINDsmall_train"),
                                       read_behaviors(dev_path, source="MINDsmall_dev"))
    content = read_news_content(news_paths)
    root = Path(__file__).resolve().parents[1]
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": [fingerprint(Path(p)) for p in (train_path, dev_path, *news_paths)],
        "code_sha256": {name: fingerprint(root / name)["sha256"] for name in
                        ("src/graphs/mind_graph.py", "scripts/build_graph_snapshots.py")},
        "r4_top_k": r4_top_k, "min_entity_confidence": min_entity_confidence, "splits": {},
    }
    for split, source, cutoff in (("validation", partitions.train, VALIDATION_START),
                                  ("test", partitions.final_train(), TEST_START)):
        rows = getattr(partitions, split)
        snapshots = build_snapshots(source, rows, content, cutoff=cutoff, r4_top_k=r4_top_k,
                                    min_entity_confidence=min_entity_confidence)
        per_graph = {graph: summarize_snapshots(snapshots, rows, graph) for graph in graphs}
        coverage = next(iter(per_graph.values()))["coverage"]
        if coverage["eval_user_node_rate"] != 1 or coverage["eval_candidate_node_rate"] != 1:
            raise ValueError(f"{split}: evaluation coverage below 1: {coverage}")
        summary["splits"][split] = {"cutoff": cutoff.isoformat(), "coverage": coverage,
                                    "graphs": per_graph}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-behaviors", type=Path, default=Path("data/raw/train/behaviors.tsv"))
    parser.add_argument("--dev-behaviors", type=Path, default=Path("data/raw/dev/behaviors.tsv"))
    parser.add_argument("--news", nargs="+", default=["data/raw/train/news.tsv", "data/raw/dev/news.tsv"])
    parser.add_argument("--graphs", nargs="+", choices=[g for g in GRAPH_CONFIGS if g != "G0"],
                        default=[g for g in E3_GRAPHS if g != "G0"])
    parser.add_argument("--r4-top-k", type=int, default=10)
    parser.add_argument("--min-entity-confidence", type=float, default=0.0)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new file")
    summary = build_summary(train_path=args.train_behaviors, dev_path=args.dev_behaviors,
                            news_paths=args.news, graphs=args.graphs, r4_top_k=args.r4_top_k,
                            min_entity_confidence=args.min_entity_confidence)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    for split, item in summary["splits"].items():
        print(f"{split}: {json.dumps(item['coverage'])}")


if __name__ == "__main__":
    main()
