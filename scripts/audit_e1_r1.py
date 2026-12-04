"""Measure how many MIND test candidates have a direct R1 edge under E1."""

import argparse
from pathlib import Path

import numpy as np

from scripts.neural_e1 import experiment_rows
from scripts.run_baselines import write_csv
from src.graphs.mind_graph import build_e1_snapshots, build_snapshots, read_news_content


def audit(args):
    data = experiment_rows(args)
    content = read_news_content(args.news)
    clean = build_snapshots(data.source, data.evaluation, content, cutoff=data.cutoff)
    static = build_e1_snapshots(data.source, data.evaluation, content, protocol=args.protocol,
                                cutoff=data.cutoff, all_rows=data.all_rows)
    relation = ("user", "clicked", "news")
    if clean.nodes != static.nodes or not np.array_equal(clean.train[relation], static.train[relation]):
        raise ValueError("clean and static graphs must have the same nodes and training R1 edges")
    size = len(clean.nodes["news"])
    users, news = clean.indices["user"], clean.indices["news"]
    candidates = np.fromiter(
        (users[row.user_id] * size + news[item] for row in data.evaluation for item in row.candidate_ids),
        dtype=np.int64,
    )
    labels = np.fromiter((label for row in data.evaluation for label in row.labels), dtype=np.bool_)
    rows = []
    for protocol, snapshot in (("gts_clean", clean), ("gts_static", static)):
        sources, destinations = snapshot.score[relation]
        exposed = np.isin(candidates, sources * size + destinations)
        for label in (True, False):
            cohort = labels == label
            total, connected = int(cohort.sum()), int(exposed[cohort].sum())
            rows.append({
                "protocol": protocol, "test_impressions": len(data.evaluation),
                "candidate_label": int(label), "candidates": total, "candidates_with_r1": connected,
                "share": connected / total if total else None,
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-behaviors", type=Path, default=Path("data/raw/train/behaviors.tsv"))
    parser.add_argument("--dev-behaviors", type=Path, default=Path("data/raw/dev/behaviors.tsv"))
    parser.add_argument("--news", nargs="+", type=Path, default=[
        Path("data/raw/train/news.tsv"), Path("data/raw/dev/news.tsv"),
    ])
    parser.add_argument("--output", type=Path, required=True)
    parser.set_defaults(protocol="gts_static", split="test")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be new")
    rows = audit(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()

