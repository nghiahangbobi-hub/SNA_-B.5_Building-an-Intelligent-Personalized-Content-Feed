"""Collect THG-Rec run directories into the E3 table: mean and sample std over seeds."""

import argparse
import csv
from collections import defaultdict
import json
from math import fsum, sqrt
from pathlib import Path

METRICS = ("auc", "mrr", "ndcg@5", "ndcg@10")


def read_run(directory: Path) -> dict:
    provenance = json.loads((directory / "model_provenance.json").read_text(encoding="utf-8"))
    manifest = json.loads((directory / "metrics/manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "completed":
        raise ValueError(f"{directory}: evaluation did not complete")
    with (directory / "metrics/overall.csv").open(encoding="utf-8", newline="") as handle:
        overall = {row["metric"]: float(row["mean"]) for row in csv.DictReader(handle)}
    if set(overall) != set(METRICS):
        raise ValueError(f"{directory}: unexpected metrics {sorted(overall)}")
    config = provenance["model_config"]
    return {"run": directory.as_posix(), "graph": config["graph"], "encoder": config["encoder"],
            "split": manifest["split"], "seed": provenance["seed"], "epochs": config["epochs"],
            "chosen_epoch": config["chosen_epoch"], **overall}


def aggregate(runs: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for run in runs:
        groups[(run["split"], run["graph"], run["encoder"])].append(run)
    rows = []
    for (split, graph, encoder), members in sorted(groups.items()):
        seeds = sorted(m["seed"] for m in members)
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"{split}/{graph}/{encoder}: duplicate seeds {seeds}")
        row = {"split": split, "graph": graph, "encoder": encoder, "seeds": " ".join(map(str, seeds))}
        for metric in METRICS:
            values = [m[metric] for m in members]
            mean = fsum(values) / len(values)
            std = sqrt(fsum((v - mean) ** 2 for v in values) / (len(values) - 1)) if len(values) > 1 else None
            row[f"{metric}_mean"], row[f"{metric}_std"] = mean, std
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def markdown(rows: list[dict]) -> str:
    lines = ["| Split | Graph | Encoder | Seeds | " + " | ".join(METRICS) + " |",
             "|---|---|---|---|" + "---:|" * len(METRICS)]
    for row in rows:
        cells = []
        for metric in METRICS:
            mean, std = row[f"{metric}_mean"], row[f"{metric}_std"]
            cells.append(f"{mean:.4f}" + ("" if std is None else f" ± {std:.4f}"))
        lines.append(f"| {row['split']} | {row['graph']} | {row['encoder']} | {row['seeds']} | "
                     + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="run directories of scripts.run_thg_rec")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("--output-dir must be new")
    runs = [read_run(directory) for directory in args.runs]
    summary = aggregate(runs)
    args.output_dir.mkdir(parents=True)
    write_csv(args.output_dir / "runs.csv", runs)
    write_csv(args.output_dir / "summary.csv", summary)
    table = markdown(summary)
    (args.output_dir / "summary.md").write_text(table, encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
