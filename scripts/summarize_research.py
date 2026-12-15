"""Require all 12 paired main fits, check candidate keys, summarize by method."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from scripts.run_research import METHODS
from scripts.summarize_thg import METRICS, read_run
from src.models.checkpoints import file_fingerprint


def holm(values):
    order = np.argsort(values)
    result = np.empty(len(values))
    previous = 0.0
    for i, index in enumerate(order):
        previous = max(previous, min(1., (len(values) - i) * values[index]))
        result[index] = previous
    return result.tolist()


def summarize(directories):
    runs, candidates, receipts = {}, {}, []
    for directory in directories:
        receipt = json.loads((directory / "execution.json").read_text("utf-8"))
        if receipt["status"] != "COMPLETED" or receipt["stage"] != "main":
            raise ValueError("only completed main runs can enter this summary")
        method, seed = receipt["method"], receipt["seed"]
        if method not in METHODS or seed not in (0, 1, 2) or (method, seed) in runs:
            raise ValueError("unexpected or duplicate method/seed")
        for name, expected in receipt["artifact_sha256"].items():
            if file_fingerprint(directory / "fit" / name) != expected:
                raise ValueError("artifact checksum mismatch: " + name)
        run = read_run(directory / "fit")
        if run["split"] != "test" or run["seed"] != seed:
            raise ValueError("main must evaluate test15 with matching seed")
        config = json.loads((directory / "fit/model_provenance.json").read_text("utf-8"))["model_config"]
        if config["configuration_id"] != {"G5":"g5-reference-pt-v1", "C01":"c01-mvp-pt-v1",
                                          "C02":"c02-node-relation-pt-v1", "L01":"l01-qwen-frozen384-pt-v1"}[method]:
            raise ValueError("method declaration/config mismatch")
        with (directory / "fit/candidate_scores.csv").open(encoding="utf-8", newline="") as handle:
            keys = [(r["source"], r["impression_id"], r["candidate_ids"]) for r in csv.DictReader(handle)]
        if len({(s, i) for s, i, _ in keys}) != len(keys):
            raise ValueError("duplicate impression keys")
        if candidates and next(iter(candidates.values())) != keys:
            raise ValueError("candidate IDs/order differ between main fits")
        candidates[(method, seed)] = keys
        runs[(method, seed)] = run
        receipts.append(receipt)
    if set(runs) != set(itertools.product(METHODS, (0, 1, 2))):
        raise ValueError("need exactly four methods x three seeds; keep incomplete runs visible separately")
    for name in ("main_plan_sha256", "source_identity", "data_identity"):
        if len({r[name] for r in receipts}) != 1:
            raise ValueError("main fits use different " + name)
    table, comparisons = [], []
    for method in METHODS:
        row = {"method": method, "seeds": "0 1 2"}
        for metric in METRICS:
            values = [runs[(method, s)][metric] for s in (0, 1, 2)]
            row[metric + "_mean"] = float(np.mean(values))
            row[metric + "_std"] = float(np.std(values, ddof=1))
        table.append(row)
    for method in ("C01", "C02", "L01"):
        diff = np.array([runs[(method, s)]["ndcg@10"] - runs[("G5", s)]["ndcg@10"] for s in (0,1,2)])
        observed = abs(diff.mean())
        outcomes = [abs(np.mean(diff * signs)) for signs in itertools.product((-1,1), repeat=3)]
        p = sum(v >= observed - 1e-15 for v in outcomes) / len(outcomes)
        comparisons.append({"comparison": method + "-G5", "mean_delta_ndcg@10": float(diff.mean()),
                            "seed_deltas": diff.tolist(), "p_seed_signflip_two_sided": p})
    for row, adjusted in zip(comparisons, holm([r["p_seed_signflip_two_sided"] for r in comparisons]), strict=True):
        row["p_holm"] = adjusted
    return {"summary": table, "comparisons": comparisons, "impressions": len(next(iter(candidates.values()))),
            "limitation": "Three seeds are exploratory; exact two-sided seed signflip p cannot be below 0.25."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    result = summarize(a.runs)
    a.output_dir.mkdir(parents=True, exist_ok=False)
    (a.output_dir / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", "utf-8")
    lines = ["| Method | nDCG@10 (mean ± SD) | AUC | MRR | nDCG@5 |", "|---|---:|---:|---:|---:|"]
    for row in result["summary"]:
        lines.append(f"| {row['method']} | {row['ndcg@10_mean']:.6f} ± {row['ndcg@10_std']:.6f} | "
                     f"{row['auc_mean']:.6f} | {row['mrr_mean']:.6f} | {row['ndcg@5_mean']:.6f} |")
    (a.output_dir / "summary.md").write_text("\n".join(lines) + "\n\n" + result["limitation"] + "\n", "utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
