"""Compare relation ablations with G5 at matching seeds and configurations."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
from statistics import mean, stdev

import numpy as np

from scripts.summarize_e5 import paired_interval, read_scores
from src.evaluation.metrics import METRIC_NAMES

CONTROLS = ("encoder", "epochs", "chosen_epoch", "dimension", "heads", "layers", "batch_size",
            "learning_rate", "history_size", "negative_ratio", "dropout", "optimizer", "loss",
            "r4_top_k", "min_entity_confidence", "torch")


def read_verified(folder):
    provenance = json.loads((folder / "model_provenance.json").read_text(encoding="utf-8"))
    manifest = json.loads((folder / "metrics/manifest.json").read_text(encoding="utf-8"))
    if (manifest["status"] != "completed" or manifest["protocol"] != "gts_clean"
            or manifest["split"] != "test" or manifest["seed"] != provenance["seed"]):
        raise ValueError(f"{folder}: expected a completed clean test run")
    for artifact in manifest["artifacts"]:
        stored = Path(artifact["path"])
        path = folder / stored.parent.name / stored.name
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != artifact["sha256"]:
                raise ValueError(f"{path}: checksum mismatch")
    config = provenance["model_config"]
    controls = {key: config[key] for key in CONTROLS}
    controls.update(cache=config["text"]["cache_files"], source=manifest["source_stats"],
                    evaluation=manifest["split_stats"],
                    data_sha256=sorted(item["sha256"] for item in manifest["inputs"]
                                       if Path(item["path"]).name in ("behaviors.tsv", "news.tsv", "eval_config.yaml")))
    return dict(folder=folder, seed=provenance["seed"], config=config, controls=controls,
                graph=config["graph"], manifest=manifest)


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(references, ablations, output_dir):
    if output_dir.exists():
        raise ValueError("output directory must be new")
    refs, runs, seen, common = {}, [], set(), None
    for folder in references:
        run = read_verified(folder)
        if run["graph"] != "G5" or run["seed"] in refs:
            raise ValueError("references must be unique G5 seeds")
        refs[run["seed"]] = run
    if not refs:
        raise ValueError("at least one reference is required")
    for folder in ablations:
        run = read_verified(folder)
        key = run["graph"], run["seed"]
        if not run["graph"].startswith("G5_without_") or key in seen or run["seed"] not in refs:
            raise ValueError(f"{folder}: invalid/duplicate ablation or missing reference seed")
        ref = refs[run["seed"]]
        if run["controls"] != ref["controls"] or (common is not None and common != run["controls"]):
            raise ValueError(f"{folder}: mismatched hyperparameters, cache, PyTorch or input counts")
        common = run["controls"]
        removed = set(run["graph"].split("_without_", 1)[1].split("_"))
        if set(run["config"]["relations"]) != set(ref["config"]["relations"]) - removed:
            raise ValueError(f"{folder}: relation set is not the declared ablation")
        entity = run["config"]["entity_embeddings"]
        if "R2" in removed:
            if entity is not None:
                raise ValueError(f"{folder}: entity features remain after removing R2+R5")
        elif (entity["entities"], entity["with_transe"], sorted(item["sha256"] for item in entity["files"])) != (
                ref["config"]["entity_embeddings"]["entities"], ref["config"]["entity_embeddings"]["with_transe"],
                sorted(item["sha256"] for item in ref["config"]["entity_embeddings"]["files"])):
            raise ValueError(f"{folder}: entity vectors differ from the reference")
        seen.add(key)
        runs.append(run)
    if not runs:
        raise ValueError("at least one ablation is required")

    cached, by_seed, paired = {}, [], []
    for run in runs:
        seed, graph = run["seed"], run["graph"]
        if seed not in cached:
            cached[seed] = read_scores(refs[seed]["folder"] / "per_impression/per_impression.csv")
        alignment, baseline, _ = cached[seed]
        _, treatment, _ = read_scores(run["folder"] / "per_impression/per_impression.csv", alignment)
        users = np.array(alignment[1])
        declared = {row["metric"]: row["mean"] for row in run["manifest"]["overall"]}
        for i, metric in enumerate(METRIC_NAMES):
            n, u, value, control, delta, low, high = paired_interval(treatment[:, i], baseline[:, i], users)
            if abs(value - declared[metric]) > 1e-12:
                raise ValueError(f"{run['folder']}: per-impression metrics differ from overall")
            options = dict(epochs=common["epochs"], dimension=common["dimension"], batch_size=common["batch_size"])
            by_seed.append(dict(graph=graph, seed=seed, metric=metric, mean=value, baseline=control,
                                delta_vs_g5=delta, **options))
            paired.append(dict(graph=graph, seed=seed, metric=metric, n_impressions=n, n_users=u,
                               delta=delta, low95_user_cluster=low, high95_user_cluster=high))
    groups = defaultdict(list)
    for row in by_seed:
        groups[row["graph"], row["metric"]].append(row)
    summary = []
    for (graph, metric), rows in sorted(groups.items()):
        values, deltas = [row["mean"] for row in rows], [row["delta_vs_g5"] for row in rows]
        summary.append(dict(graph=graph, metric=metric, n_seeds=len(rows),
                            seeds=" ".join(str(row["seed"]) for row in sorted(rows, key=lambda row: row["seed"])),
                            mean=mean(values), std=stdev(values) if len(rows) > 1 else None,
                            baseline_mean=mean(row["baseline"] for row in rows), delta_vs_g5=mean(deltas),
                            delta_std=stdev(deltas) if len(rows) > 1 else None,
                            epochs=common["epochs"], dimension=common["dimension"], batch_size=common["batch_size"]))
    output_dir.mkdir(parents=True)
    for name, rows in (("by_seed.csv", by_seed), ("paired_user.csv", paired), ("summary.csv", summary)):
        save_csv(output_dir / name, rows)
    for run in [refs[seed] for seed in sorted(cached)] + runs:
        category = "references" if run["graph"] == "G5" else "ablations"
        for name in ("model_provenance.json", "graph_summary.json", "epoch_log.json",
                     "metrics/overall.csv", "metrics/manifest.json"):
            target = output_dir / category / run["graph"] / f"seed-{run['seed']}" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(run["folder"] / name, target)
    (output_dir / "manifest.json").write_text(json.dumps(dict(
        matched_controls=common,
        interval="normal 95% interval for a paired mean difference using user-clustered standard error",
        limitation="User intervals are conditional on each trained seed. The std columns describe training seeds; one seed has no sample std.",
        runs=[dict(graph=run["graph"], seed=run["seed"],
                   provenance_sha256=hashlib.sha256((run["folder"] / "model_provenance.json").read_bytes()).hexdigest())
              for run in [refs[seed] for seed in sorted(cached)] + runs],
    ), indent=2) + "\n", encoding="utf-8")
    print(json.dumps([row for row in summary if row["metric"] == "ndcg@10"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", nargs="+", type=Path, required=True)
    parser.add_argument("--ablations", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    collect(args.references, args.ablations, args.output_dir)


if __name__ == "__main__":
    main()
