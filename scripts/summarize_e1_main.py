"""Verify and collect one E1 graph/seed, with user-clustered paired intervals."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from scripts.summarize_e5 import paired_interval, read_scores
from src.evaluation.metrics import METRIC_NAMES


def collect(graph, seed, static_run, random_run, reference, output_dir):
    if output_dir.exists():
        raise ValueError("output directory must be new")
    folders = {"gts_clean": static_run / "paired_clean", "gts_static": static_run, "random": random_run}
    manifests, configs = {}, {}
    cache = json.loads((reference / "model_provenance.json").read_text(encoding="utf-8"))[
        "model_config"]["text"]["cache_files"]
    for protocol, folder in folders.items():
        manifest = json.loads((folder / "metrics/manifest.json").read_text(encoding="utf-8"))
        provenance = json.loads((folder / "model_provenance.json").read_text(encoding="utf-8"))
        config = provenance["model_config"]
        expected_count = 23013 if protocol == "random" else 73152
        valid = (manifest["status"] == "completed" and manifest["split"] == "test"
                 and manifest["protocol"] == protocol and manifest["seed"] == seed
                 and provenance["seed"] == seed and config["graph"] == graph
                 and config["epochs"] == (6 if graph == "G1" else 9)
                 and (config["dimension"], config["heads"], config["batch_size"]) == (256, 16, 64)
                 and manifest["split_stats"]["impressions"] == expected_count
                 and config["text"]["cache_files"] == cache)
        if not valid:
            raise ValueError(f"{folder}: protocol, configuration, seed, count or cache mismatch")
        if protocol != "gts_clean" and manifest["evaluation_impressions_in_training"] != 0:
            raise ValueError(f"{folder}: evaluation impressions used for training")
        for artifact in manifest["artifacts"]:
            stored = Path(artifact["path"])
            path = folder / stored.parent.name / stored.name
            with path.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            if digest != artifact["sha256"]:
                raise ValueError(f"{path}: checksum mismatch")
        manifests[protocol], configs[protocol] = manifest, config
    if configs["gts_clean"]["epoch_log"] != configs["gts_static"]["epoch_log"]:
        raise ValueError("clean and static do not share the same training run")

    alignment, clean, _ = read_scores(folders["gts_clean"] / "per_impression/per_impression.csv")
    _, static, _ = read_scores(folders["gts_static"] / "per_impression/per_impression.csv", alignment)
    random_alignment, random, _ = read_scores(folders["random"] / "per_impression/per_impression.csv")
    users = np.array(alignment[1])
    indices = {key: i for i, key in enumerate(alignment[0])}
    overlap = [(indices[key], j) for j, key in enumerate(random_alignment[0]) if key in indices]
    if len(alignment[0]) != 73152 or len(random_alignment[0]) != 23013 or len(overlap) != 7401:
        raise ValueError("MIND-small impression counts or overlap differ from the fixed E1 split")
    left, right = np.array(overlap).T
    if not np.array_equal(users[left], np.array(random_alignment[1])[right]):
        raise ValueError("overlap user identities differ")

    def intervals(treatment, control, clusters, label):
        rows = []
        for i, metric in enumerate(METRIC_NAMES):
            n, u, treated, baseline, delta, low, high = paired_interval(treatment[:, i], control[:, i], clusters)
            rows.append(dict(graph=graph, seed=seed, metric=metric, n_impressions=n, n_users=u,
                             clean=baseline, **{label: treated}, delta=delta,
                             low95_user_cluster=low, high95_user_cluster=high))
        return rows

    tables = {
        "paired_static.csv": intervals(static, clean, users, "static"),
        "random_overlap.csv": intervals(random[right], clean[left], users[left], "random"),
        "overall.csv": [dict(graph=graph, protocol=protocol, seed=seed, epochs=configs[protocol]["epochs"],
                             dimension=256, batch_size=64, **{key: row[key] for key in
                             ("metric", "mean", "n_impressions", "n_valid", "n_undefined")})
                        for protocol, manifest in manifests.items() for row in manifest["overall"]],
    }
    output_dir.mkdir(parents=True)
    for protocol, folder in folders.items():
        for name in ("model_provenance.json", "graph_summary.json", "epoch_log.json",
                     "metrics/overall.csv", "metrics/manifest.json"):
            target = output_dir / protocol / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(folder / name, target)
    for name, rows in tables.items():
        with (output_dir / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (output_dir / "collection.json").write_text(json.dumps(dict(
        graph=graph, seed=seed, cache_files=cache, n_common_impressions=7401,
        interval="paired mean difference with user-clustered standard error; normal 95% interval",
        scope="one training seed; does not estimate variation across training seeds",
        source_manifests={protocol: hashlib.sha256((folder / "metrics/manifest.json").read_bytes()).hexdigest()
                          for protocol, folder in folders.items()},
    ), indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: rows[-1] for name, rows in tables.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", choices=("G1", "G5"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--static-run", type=Path, required=True)
    parser.add_argument("--random-run", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="existing clean run whose cache must match")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    collect(args.graph, args.seed, args.static_run, args.random_run, args.reference, args.output_dir)


if __name__ == "__main__":
    main()
