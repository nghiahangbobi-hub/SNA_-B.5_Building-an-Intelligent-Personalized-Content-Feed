"""Compare five-seed MIND test scores within clicked-category and user cohorts."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from src.evaluation.metrics import METRIC_NAMES


REFERENCES = ("G0_updated", "G3", "B6")
MODELS = ("G5", *REFERENCES)


def prediction_file(root, model, seed):
    base = root / f"thg-seed-{seed}-output" / "outputs" / "thg"
    if model == "B6":
        folders = [path for path in base.glob(f"B6-test-s{seed}-e*") if path.is_dir()]
        if len(folders) != 1:
            raise ValueError(f"Expected one B6 output for seed {seed} under {base}")
        folder = folders[0]
    elif model == "G0_updated":
        folder = base / f"G0-plm-test-s{seed}" / "updated_history"
    else:
        folder = base / f"{model}-plm-test-s{seed}"
    return folder / "per_impression" / "per_impression.csv"


def read_scores(path, reference=None):
    keys, users, scores = [], [], []
    groups = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            key = row["source"], row["impression_id"]
            keys.append(key)
            users.append(row["user_id"])
            if row["split"] != "test":
                raise ValueError(f"{path}: expected test split for {key}")
            scores.append([float(row[name]) if row[name] else np.nan for name in METRIC_NAMES])
            if reference is None:
                labels = json.loads(row["labels"])
                categories = json.loads(row["categories"])
                clicked = {cat or "unknown" for label, cat in zip(labels, categories, strict=True) if label}
                for category in clicked:
                    groups["clicked_category", category].append(index)
                memberships = json.loads(row["groups"])
                for dimension in ("history_length", "cold_warm"):
                    for cohort in memberships[dimension]:
                        groups[dimension, cohort].append(index)
    if not keys or len(set(keys)) != len(keys):
        raise ValueError(f"{path}: missing rows or duplicate impression keys")
    alignment = keys, users
    if reference is not None and alignment != reference:
        raise ValueError(f"{path}: impression keys or users differ from the reference order")
    return alignment, np.array(scores), groups


def paired_interval(left, right, users):
    """95% cluster-robust t interval for a paired impression-macro difference."""
    valid = np.isfinite(left) & np.isfinite(right)
    left, right = left[valid], right[valid]
    n = len(left)
    if not n:
        return (0, 0, None, None, None, None, None)
    diff = left - right
    mean = float(diff.mean())
    clusters, inverse = np.unique(users[valid], return_inverse=True)
    if len(clusters) < 2:
        return (n, len(clusters), float(left.mean()), float(right.mean()), mean, None, None)
    residuals = np.bincount(inverse, weights=diff - mean)
    correction = len(clusters) / (len(clusters) - 1)
    standard_error = np.sqrt(correction * (residuals @ residuals)) / n
    half_width = float(t.ppf(0.975, len(clusters) - 1) * standard_error)
    return (n, len(clusters), float(left.mean()), float(right.mean()), mean,
            mean - half_width, mean + half_width)


def run(root, output, expected_impressions=73152):
    model_scores = {}
    alignment = None
    for model in MODELS:
        by_seed = []
        for seed in range(5):
            path = prediction_file(root, model, seed)
            reference, metrics, groups = read_scores(path, alignment)
            if alignment is None:
                if len(reference[0]) != expected_impressions:
                    raise ValueError(f"{path}: expected {expected_impressions} impressions")
                alignment, cohorts = reference, groups
            by_seed.append(metrics)
            print(f"Read {model} seed {seed}: {len(metrics):,} impressions", flush=True)
        model_scores[model] = np.mean(by_seed, axis=0)

    users = np.array(alignment[1])
    cohort_rows = []
    for (dimension, group), indices in sorted(cohorts.items()):
        for reference in REFERENCES:
            for index, metric in enumerate(METRIC_NAMES):
                n, clusters, g5, baseline, delta, low, high = paired_interval(
                    model_scores["G5"][indices, index],
                    model_scores[reference][indices, index], users[indices],
                )
                cohort_rows.append({
                    "dimension": dimension, "group": group, "left": "G5", "right": reference,
                    "metric": metric, "n_impressions": n, "n_users": clusters,
                    "left_mean": g5, "right_mean": baseline, "delta": delta,
                    "low95": low, "high95": high, "seeds": 5,
                })

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, list(cohort_rows[0]))
        writer.writeheader()
        writer.writerows(cohort_rows)
    return cohort_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("results/e3_thg"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be new")
    run(args.runs_dir, args.output)


if __name__ == "__main__":
    main()

