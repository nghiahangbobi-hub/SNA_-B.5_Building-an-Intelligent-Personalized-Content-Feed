"""Recompute report tables from archived per-seed metrics using Python alone."""
import csv
import itertools
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1] / "results"
METRICS = ("auc", "mrr", "ndcg@5", "ndcg@10")
OWNERS = ("hoang", "phuc", "nhiem")


def require(ok, info):
    if not ok:
        raise ValueError(info)


def equal(x, y):
    require(math.isclose(float(x), float(y), abs_tol=1e-10, rel_tol=0), f"{x} != {y}")


def rows(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def indexed(records, fields, keys):
    out = {tuple(row[field] for field in fields): row for row in records}
    require(len(out) == len(records), f"duplicate {fields}")
    require(set(out) == set(keys), f"unexpected or missing rows {set(out) ^ set(keys)}")
    return out


def seed_rows(records, models, n, field="method"):
    data = indexed(records, (field, "seed"), list(itertools.product(models, map(str, range(n)))))
    for (_, seed), row in data.items():
        if field == "method":
            require(row["status"] == "VALID" and row["owner"] == OWNERS[int(seed)], row)
        require(all(0 <= float(row[k]) <= 1 for k in METRICS), row)
    return {(m, k): [float(data[m, str(i)][k]) for i in range(n)]
            for m in models for k in METRICS}


def sign_flip(values):
    sums = [sum(x * s for x, s in zip(values, signs))
            for signs in itertools.product((-1, 1), repeat=len(values))]
    return sum(abs(x) >= abs(sum(values)) - 1e-14 for x in sums) / len(sums)


def followup(path, models, pairs):
    scores = seed_rows(rows(path / "by_seed.csv"), models, 3)
    audit = json.loads((path / "audit.json").read_text(encoding="utf8"))
    require(not audit["errors"] and not audit["excluded_duplicates"], path)
    keys = [tuple(k) for run in audit["checked"] for k in run["keys"]]
    require(all(run["external_verified"] for run in audit["checked"]), path)
    require(sorted(keys) == sorted(itertools.product(models, range(3))), path)
    if path.name == "Main":
        entries = indexed(rows(path / "provenance.csv"), ("method", "seed"),
                          list(itertools.product(models, "012")))
        require(entries["L01", "0"]["file"] == "hoang_L01_s0_main_93317392.zip", path)
        for run in audit["checked"]:
            model, seed = run["keys"][0]
            source = entries[model, str(seed)]
            require(run["file"] == source["file"] and run["sha256"] == source["sha256"], path)
    summary = indexed(rows(path / "summary.csv"), ("method",), [(m,) for m in models])
    for (model, metric), values in scores.items():
        entry = summary[model,]
        equal(entry["n"], 3)
        equal(entry[metric + "_mean"], mean(values))
        equal(entry[metric + "_sd"], stdev(values))
    contrasts = indexed(rows(path / "contrasts.csv"), ("pair",),
                        [(a + " minus " + b,) for a, b in pairs])
    tests = []
    for a, b in pairs:
        entry = contrasts[a + " minus " + b,]
        diff = [x - y for x, y in zip(scores[a, "ndcg@10"], scores[b, "ndcg@10"])]
        recorded = json.loads(entry["seed_deltas"])
        require(len(recorded) == 3, entry)
        for x, y in zip(diff, recorded):
            equal(x, y)
        equal(entry["delta"], mean(diff))
        equal(entry["sd"], stdev(diff))
        p = sign_flip(diff)
        equal(entry["p"], p)
        tests.append((p, float(entry["holm"])))
    adjusted = 0
    for i, (p, recorded) in enumerate(sorted(tests)):
        adjusted = max(adjusted, min(1, (len(tests) - i) * p))
        equal(adjusted, recorded)
    return scores


def verify(root=ROOT):
    final = root / "final"
    models = {"B6", "G0", "G0_updated", "G1", "G2", "G3", "G5"}
    core = seed_rows(rows(root / "e2_e3/metrics_by_seed.csv"), models, 5, "model")
    summary = indexed([r for r in rows(final / "E2_E3/baselines.csv") if r["model"] in models],
                      ("model", "metric"), set(core))
    for key, values in core.items():
        equal(mean(values), summary[key]["mean"])
        equal(stdev(values), summary[key]["sample_sd"])
    e4 = final / "E4"
    arms = ["G5_without_" + x for x in ("R1", "R2_R5", "R3", "R4")]
    ablations = indexed(rows(e4 / "by_seed.csv"), ("graph", "metric", "seed"),
                        list(itertools.product(arms, METRICS, "012")))
    for (arm, metric), row in indexed(rows(e4 / "summary.csv"), ("graph", "metric"),
                                      list(itertools.product(arms, METRICS))).items():
        data = [ablations[arm, metric, seed] for seed in "012"]
        scores = [float(r["mean"]) for r in data]
        base = [float(r["baseline"]) for r in data]
        equal(mean(scores), row["mean"])
        equal(stdev(scores), row["std"])
        equal(mean(base), row["baseline_mean"])
        equal(mean(scores) - mean(base), row["delta_vs_g5"])
    main = followup(final / "Main", ["G5", "C01", "C02", "L01"],
                    [(x, "G5") for x in ("C01", "C02", "L01")])
    a, b, c, d = "train_only_daily", "train_only_hourly", "transductive_daily", "transductive_hourly"
    graph = followup(final / "Graph", [a, b, c, d], [(a, c), (b, d), (b, a), (d, c)])
    for x, y in zip(main["G5", "ndcg@10"], graph[c, "ndcg@10"]):
        equal(x, y)
    audit = json.loads((final / "Graph/history_audit.json").read_text(encoding="utf8"))
    equal(audit["impressions"], 73152)
    equal(audit["hours_checked"], 24)
    equal(audit["positive_positions"], 111383)
    equal(audit["latest_used_prior_clicks"] + audit["unseen_final_hour_clicks"], 111383)
    for field in ("changed_within_train", "changed_within_dev", "shared_different_first_history"):
        equal(audit[field], 0)
    record = json.loads((final / "Graph/synthetic_time_test.json").read_text(encoding="utf8"))
    for item in indexed(record["results"], ("arm",), [("train_only",), ("transductive",)]).values():
        require(all(item[k] is True for k in ("daily_identical", "through_0159_identical",
                                              "changed_at_0200")), item)
    return mean(core["G5", "ndcg@10"]), mean(main["G5", "ndcg@10"]), mean(graph[b, "ndcg@10"])


if __name__ == "__main__":
    print("PASS  E3 G5 %.6f | Main G5 %.6f | Train-only Hourly %.6f" % verify())
