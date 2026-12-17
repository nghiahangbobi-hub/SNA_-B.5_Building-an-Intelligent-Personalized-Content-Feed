"""No-fit CPU audit of hourly prefix edges on the pinned real MIND inputs."""
import argparse
from argparse import Namespace
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from scripts.neural_e1 import experiment_rows
from scripts.research_notebook import resolve_inputs
from scripts.run_research import preflight
from src.graphs.mind_graph import build_snapshots, _build_snapshots, read_news_content
from src.graphs.temporal_graph import DYNAMIC, HourlyGraphSchedule
from src.models.checkpoints import graph_fingerprint


def audit(mount):
    started = time.perf_counter()
    scratch = Path(tempfile.mkdtemp(prefix="t01-audit-"))
    data, cache = resolve_inputs(mount, scratch)
    checked = preflight(data, cache, "G5")
    rows = experiment_rows(Namespace(train_behaviors=data / "train/behaviors.tsv",
        dev_behaviors=data / "dev/behaviors.tsv", protocol="gts_clean", split="validation"))
    content = read_news_content([data / "train/news.tsv", data / "dev/news.tsv"])
    base = build_snapshots(rows.source, rows.evaluation, content, cutoff=rows.cutoff)
    schedule = HourlyGraphSchedule(base, rows.source, mode="hourly")
    compare = {0, 1, 24, len(schedule.hours) - 1}
    records, rebuilds = [], []
    for number, (hour, edges, cursor) in enumerate(schedule._prefixes()):
        used = schedule.rows[:cursor]
        if used and used[-1].timestamp >= hour:
            raise ValueError("prefix reached current hour")
        if cursor < len(schedule.rows) and schedule.rows[cursor].timestamp < hour:
            raise ValueError("prefix omitted known source rows")
        if number in compare:
            reference = _build_snapshots(rows.source, rows.evaluation, content, cutoff=rows.cutoff,
                click_rows=used, r4_top_k=10, min_entity_confidence=0.)
            for key in DYNAMIC:
                np.testing.assert_array_equal(edges[key], reference.score[key])
            rebuilds.append(hour.isoformat())
        records.append({"hour": hour.isoformat(), "source_rows_used": cursor,
                        "dynamic_identity": schedule._edge_identity(edges)})
        if number % 24 == 0 or number == len(schedule.hours) - 1:
            print("AUDITED_PREFIX", number + 1, "/", len(schedule.hours), hour.isoformat(), flush=True)
    return {"status": "PASS", "cpu_only": True, "training_performed": False,
            "input_preflight": checked, "base_graph_fingerprint": graph_fingerprint(base),
            "source_impressions": len(rows.source), "validation_impressions": len(rows.evaluation),
            "hours": len(records), "independent_rebuilds_matched": rebuilds,
            "prefixes": records, "seconds": time.perf_counter() - started,
            "limitations": ["No MIND training, inference, CUDA or nDCG gain measured",
                            "Full-size sparse disk cache not benchmarked by this edge-only audit"]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = audit(a.input_root)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "prefixes"}, indent=2))
