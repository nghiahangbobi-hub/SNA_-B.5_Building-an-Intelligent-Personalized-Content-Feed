"""Freeze the main contract after reviewing four validation pilots and timing."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from scripts.run_research import METHODS, source_identity
from src.models.checkpoints import file_fingerprint


def freeze(pilots, *, reviewer, available_hours, epochs=9):
    if not reviewer.strip() or not math.isfinite(available_hours) or available_hours <= 0 or epochs < 1:
        raise ValueError("enter reviewer, verified GPU budget and positive epochs")
    receipts = [json.loads((p / "execution.json").read_text("utf-8")) for p in pilots]
    if len(receipts) != 4 or {r["method"] for r in receipts} != set(METHODS):
        raise ValueError("need one G5/C01/C02/L01 validation pilot")
    if any(r["status"] != "COMPLETED" or r["stage"] != "pilot" for r in receipts):
        raise ValueError("all pilots must have completed successfully")
    if len({r["seed"] for r in receipts}) != 1 or len({r["data_identity"] for r in receipts}) != 1:
        raise ValueError("pilot seed and data must match")
    if any(r["source_identity"] != source_identity() for r in receipts):
        raise ValueError("source changed since pilots; review and rerun affected evidence")
    costs, evidence = {}, {}
    for path, receipt in zip(pilots, receipts, strict=True):
        for name, expected in receipt["artifact_sha256"].items():
            if file_fingerprint(path / "fit" / name) != expected:
                raise ValueError("pilot artifact changed: " + name)
        logs = json.loads((path / "fit/epoch_log.json").read_text("utf-8"))
        if len(logs) != 3 or any("validation" not in row for row in logs):
            raise ValueError("need the three-epoch validation14 pilot")
        contract = json.loads((path / "fit/run_contract.json").read_text("utf-8"))
        if contract["model"]["split"] != "validation":
            raise ValueError("test results cannot freeze the plan")
        if not math.isfinite(receipt["seconds"]) or receipt["seconds"] <= 0:
            raise ValueError("invalid pilot timing")
        # A planning estimate with headroom, not a GPU service guarantee.
        costs[receipt["method"]] = receipt["seconds"] / 3 * epochs / 3600 * 1.35
        evidence[receipt["method"]] = file_fingerprint(path / "execution.json")
    estimated = sum(costs.values()) * 3
    if estimated > available_hours:
        raise ValueError(f"main estimate {estimated:.1f}h exceeds verified budget {available_hours:.1f}h")
    return {"status": "FROZEN", "reviewed_by": reviewer,
            "frozen_utc": datetime.now(timezone.utc).isoformat(),
            "methods": list(METHODS), "seeds": [0, 1, 2], "epochs": epochs,
            "source_identity": source_identity(), "data_identity": receipts[0]["data_identity"],
            "cache_identities": {r["method"]: r["cache_reference"]["identity_hash"] for r in receipts},
            "pilot_receipt_hashes": evidence, "estimated_hours_each_fit": costs,
            "estimated_main_gpu_hours": estimated, "verified_available_hours": available_hours,
            "endpoint": "ndcg@10", "secondary": ["auc", "mrr", "ndcg@5"],
            "comparisons": ["C01-G5", "C02-G5", "L01-G5"],
            "inference": "two_sided_exact_seed_signflip_then_Holm; exploratory_with_three_seeds",
            "selection": "fixed_epochs_train09_14_score15_no_test_selection"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilots", type=Path, nargs=4, required=True)
    p.add_argument("--reviewer", required=True)
    p.add_argument("--available-hours", type=float, required=True)
    p.add_argument("--epochs", type=int, default=9)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    plan = freeze(a.pilots, reviewer=a.reviewer, available_hours=a.available_hours, epochs=a.epochs)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf-8") as handle:
        json.dump(plan, handle, indent=2, allow_nan=False)
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
