"""Pilot-only notebook orchestration; deliberately outside the frozen source tree."""
import csv
import gc
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import uuid
import zipfile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def check_dependencies(expected, strict=True):
    from importlib.metadata import version
    from packaging.specifiers import SpecifierSet
    import torch
    versions = {name: version(name) for name in ("torch", "numpy", "scipy", "scikit-learn", "PyYAML")}
    ranges = {"torch": ">=2.6,<3", "numpy": ">=2.1,<3", "scipy": ">=1.14,<2",
              "scikit-learn": ">=1.6,<2", "PyYAML": ">=6.0.2,<7"}
    for name, spec in ranges.items():
        require(versions[name] in SpecifierSet(spec), f"Unsupported dependency: {name}={versions[name]} ({spec})")
    actual = {"python": platform.python_version(), **versions}
    differences = {k: {"actual": actual[k], "pilot": v} for k, v in expected.items() if actual[k] != v}
    print("DEPENDENCIES", actual, "pilot differences:", differences, flush=True)
    if strict:
        require(not differences, "Kaggle runtime differs from all three pilots. Review environment before fitting; do not silently upgrade/downgrade torch.")
    gpu = {"available": torch.cuda.is_available(), "torch_cuda": torch.version.cuda}
    if gpu["available"]:
        gpu.update(name=torch.cuda.get_device_name(0), bytes=torch.cuda.get_device_properties(0).total_memory)
    print("GPU", gpu, flush=True)
    return {"environment": actual, "environment_differences": differences, "gpu": gpu}


def check_source(source, expected):
    from scripts.run_research import source_identity
    from src.models.checkpoints import file_fingerprint
    source = Path(source)
    manifest_path = source / "pilot/source_manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8"))
    for name, digest in manifest["files"].items():
        require(file_fingerprint(source / name) == digest, "Source mismatch: " + name)
    require(source_identity() == expected["source_identity"], "Source Identity differs from team pilots")
    require("snapshot-sha256:" + file_fingerprint(manifest_path) == expected["implementation_revision"], "Source manifest differs from team")
    return source_identity()


def preflight_c01(source, data, cache, expected):
    """Build the real graph/context on CPU, without constructing/training a GPU model."""
    import numpy as np
    from argparse import Namespace
    from scripts.run_research import preflight
    from scripts.neural_e1 import experiment_rows
    from src.models.checkpoints import file_fingerprint, graph_fingerprint, json_fingerprint
    from src.models.run_provenance import read_model_config
    from src.graphs.mind_graph import build_snapshots, read_news_content, read_entity_embeddings
    from src.models.fusion_context import FusionContext
    source, data, cache = Path(source), Path(data), Path(cache)
    check_source(source, expected)
    receipt = preflight(data, cache, "C01")
    require(receipt["data_identity"] == expected["data_identity"], "Data Identity mismatch")
    require(receipt["cache_reference"]["identity_hash"] == expected["cache_identity"], "MiniLM Identity mismatch")
    defaults, config_id, reference = read_model_config(source / "configs/c01_mvp.yaml")
    baseline, _, _ = read_model_config(source / "configs/g5_reference.yaml")
    require(defaults == dict(baseline, fusion_context="mvp"), "C01 changes defaults beyond MVP gate")
    require(config_id == "c01-mvp-pt-v1" and defaults["fusion_context"] == "mvp", "C01 MVP required")
    model = {k: v for k, v in defaults.items() if k not in ("fusion_context", "relation_attention")}
    model["split"] = "validation"
    require(model == expected["model"], "Model hyperparameters differ from G5 contract")
    args = Namespace(train_behaviors=data / "train/behaviors.tsv", dev_behaviors=data / "dev/behaviors.tsv",
                     protocol="gts_clean", split="validation")
    rows = experiment_rows(args)
    require(rows.cutoff.isoformat() == expected["cutoff"], "Wrong cutoff")
    require(len(rows.evaluation) == expected["impressions"], "Wrong evaluation impression count")
    require(all(r.timestamp < rows.cutoff for r in rows.source), "Source reaches validation day")
    require(not ({r.key for r in rows.source} & {r.key for r in rows.evaluation}), "Overlapping source/evaluation")
    candidate_digest = hashlib.sha256()
    for row in rows.evaluation:
        candidate_digest.update((json.dumps([*row.key, list(row.candidate_ids)], separators=(",", ":")) + "\n").encode())
    require(candidate_digest.hexdigest() == expected["candidate_keys_sha256"], "Candidate IDs/order mismatch")
    content = read_news_content([data / "train/news.tsv", data / "dev/news.tsv"])
    snapshots = build_snapshots(rows.source, rows.evaluation, content, cutoff=rows.cutoff,
                                r4_top_k=defaults["r4_top_k"], min_entity_confidence=defaults["min_entity_confidence"])
    graph = graph_fingerprint(snapshots)
    require(graph == expected["graph"], "Graph Fingerprint mismatch")
    vectors = read_entity_embeddings([data / "train/entity_embedding.vec", data / "dev/entity_embedding.vec"], snapshots.nodes["entity"])
    context = FusionContext(snapshots, rows.source, np.array([e in vectors for e in snapshots.nodes["entity"]]))
    context_fp = context.fingerprints()
    draft = {"model": model, "fusion_context": "mvp", "relation_attention": "none", "graph": graph,
             "context": context_fp, "cutoff": rows.cutoff.isoformat(),
             "selection": "best_validation_ndcg@10_earliest_tie",
             "configuration_id": config_id,
             "configuration_file_hash": file_fingerprint(source / "configs/c01_mvp.yaml"),
             "data": expected["data"], "implementation_revision": expected["implementation_revision"],
             "source_files": expected["source_files"]}
    receipt.update(owner="huy", seed=0, stage="pilot", graph_fingerprint=graph,
                   candidate_keys_sha256=candidate_digest.hexdigest(), impressions=len(rows.evaluation),
                   planned_run_contract=draft, planned_contract_sha256=json_fingerprint(draft),
                   isolation_checks={"source_strictly_before_cutoff": True, "source_eval_keys_disjoint": True,
                                     "context_scaler_source": context_fp["metadata"]["scaler_source"]})
    del context, snapshots, vectors, content, rows
    gc.collect()
    print("INPUT_GRAPH_CONTEXT_CONTRACT_PREFLIGHT_PASS", graph, flush=True)
    return receipt


def verify_fit(output, receipt, expected):
    import numpy as np
    from src.models.checkpoints import file_fingerprint
    output = Path(output)
    fit = output / "fit"
    names = ("candidate_scores.csv", "model_provenance.json", "run_contract.json", "epoch_log.json",
             "metrics/overall.csv", "metrics/manifest.json", "per_impression/per_impression.csv",
             "per_impression/metadata.json", "checkpoints/best.pt", "checkpoints/last.pt",
             "checkpoints/best.pt.sha256", "checkpoints/last.pt.sha256", "checkpoints/experiment.json")
    for name in names:
        require((fit / name).is_file(), "Missing artifact: " + name)
    contract = json.loads((fit / "run_contract.json").read_text("utf-8"))
    for name, value in receipt["planned_run_contract"].items():
        require(contract[name] == value, "Actual run contract differs: " + name)
    provenance = json.loads((fit / "model_provenance.json").read_text("utf-8"))
    require(provenance["seed"] == 0 and provenance["model_config"]["added_context_parameters"] == 1024, "C01 gate/seed mismatch")
    log = json.loads((fit / "epoch_log.json").read_text("utf-8"))
    require([x["epoch"] for x in log] == [1, 2, 3], "Expected exactly three epochs")
    best = max(log, key=lambda e: e["validation"]["ndcg@10"])
    require(provenance["model_config"]["chosen_epoch"] == best["epoch"], "Best validation selection mismatch")
    for kind in ("best", "last"):
        path = fit / f"checkpoints/{kind}.pt"
        require(path.with_suffix(".pt.sha256").read_text("ascii").strip() == file_fingerprint(path), "Checkpoint checksum mismatch")
    digest, count = hashlib.sha256(), 0
    with (fit / "candidate_scores.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            ids, scores = json.loads(row["candidate_ids"]), json.loads(row["scores"])
            require(len(ids) == len(scores) and np.isfinite(scores).all(), "Invalid candidate scores")
            digest.update((json.dumps([row["source"], row["impression_id"], ids], separators=(",", ":")) + "\n").encode())
            count += 1
    require(count == expected["impressions"] and digest.hexdigest() == expected["candidate_keys_sha256"], "Scored candidate alignment mismatch")
    with (fit / "per_impression/per_impression.csv").open(encoding="utf-8", newline="") as f:
        require(sum(1 for _ in csv.DictReader(f)) == count, "Missing per-impression metrics")
    manifest = json.loads((fit / "metrics/manifest.json").read_text("utf-8"))
    require(manifest["status"] == "completed" and manifest["split"] == "validation" and manifest["protocol"] == "gts_clean", "Evaluation protocol mismatch")
    print((fit / "metrics/overall.csv").read_text("utf-8"), flush=True)
    return {p.relative_to(fit).as_posix(): file_fingerprint(p) for p in sorted(fit.rglob("*")) if p.is_file()}


def package_output(output):
    from src.models.checkpoints import file_fingerprint
    output = Path(output)
    excluded = {"artifact_manifest.json", "SHA256SUMS.txt"}
    hashes = {p.relative_to(output).as_posix(): file_fingerprint(p) for p in sorted(output.rglob("*"))
              if p.is_file() and p.name not in excluded}
    write_json(output / "artifact_manifest.json", {"format_version": 1, "files": hashes,
               "exclusions": sorted(excluded), "status": json.loads((output / "execution.json").read_text("utf-8"))["status"]})
    hashes["artifact_manifest.json"] = file_fingerprint(output / "artifact_manifest.json")
    (output / "SHA256SUMS.txt").write_text("".join(f"{v}  {k}\n" for k, v in sorted(hashes.items())), encoding="utf-8")
    archive = Path(shutil.make_archive(str(output), "zip", output))
    with zipfile.ZipFile(archive) as z:
        for name, digest in hashes.items():
            require(hashlib.sha256(z.read(name)).hexdigest() == digest, "ZIP verification failed: " + name)
    archive.with_suffix(".zip.sha256").write_text(file_fingerprint(archive) + "  " + archive.name + "\n", encoding="ascii")
    print("DOWNLOAD", archive, "STATUS", json.loads((output / "execution.json").read_text("utf-8"))["status"], flush=True)
    return archive


def run_c01_pilot(source, data, cache, output, receipt, expected, timeout_hours=5):
    """Exactly one C01 validation fit; no stage/method/seed override is exposed."""
    import torch
    from scripts.run_research import command
    source, output = Path(source), Path(output)
    require(torch.cuda.is_available(), "Pilot requires GPU. CPU preflight is complete; select T4 to train.")
    require(0 < timeout_hours <= 5, "Timeout must be in (0,5] hours")
    require(not (output / "fit").exists(), "Preserve existing fit; use a fresh output directory")
    check_source(source, expected)
    cmd = command(data, cache, "C01", 0, "pilot", output / "fit", receipt, 3)
    # Official command reads the official YAML; no model hyperparameter override here.
    receipt.update(status="RUNNING", command=cmd, timeout_hours=timeout_hours)
    write_json(output / "execution.json", receipt)
    started = time.perf_counter()
    try:
        print("TRAINING", " ".join(cmd), "log:", output / "train.log", flush=True)
        with (output / "train.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(cmd, cwd=source, stdout=log, stderr=subprocess.STDOUT, timeout=timeout_hours * 3600)
        receipt["exit_code"] = result.returncode
        require(result.returncode == 0, "Training failed; inspect train.log")
        receipt["artifact_sha256"] = verify_fit(output, receipt, expected)
        receipt["status"] = "COMPLETED"
    except BaseException as exc:
        receipt.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
        if (output / "train.log").exists():
            print((output / "train.log").read_text("utf-8", errors="replace")[-8000:], flush=True)
        raise
    finally:
        receipt["seconds"] = time.perf_counter() - started
        write_json(output / "execution.json", receipt)
        package_output(output)
