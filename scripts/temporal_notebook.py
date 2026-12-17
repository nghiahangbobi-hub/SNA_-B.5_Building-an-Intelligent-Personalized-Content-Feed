"""CPU preflight or one T00/T01 validation Pilot; no Main entry point."""
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile

import torch

from scripts.research_notebook import resolve_inputs
from scripts.run_research import preflight, source_identity
from src.models.checkpoints import file_fingerprint, json_fingerprint
from src.models.run_provenance import read_model_config

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {"T00": "t00_history_hourly", "T01": "t01_hourly"}


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def package(output):
    files = {p.relative_to(output).as_posix(): file_fingerprint(p) for p in sorted(output.rglob("*"))
             if p.is_file() and p.name not in ("artifact_manifest.json", "SHA256SUMS.txt")}
    save(output / "artifact_manifest.json", {"files": files, "status": json.loads((output / "execution.json").read_text("utf-8"))["status"]})
    files["artifact_manifest.json"] = file_fingerprint(output / "artifact_manifest.json")
    (output / "SHA256SUMS.txt").write_text("".join(f"{h}  {n}\n" for n, h in sorted(files.items())), encoding="utf-8")
    archive = Path(shutil.make_archive(str(output), "zip", output))
    archive.with_suffix(".zip.sha256").write_text(file_fingerprint(archive) + "  " + archive.name + "\n", encoding="ascii")
    print("DOWNLOAD", archive, flush=True)
    return archive


def run_web(*, method="T01", mode="preflight", input_root="/kaggle/input", output_root="/kaggle/working",
            timeout_hours=5.0, seed=0, owner="huy"):
    if method not in CONFIGS or mode not in ("preflight", "pilot") or seed != 0:
        raise ValueError("this handoff supports only T00/T01 seed0 preflight or validation Pilot")
    if not math.isfinite(timeout_hours) or not 0 < timeout_hours <= 5:
        raise ValueError("timeout must be in (0,5] hours")
    if mode == "pilot" and not torch.cuda.is_available():
        raise ValueError("select GPU for Pilot; use preflight mode for CPU checks")
    scratch = Path(tempfile.mkdtemp(prefix="t01-inputs-"))
    data, cache = resolve_inputs(input_root, scratch)
    output = Path(output_root) / f"{owner}_{method}_s0_{mode}_{uuid.uuid4().hex[:8]}"
    output.mkdir(parents=True, exist_ok=False)
    receipt = {"status": "PREFLIGHT_RUNNING", "method": method, "stage": mode, "seed": 0, "owner": owner}
    save(output / "execution.json", receipt)
    started = time.perf_counter()
    try:
        checked = preflight(data, cache, "G5")
        manifest_path = ROOT / "pilot/source_manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text("utf-8"))
            for name, expected in manifest["files"].items():
                if file_fingerprint(ROOT / name) != expected:
                    raise ValueError("source snapshot mismatch: " + name)
        config = ROOT / f"configs/{CONFIGS[method]}.yaml"
        defaults, identifier, reference = read_model_config(config)
        baseline = read_model_config(ROOT / "configs/g5_reference.yaml")[0]
        schedule = "hourly" if method == "T01" else "history_hourly"
        if defaults != dict(baseline, graph_schedule=schedule, relation_attention="none"):
            raise ValueError("T00/T01 changed backbone defaults")
        receipt.update(checked, method=method, stage=mode, seed=0, owner=owner, configuration_id=identifier,
                       configuration_sha256=file_fingerprint(config), graph_schedule=schedule,
                       data_path=str(data), cache_path=str(cache), status="PREFLIGHT_PASS")
        save(output / "preflight.json", receipt)
        if mode == "preflight":
            print(json.dumps(receipt, indent=2), flush=True)
            return output
        fit = output / "fit"
        cmd = [sys.executable, "-u", "-m", "scripts.run_thg_rec", "--model-config", str(config),
            "--cache-reference", str(reference), "--embedding-cache", str(cache),
            "--train-behaviors", str(data / "train/behaviors.tsv"),
            "--dev-behaviors", str(data / "dev/behaviors.tsv"),
            "--news", str(data / "train/news.tsv"), str(data / "dev/news.tsv"),
            "--entity-embeddings", str(data / "train/entity_embedding.vec"), str(data / "dev/entity_embedding.vec"),
            "--split", "validation", "--seed", "0", "--epochs", "3", "--device", "cuda",
            "--output-dir", str(fit)]
        receipt.update(status="RUNNING", command=cmd)
        save(output / "execution.json", receipt)
        print("STARTING", " ".join(cmd), "inspect train.log for progress", flush=True)
        with (output / "train.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=timeout_hours * 3600)
        receipt["exit_code"] = result.returncode
        if result.returncode:
            raise RuntimeError("fit failed; inspect train.log")
        required = ("run_contract.json", "model_provenance.json", "candidate_scores.csv", "epoch_log.json",
                    "temporal_schedule.json", "metrics/overall.csv", "metrics/manifest.json",
                    "per_impression/per_impression.csv", "checkpoints/best.pt", "checkpoints/last.pt")
        for name in required:
            if not (fit / name).is_file():
                raise ValueError("missing artifact: " + name)
        contract = json.loads((fit / "run_contract.json").read_text("utf-8"))
        if contract["graph_schedule"]["mode"] != schedule or contract["model"]["split"] != "validation":
            raise ValueError("wrong schedule/evaluation split")
        log = json.loads((fit / "epoch_log.json").read_text("utf-8"))
        if [r["epoch"] for r in log] != [1, 2, 3]:
            raise ValueError("expected exactly three Pilot epochs")
        for kind in ("best", "last"):
            checkpoint = fit / f"checkpoints/{kind}.pt"
            if checkpoint.with_suffix(".pt.sha256").read_text("ascii").strip() != file_fingerprint(checkpoint):
                raise ValueError("checkpoint checksum mismatch")
        receipt.update(status="COMPLETED", artifact_sha256={p.relative_to(fit).as_posix(): file_fingerprint(p)
                       for p in fit.rglob("*") if p.is_file()})
        print((fit / "metrics/overall.csv").read_text("utf-8"), flush=True)
        return output
    except BaseException as exc:
        receipt.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        receipt["seconds"] = time.perf_counter() - started
        save(output / "execution.json", receipt)
        package(output)
