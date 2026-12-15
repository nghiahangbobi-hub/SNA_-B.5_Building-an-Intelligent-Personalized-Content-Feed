"""Preflight or run one G5/C01/C02/L01 fit; main requires a pilot-derived plan."""
import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time

import torch

from src.baselines.b4_semantic_plm import EmbeddingStore, load_content_config
from src.data_loader.mind_reader import read_news
from src.models.checkpoints import file_fingerprint, json_fingerprint
from src.models.llm_cache import load_llm_cache
from src.models.run_provenance import read_model_config, verify_cache_reference

ROOT = Path(__file__).resolve().parents[1]
METHODS = {"G5": "g5_reference", "C01": "c01_mvp", "C02": "c02_node", "L01": "l01_qwen"}
OWNERS = {"hoang": 0, "phuc": 1, "nhiem": 2}


def source_identity():
    paths = sorted([*ROOT.glob("src/**/*.py"), *ROOT.glob("scripts/*.py"),
                    *ROOT.glob("configs/*.yaml"), *ROOT.glob("configs/*.json"),
                    *ROOT.glob("requirements*.txt")])
    return json_fingerprint({p.relative_to(ROOT).as_posix(): file_fingerprint(p) for p in paths})


def preflight(data, cache, method, cache_reference=None):
    data, cache = Path(data).resolve(), Path(cache).resolve()
    reference = json.loads((ROOT / "configs/research_inputs.json").read_text("utf-8"))
    for name, expected in reference.items():
        if file_fingerprint(data / name) != expected:
            raise ValueError("MIND input fingerprint mismatch: " + name)
    news = read_news([data / "train/news.tsv", data / "dev/news.tsv"])
    if method == "L01":
        _, manifest = load_llm_cache(cache, news, data_kind="MIND-small")
        cache_reference = cache_reference or cache / "cache_reference.json"
    else:
        _, manifest = EmbeddingStore.load(cache, news,
                                          load_content_config(ROOT / "configs/content_baselines_config.yaml"),
                                          data_kind="MIND-small")
        cache_reference = ROOT / "configs/minilm_g5_reference.json"
    identity = verify_cache_reference(manifest, cache_reference)
    return {"status": "PREFLIGHT_PASS", "method": method, "source_identity": source_identity(),
            "data_identity": json_fingerprint(reference), "cache_reference": identity,
            "cache_reference_path": str(Path(cache_reference).resolve()),
            "environment": {"python": platform.python_version(),
                            **{p: version(p) for p in ("torch", "numpy", "scipy", "scikit-learn", "PyYAML")}},
            "cuda_available": torch.cuda.is_available()}


def validate_main_plan(plan, receipt, method, seed):
    if plan.get("status") != "FROZEN" or plan.get("methods") != list(METHODS) or plan.get("seeds") != [0, 1, 2]:
        raise ValueError("main plan must freeze all four methods and seeds 0/1/2")
    if plan.get("source_identity") != receipt["source_identity"] or plan.get("data_identity") != receipt["data_identity"]:
        raise ValueError("main source/data changed after pilot review")
    if plan.get("cache_identities", {}).get(method) != receipt["cache_reference"]["identity_hash"]:
        raise ValueError("main cache changed after pilot review")
    if seed not in plan["seeds"] or type(plan.get("epochs")) is not int or plan["epochs"] < 1:
        raise ValueError("invalid frozen main seed/epoch budget")
    return plan["epochs"]


def command(data, cache, method, seed, stage, output, receipt, epochs):
    data = Path(data).resolve()
    return [sys.executable, "-u", "-m", "scripts.run_thg_rec",
            "--model-config", str(ROOT / f"configs/{METHODS[method]}.yaml"),
            "--cache-reference", receipt["cache_reference_path"],
            "--embedding-cache", str(Path(cache).resolve()),
            "--train-behaviors", str(data / "train/behaviors.tsv"),
            "--dev-behaviors", str(data / "dev/behaviors.tsv"),
            "--news", str(data / "train/news.tsv"), str(data / "dev/news.tsv"),
            "--entity-embeddings", str(data / "train/entity_embedding.vec"), str(data / "dev/entity_embedding.vec"),
            "--split", "validation" if stage == "pilot" else "test",
            "--seed", str(seed), "--epochs", str(epochs), "--device", "cuda",
            "--output-dir", str(Path(output).resolve())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--owner", choices=OWNERS, required=True)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--stage", choices=("preflight", "pilot", "main"), default="preflight")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--main-plan", type=Path)
    parser.add_argument("--remaining-gpu-hours", type=float, default=0)
    parser.add_argument("--timeout-hours", type=float, default=5)
    args = parser.parse_args()
    if not 0 < args.timeout_hours <= 10:
        parser.error("timeout must be in (0,10] hours")
    if args.stage != "preflight" and (not torch.cuda.is_available() or not math.isfinite(args.remaining_gpu_hours)
                                      or args.remaining_gpu_hours < args.timeout_hours):
        parser.error("select GPU and enter current remaining GPU hours >= timeout")
    if args.stage == "main" and OWNERS[args.owner] != args.seed:
        parser.error("main owner/seed must match the three-day assignment")
    if args.output_dir.exists():
        parser.error("output directory must be new")
    receipt = preflight(args.data, args.cache, args.method)
    receipt.update(owner=args.owner, seed=args.seed, stage=args.stage)
    epochs = 3
    if args.stage == "main":
        if args.main_plan is None:
            parser.error("main requires --main-plan after reviewing pilots")
        plan = json.loads(args.main_plan.read_text("utf-8"))
        epochs = validate_main_plan(plan, receipt, args.method, args.seed)
        receipt["main_plan_sha256"] = file_fingerprint(args.main_plan)
    args.output_dir.mkdir(parents=True)
    result_file = args.output_dir / "execution.json"

    def save():
        result_file.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", "utf-8")

    save()
    if args.stage == "preflight":
        print(json.dumps(receipt, indent=2))
        return
    fit = args.output_dir / "fit"
    cmd = command(args.data, args.cache, args.method, args.seed, args.stage, fit, receipt, epochs)
    started = time.perf_counter()
    receipt.update(status="RUNNING", command=cmd)
    save()
    try:
        with (args.output_dir / "train.log").open("w", encoding="utf-8") as log:
            process = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                     timeout=args.timeout_hours * 3600)
        receipt["exit_code"] = process.returncode
        if process.returncode:
            raise RuntimeError("fit failed; inspect train.log")
        for name in ("candidate_scores.csv", "model_provenance.json", "run_contract.json", "epoch_log.json",
                     "metrics/overall.csv", "metrics/manifest.json", "checkpoints/best.pt", "checkpoints/last.pt"):
            if not (fit / name).is_file():
                raise ValueError("missing fit artifact: " + name)
        receipt["artifact_sha256"] = {p.relative_to(fit).as_posix(): file_fingerprint(p)
                                     for p in fit.rglob("*") if p.is_file()}
        receipt["status"] = "COMPLETED"
    except Exception as exc:
        receipt.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        receipt["seconds"] = time.perf_counter() - started
        save()


if __name__ == "__main__":
    main()
