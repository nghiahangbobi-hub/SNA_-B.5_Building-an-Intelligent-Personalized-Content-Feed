"""Resolve web-mounted inputs and launch a single reproducible notebook job."""
import json
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import uuid
import zipfile

from src.models.checkpoints import file_fingerprint


def safe_extract(archive, destination):
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(archive) as bundle:
        for item in bundle.infolist():
            relative = Path(item.filename)
            if relative.is_absolute() or ".." in relative.parts or "\\" in item.filename:
                raise ValueError("unsafe archive path")
            if not (destination / relative).resolve().is_relative_to(destination) or stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError("archive path escapes destination")
        bundle.extractall(destination)
    return destination


def exactly_one(paths, label):
    paths = list(paths)
    if len(paths) != 1:
        raise ValueError(f"expected one {label}; found {len(paths)}; mount only one input version")
    return paths[0]


def resolve_inputs(mount, scratch, *, llm=False, need_cache=True):
    mount, scratch = Path(mount), Path(scratch)
    roots = [mount]
    raw = list(mount.rglob("train/behaviors.tsv"))
    archives = list(mount.rglob("mind_raw.zip"))
    if not raw and not archives:
        outer = exactly_one(mount.rglob("Kaggle_Shared_Inputs.zip"), "shared input bundle")
        roots.append(safe_extract(outer, scratch / "shared"))
        archives = list(roots[-1].rglob("mind_raw.zip"))
    if archives:
        archive = exactly_one(archives, "mind_raw.zip")
        if file_fingerprint(archive) != "eb6cca565520c84f9bb8e09bcb849847b53f698928b9a618416d63d0a4f4f654":
            raise ValueError("raw archive hash mismatch")
        data = safe_extract(archive, scratch / "mind")
    else:
        data = exactly_one(raw, "MIND train/behaviors.tsv").parents[1]
    if not need_cache:
        return data, None
    cache_archives = [p for root in roots for p in root.rglob("llm_cache.zip" if llm else "minilm_cache.zip")]
    if cache_archives:
        archive = exactly_one(cache_archives, "embedding archive")
        if not llm and file_fingerprint(archive) != "d221282541d4f17dd857443227d0599f7d7eca8f116131a76fddafa90d412342":
            raise ValueError("MiniLM archive hash mismatch")
        roots.append(safe_extract(archive, scratch / "cache"))
    hits = []
    for root in roots:
        for manifest in root.rglob("manifest.json"):
            if not (manifest.parent / "embeddings.npy").is_file():
                continue
            model = json.loads(manifest.read_text("utf-8")).get("embedding_policy", {}).get("model_id")
            expected = "Qwen/Qwen3-Embedding-0.6B" if llm else "sentence-transformers/all-MiniLM-L6-v2"
            if model == expected:
                hits.append(manifest.parent)
    return data, exactly_one(set(hits), "matching embedding cache")


def run_web(*, owner, seed, method, mode, remaining_gpu_hours, timeout_hours=5, input_root="/kaggle/input",
            output_root="/kaggle/working", main_plan=None, build_llm=False):
    if mode not in ("preflight", "pilot", "main", "cache"):
        raise ValueError("mode must be preflight, pilot, main or cache")
    if build_llm and mode not in ("preflight", "cache"):
        raise ValueError("cache notebook accepts preflight/cache only")
    scratch = Path(tempfile.mkdtemp(prefix="sna-inputs-"))
    data, cache = resolve_inputs(input_root, scratch, llm=method == "L01", need_cache=not build_llm)
    output = Path(output_root) / f"{owner}_{method}_s{seed}_{mode}_{uuid.uuid4().hex[:8]}"
    if build_llm:
        from scripts.run_research import ROOT
        hashes = json.loads((ROOT / "configs/research_inputs.json").read_text("utf-8"))
        for name, expected in hashes.items():
            if file_fingerprint(data / name) != expected:
                raise ValueError("raw input fingerprint mismatch: " + name)
        if mode == "preflight":
            print("RAW_INPUT_PREFLIGHT_PASS; cache not built. Set MODE='cache', enable GPU and Internet.")
            return
        import torch
        import math
        if mode != "cache" or not torch.cuda.is_available() or not math.isfinite(remaining_gpu_hours) or remaining_gpu_hours < timeout_hours:
            raise ValueError("cache job requires GPU and verified quota >= timeout")
        output.mkdir(parents=True)
        cmd = [sys.executable, "-u", "-m", "scripts.cache_llm_embeddings", "--news",
               str(data / "train/news.tsv"), str(data / "dev/news.tsv"),
               "--output-dir", str(output / "llm_cache")]
    else:
        cmd = [sys.executable, "-u", "-m", "scripts.run_research", "--method", method,
               "--owner", owner, "--seed", str(seed), "--stage", mode,
               "--data", str(data), "--cache", str(cache), "--output-dir", str(output),
               "--remaining-gpu-hours", str(remaining_gpu_hours), "--timeout-hours", str(timeout_hours)]
        if mode == "main":
            plan = Path(main_plan) if main_plan else exactly_one(Path(input_root).rglob("main_plan.json"), "frozen main_plan.json")
            cmd += ["--main-plan", str(plan)]
    print("Starting:", " ".join(cmd), flush=True)
    try:
        # The training wrapper owns the fit timeout and writes its failure receipt.
        # Killing that wrapper first could orphan its GPU training child.
        subprocess.run(cmd, check=True, **({"timeout": timeout_hours * 3600} if build_llm else {}))
        if build_llm:
            shutil.make_archive(str(output / "llm_cache"), "zip", output / "llm_cache")
    finally:
        if output.exists():
            archive = shutil.make_archive(str(output), "zip", output)
            print("Download output:", archive, flush=True)
