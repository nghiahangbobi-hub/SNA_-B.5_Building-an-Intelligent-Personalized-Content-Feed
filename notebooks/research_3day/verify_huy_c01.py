"""Execute notebook preflight locally on CPU and test the exact embedded source."""
import argparse
import gc
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVIDENCE = ROOT / "docs/c01_huy_seed0/evidence"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONUTF8"] = "1"


def main(mount):
    started = time.perf_counter()
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    notebook = json.loads((HERE / "huy-c01-pilot-seed-0.ipynb").read_text("utf-8"))
    namespace = {}
    for i, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        text = "".join(cell["source"])
        if "from IPython.display" in text:
            continue
        print("EXECUTING NOTEBOOK CELL", i, flush=True)
        exec(compile(text, f"huy-notebook-cell-{i}", "exec"), namespace)
        if "RUN_PILOT = True" in text:
            namespace.update(RUN_PILOT=False, STRICT_TEAM_ENVIRONMENT=False, INPUT_ROOT=str(mount),
                             OUTPUT_ROOT=str(ROOT / "outputs/research/huy_c01_cpu_preflight"))
    source, output = namespace["SOURCE"], namespace["OUTPUT"]
    assert namespace["RECEIPT"]["status"] == "PREFLIGHT_PASS"
    assert not (output / "fit").exists()
    shutil.copyfile(output / "execution.json", EVIDENCE / "local_cpu_preflight.json")
    # pytest uses the byte-identical embedded source, not the CRLF checkout.
    shutil.copytree(ROOT / "tests", source / "tests", ignore=shutil.ignore_patterns("__pycache__"))
    cmd = [sys.executable, "-m", "pytest", "tests/test_thg_rec.py", "tests/test_thg_graph.py",
           "tests/test_research_extensions.py", "tests/test_temporal_leakage.py", "-q", "-p", "no:cacheprovider",
           "--basetemp", str(ROOT / "outputs/research/huy_c01_pytest_tmp"),
           "--junitxml", str(EVIDENCE / "cpu_tests.xml")]
    # Avoid pytest deleting a previous basetemp; each verification uses a new namespace.
    import uuid
    cmd[cmd.index("--basetemp") + 1] += "_" + uuid.uuid4().hex[:8]
    with (EVIDENCE / "cpu_tests.log").open("w", encoding="utf-8") as f:
        result = subprocess.run(cmd, cwd=source, stdout=f, stderr=subprocess.STDOUT)
    print((EVIDENCE / "cpu_tests.log").read_text("utf-8"), flush=True)
    assert result.returncode == 0, "CPU tests failed"
    post_checks(source, output, notebook, started)


def post_checks(source, output, notebook, started):
    # Real intervention: after nonzero context weights, news/user context must change model outputs.
    sys.path.insert(0, str(source / "tests"))
    from test_research_extensions import variant
    import torch
    _, model = variant("C01")
    model.eval()
    with torch.no_grad():
        model.news_context_weight.fill_(0.25)
        model.user_context_weight.fill_(0.25)
        history = torch.tensor([[1, 2, 0], [2, 0, 0]])
        candidates = torch.tensor([[1, 2], [2, 3]])
        users = torch.zeros(2, dtype=torch.long)
        original = model(history, candidates, users, phase="score")
        model.fusion_context.news_score[1:] += 2.0
        news_changed = model(history, candidates, users, phase="score")
        model.fusion_context.user_mean += 2.0
        user_changed = model(history, candidates, users, phase="score")
        assert not torch.allclose(original, news_changed), "News context not used in scoring"
        assert not torch.allclose(news_changed, user_changed), "User context not used in scoring"
    checkpoint_checks = []
    from src.models.checkpoints import json_fingerprint
    for pattern in ("hoang_G5*.zip", "phuc_C02*.zip", "nhiem_L01*.zip"):
        path = next(HERE.glob(pattern))
        with zipfile.ZipFile(path) as z:
            contract = json.loads(z.read("fit/run_contract.json"))
            log = json.loads(z.read("fit/epoch_log.json"))
            best = max(log, key=lambda e: e["validation"]["ndcg@10"])["epoch"]
            for kind, epoch in (("best", best), ("last", 3)):
                with z.open(f"fit/checkpoints/{kind}.pt") as f:
                    payload = torch.load(io.BytesIO(f.read()), weights_only=True, map_location="cpu")
                assert payload["contract"] == contract and payload["contract_hash"] == json_fingerprint(contract)
                assert payload["kind"] == kind and payload["epoch"] == epoch
                if kind == "last":
                    assert payload["optimizer_state"] is not None and payload["random_state"] is not None
                checkpoint_checks.append({"archive": path.name, "checkpoint": kind, "epoch": epoch,
                                          "contract_matches": True, "weights_only_load": True})
                del payload
                gc.collect()
    # Schema validation when installed is additional to compiling every cell.
    schema = "NOT_RUN: nbformat unavailable"
    if importlib.util.find_spec("nbformat"):
        import nbformat
        nbformat.validate(nbformat.from_dict(notebook))
        schema = "PASS"
    value = {"status": "PASS", "cpu_only": True, "gpu_training_performed": False,
             "notebook_cpu_cells_executed": True, "real_mind_fit_performed": False,
             "real_data_preflight": str(output), "schema_validation": schema,
             "news_context_intervention": "PASS", "user_context_intervention": "PASS",
             "team_checkpoint_metadata": checkpoint_checks, "seconds": time.perf_counter() - started}
    (EVIDENCE / "local_verification.json").write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(value, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, help="local private input bundle directory; may also set SNA_C01_INPUT_ROOT")
    parser.add_argument("--post-only", action="store_true", help="reuse the existing local preflight receipt")
    args = parser.parse_args()
    if args.post_only:
        receipt = json.loads((EVIDENCE / "local_cpu_preflight.json").read_text("utf-8"))
        source = Path(receipt["cache_reference_path"]).parents[1]
        sys.path.insert(0, str(source))
        os.chdir(source)
        notebook = json.loads((HERE / "huy-c01-pilot-seed-0.ipynb").read_text("utf-8"))
        post_checks(source, "see local_cpu_preflight.json", notebook, time.perf_counter())
    else:
        supplied = args.input_root or os.environ.get("SNA_C01_INPUT_ROOT")
        if not supplied:
            parser.error("set --input-root or SNA_C01_INPUT_ROOT; private inputs are not bundled in Git")
        root = Path(supplied).expanduser().resolve()
        if not root.is_dir():
            parser.error("--input-root must point to an existing directory")
        main(root)
