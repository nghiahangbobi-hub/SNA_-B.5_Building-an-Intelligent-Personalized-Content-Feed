"""Audit the three supplied pilot ZIPs and build Huy's source-pinned notebook."""
import ast
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVIDENCE = ROOT / "docs/c01_huy_seed0/evidence"


def digest(value):
    return hashlib.sha256(value).hexdigest()


def canonical(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def stream_hash(f):
    h = hashlib.sha256()
    for b in iter(lambda: f.read(1024 * 1024), b""):
        h.update(b)
    return h.hexdigest()


def snapshot(notebook):
    n = json.loads(notebook.read_text("utf-8"))
    for c in n["cells"]:
        if c["cell_type"] != "code":
            continue
        tree = ast.parse("".join(c["source"]))
        for call in ast.walk(tree):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "b64decode":
                return base64.b64decode(ast.literal_eval(call.args[0])), "".join(c["source"])
    raise ValueError("No embedded source in " + str(notebook))


def audit_zip(path):
    with zipfile.ZipFile(path) as z:
        receipt = json.loads(z.read("execution.json"))
        contract = json.loads(z.read("fit/run_contract.json"))
        manifest = json.loads(z.read("fit/metrics/manifest.json"))
        provenance = json.loads(z.read("fit/model_provenance.json"))
        assert receipt["status"] == "COMPLETED" and receipt["exit_code"] == 0
        assert receipt["stage"] == "pilot" and receipt["seed"] == 0
        hashes = {}
        for name, expected in receipt["artifact_sha256"].items():
            assert ".." not in Path(name).parts and not Path(name).is_absolute()
            with z.open("fit/" + name) as f:
                hashes[name] = stream_hash(f)
            assert hashes[name] == expected, (path.name, name)
        for kind in ("best", "last"):
            assert z.read(f"fit/checkpoints/{kind}.pt.sha256").decode().strip() == hashes[f"checkpoints/{kind}.pt"]
        assert manifest["status"] == "completed" and manifest["protocol"] == "gts_clean" and manifest["split"] == "validation"
        log = json.loads(z.read("fit/epoch_log.json"))
        assert [e["epoch"] for e in log] == [1, 2, 3]
        best = max(log, key=lambda e: e["validation"]["ndcg@10"])
        assert best["epoch"] == provenance["model_config"]["chosen_epoch"]
        keys, impressions, candidates = hashlib.sha256(), 0, 0
        import math
        with z.open("fit/candidate_scores.csv") as binary:
            for row in csv.DictReader(io.TextIOWrapper(binary, encoding="utf-8", newline="")):
                ids, scores = json.loads(row["candidate_ids"]), json.loads(row["scores"])
                assert len(ids) == len(scores) and all(math.isfinite(v) for v in scores)
                keys.update((json.dumps([row["source"], row["impression_id"], ids], separators=(",", ":")) + "\n").encode())
                impressions += 1
                candidates += len(ids)
        with z.open("fit/per_impression/per_impression.csv") as binary:
            assert sum(1 for _ in csv.DictReader(io.TextIOWrapper(binary, encoding="utf-8"))) == impressions
        with path.open("rb") as f:
            archive_hash = stream_hash(f)
        return {"archive": path.name, "archive_sha256": archive_hash, "receipt": receipt,
                "contract": contract, "evaluation_config": manifest["evaluation_config"],
                "evaluator_code_sha256": manifest["code_sha256"], "artifact_files_verified": len(hashes),
                "candidate_keys_sha256": keys.hexdigest(), "impressions": impressions, "candidates": candidates,
                "chosen_epoch": best["epoch"], "checks": "PASS: completion, fit artifact hashes, checkpoint sidecars, epoch selection, finite scores, per-impression count"}


def build():
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    audits = [audit_zip(next(HERE.glob(pattern))) for pattern in ("hoang_G5*.zip", "phuc_C02*.zip", "nhiem_L01*.zip")]
    g5 = audits[0]
    for a in audits:
        for field in ("source_identity", "data_identity", "environment"):
            assert a["receipt"][field] == g5["receipt"][field]
        for field in ("source_files", "implementation_revision", "data", "graph", "cutoff", "selection"):
            assert a["contract"][field] == g5["contract"][field]
        assert dict(a["contract"]["model"], encoder="plm") == g5["contract"]["model"]
        for field in ("candidate_keys_sha256", "impressions", "candidates", "evaluation_config", "evaluator_code_sha256"):
            assert a[field] == g5[field]
    blob, bootstrap = snapshot(HERE / "hoang_seed0.ipynb")
    for name in ("phuc_seed1.ipynb", "nhiem_seed2.ipynb"):
        assert snapshot(HERE / name)[0] == blob
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        manifest = json.loads(z.read("pilot/source_manifest.json"))
        assert canonical(manifest["files"]) == g5["receipt"]["source_identity"]
        assert "snapshot-sha256:" + digest(z.read("pilot/source_manifest.json")) == g5["contract"]["implementation_revision"]
        changes = []
        for name, expected in manifest["files"].items():
            content = z.read(name)
            assert digest(content) == expected
            if name.endswith(".py"):
                compile(content, name, "exec")
            local = (ROOT / name).read_bytes()
            if local != content:
                kind = "line_endings_only" if local.replace(b"\r\n", b"\n") == content.replace(b"\r\n", b"\n") else "content_changed"
                changes.append({"path": name, "difference": kind})
        assert not [x for x in changes if x["difference"] == "content_changed"], changes
    expected = {k: g5["contract"][k] for k in ("model", "source_files", "implementation_revision", "data", "graph", "cutoff", "selection")}
    expected.update(source_identity=g5["receipt"]["source_identity"], data_identity=g5["receipt"]["data_identity"],
                    cache_identity=g5["receipt"]["cache_reference"]["identity_hash"],
                    environment=g5["receipt"]["environment"], impressions=g5["impressions"],
                    candidate_keys_sha256=g5["candidate_keys_sha256"], evaluation_config=g5["evaluation_config"])
    dump(EVIDENCE / "team_pilot_audit.json", {"pilots": audits, "source_archive_sha256": digest(blob),
         "source_files": len(manifest["files"]), "workspace_vs_snapshot": changes})
    dump(EVIDENCE / "expected_team_contract.json", expected)
    cells = []

    def md(text):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})

    def code(text):
        compile(text, f"cell-{len(cells)}", "exec")
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(True)})

    md("# Huy — C01 MVP Pilot seed 0\n\nMột fit THG-Rec G5 + context gate MVP 3 news + 1 user, seed 0, 3 epoch, MIND-small, gts_clean, validation ngày 14/11/2019. Chọn best validation nDCG@10 (tie: epoch sớm nhất). MiniLM frozen **384** chiều, hidden THG-Rec **256**.\n\nAdd Input duy nhất: **dienquochuy/c01-pilot-inputs-20261212-183616, Version 1**. GPU T4, Internet off. Không cần Qwen/cache L01, source dataset khác hoặc ZIP bổ sung. Source nhúng giống byte-for-byte ba Pilot Hoàng/Phúc/Nhiệm; source_snapshot cũ ở dataset được bỏ qua.\n\nSave Version → Save & Run All chạy đúng một Pilot C01. Không có chế độ Main. Trên CPU, đặt RUN_PILOT=False để chỉ kiểm dữ liệu/graph/contract. Kết quả chỉ hợp lệ khi execution.json ghi COMPLETED và ZIP đủ checksum.\n")
    code('RUN_PILOT = True\nSTRICT_TEAM_ENVIRONMENT = True  # giữ nguyên trên Kaggle\nTIMEOUT_HOURS = 5.0\nINPUT_ROOT = "/kaggle/input"\nOUTPUT_ROOT = "/kaggle/working"\n')
    md("## 1. Source chính thức và helper Pilot\nGiải nén source vào /tmp; kiểm SHA-256 toàn bộ 71 file. Không git clone, không tải encoder, không sửa implementation/config.\n")
    code(bootstrap)
    code("EXPECTED = " + repr(expected) + "\n" + (HERE / "huy_c01_support.py").read_text("utf-8"))
    md("## 2. GPU và dependencies\nKiểm versions chính xác của ba Pilot đã hoàn tất. Không tự cài package hoặc đổi runtime. Nếu môi trường Kaggle thay đổi, dừng trước training để review.\n")
    code('RUNTIME = check_dependencies(EXPECTED["environment"], strict=STRICT_TEAM_ENVIRONMENT)\ncheck_source(SOURCE, EXPECTED)\n')
    md("## 3. Input paths, fingerprints và Run Contract (CPU)\nHỗ trợ mount Kaggle đã giải nén, hai ZIP bên trong, hoặc Kaggle_Shared_Inputs.zip. Từ chối input trùng/khác hash. Dựng lại graph và context, kiểm candidate keys/order với cả ba Pilot trước training.\n")
    code('from scripts.research_notebook import resolve_inputs\nSCRATCH = Path(tempfile.mkdtemp(prefix="huy-c01-inputs-"))\nDATA, CACHE = resolve_inputs(INPUT_ROOT, SCRATCH)\nprint("DATA", DATA, "CACHE", CACHE, flush=True)\nOUTPUT = Path(OUTPUT_ROOT) / ("huy_C01_s0_pilot_" + uuid.uuid4().hex[:8])\nOUTPUT.mkdir(parents=True, exist_ok=False)\ntry:\n    RECEIPT = preflight_c01(SOURCE, DATA, CACHE, EXPECTED)\n    RECEIPT.update(status="PREFLIGHT_PASS", runtime=RUNTIME, source_archive_sha256=hashlib.sha256(blob).hexdigest())\n    write_json(OUTPUT / "preflight.json", RECEIPT)\n    write_json(OUTPUT / "execution.json", RECEIPT)\n    write_json(OUTPUT / "planned_run_contract.json", RECEIPT["planned_run_contract"])\n    shutil.copyfile(SOURCE / "pilot/source_manifest.json", OUTPUT / "source_manifest.json")\nexcept BaseException as exc:\n    write_json(OUTPUT / "execution.json", {"status":"FAILED_PREFLIGHT", "error":f"{type(exc).__name__}: {exc}"})\n    package_output(OUTPUT)\n    raise\n')
    md("## 4. Training, chọn checkpoint và evaluation validation\nRunner chính thức train đúng 3 epoch; chấm validation mỗi epoch, lưu best/last + optimizer/RNG, reload best và đối chiếu scores rồi gọi evaluator chung. Log nằm ở train.log; xem file này khi cell đang chạy. Bước CPU ở trên không fit.\n")
    code('if RUN_PILOT:\n    run_c01_pilot(SOURCE, DATA, CACHE, OUTPUT, RECEIPT, EXPECTED, timeout_hours=TIMEOUT_HOURS)\nelse:\n    print("CPU PREFLIGHT ONLY — no training, no experiment metrics")\n    package_output(OUTPUT)\n')
    md("## 5. Tải artifact\nZIP có execution.json, train.log, fit/run_contract.json, model_provenance.json, epoch_log.json, candidate_scores.csv, metrics/, per_impression/, checkpoints/best.pt và last.pt. Bổ sung planned contract, preflight, source manifest, artifact_manifest.json và SHA256SUMS.txt. ZIP checksum ở file .zip.sha256 bên cạnh. Khi lỗi/timeout thông thường, giữ ZIP FAILED để truy vết; Kaggle cưỡng bức dừng có thể không chạy được finally.\n")
    code('from IPython.display import FileLink, display\nfor path in sorted(Path(OUTPUT_ROOT).glob(OUTPUT.name + ".zip*")):\n    display(FileLink(str(path)))\nprint("FINAL STATUS:", json.loads((OUTPUT / "execution.json").read_text("utf-8"))["status"])\n')
    for i, cell in enumerate(cells):
        cell["id"] = f"huy-c01-{i:02d}"
    notebook = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
                "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                "language_info": {"name": "python"}, "kaggle": {"isGpuEnabled": True, "isInternetEnabled": False}}}
    path = HERE / "huy-c01-pilot-seed-0.ipynb"
    dump(path, notebook)
    dump(EVIDENCE / "notebook_build.json", {"notebook": str(path), "sha256": digest(path.read_bytes()),
         "cells": len(cells), "code_cells_compiled": sum(c["cell_type"] == "code" for c in cells),
         "source_files_compiled": sum(k.endswith(".py") for k in manifest["files"]), "source_archive_sha256": digest(blob)})
    print("BUILT", path, digest(path.read_bytes()), flush=True)


if __name__ == "__main__":
    build()
