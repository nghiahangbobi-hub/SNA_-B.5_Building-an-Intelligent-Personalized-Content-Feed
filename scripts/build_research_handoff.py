"""Generate standalone Kaggle notebooks with an embedded, checksum-pinned source archive."""
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

from src.models.run_provenance import BASE_COMMIT

ROOT = Path(__file__).resolve().parents[1]


def build():
    files = sorted([*ROOT.glob("src/**/*.py"), *ROOT.glob("scripts/*.py"),
                    *ROOT.glob("configs/*.yaml"), *ROOT.glob("configs/*.json"),
                    *ROOT.glob("requirements*.txt")])
    payloads = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in files}
    manifest = {"base_commit": BASE_COMMIT,
                "files": {name: hashlib.sha256(value).hexdigest() for name, value in payloads.items()}}
    payloads["pilot/source_manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name, value in sorted(payloads.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 15, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            bundle.writestr(info, value)
    encoded = base64.b64encode(buffer.getvalue()).decode()
    digest = hashlib.sha256(buffer.getvalue()).hexdigest()
    directory = ROOT / "notebooks/research_3day"
    directory.mkdir(parents=True, exist_ok=True)
    for name, owner, seed, method, cache in (
        ("hoang_seed0", "hoang", 0, "C01", False),
        ("phuc_seed1", "phuc", 1, "C02", False),
        ("nhiem_seed2", "nhiem", 2, "L01", False),
        ("nhiem_cache_llm", "nhiem", 0, "L01", True),
    ):
        intro = ("# Chạy nghiên cứu trong 3 ngày\n\n"
                 "Add Input: MIND/MiniLM từ Kaggle_Shared_Inputs.zip. L01 cần thêm llm_cache.zip; "
                 "main cần main_plan.json. Source mới nằm sẵn trong notebook; source_snapshot.zip cũ được bỏ qua.\n\n"
                 "Mặc định preflight không fit. Khi chạy pilot: GPU T4, Internet off, điền quota thực tế. "
                 "Pilot tất cả dùng SEED=0 để so sánh validation; main dùng seed theo chủ tài khoản. "
                 "Mỗi Save & Run All chỉ chạy một method. Đổi METHOD lần lượt G5, C01, C02, L01 cho main.\n\n"
                 "Notebook cache: chỉ Nhiệm tạo một lần, GPU + Internet on; MODE='cache'. "
                 "Chạy cell cài requirements-llm trước khi tạo cache. Upload llm_cache.zip thành private dataset dùng chung.\n\n"
                 "Tải ZIP ở Output khi xong/lỗi. Nếu Kaggle cưỡng bức dừng, ZIP có thể chưa được tạo; giữ output/log còn lại.")
        settings = (f'OWNER = "{owner}"\nMETHOD = "{method}"\n'
                    f'MAIN_SEED = {seed}\nSEED = 0  # pilot=0; main: đổi thành MAIN_SEED\n'
                    'MODE = "preflight"  # preflight | pilot | main | cache (notebook cache)\n'
                    'REMAINING_GPU_HOURS = 0.0  # điền số dư thực tế khi chạy GPU\n'
                    'TIMEOUT_HOURS = 5.0  # cần nhỏ hơn giới hạn session và quota của bạn\n'
                    'MAIN_PLAN = None  # main: Add Input chứa main_plan.json đã khóa\n')
        bootstrap = (
            "import base64, hashlib, io, json, os, sys, tempfile, zipfile\n"
            "from pathlib import Path\n"
            f"blob = base64.b64decode({encoded!r})\n"
            f"assert hashlib.sha256(blob).hexdigest() == {digest!r}\n"
            "SOURCE = Path(tempfile.mkdtemp(prefix='sna-source-'))\n"
            "with zipfile.ZipFile(io.BytesIO(blob)) as bundle:\n"
            "    for name in bundle.namelist():\n"
            "        assert (SOURCE / name).resolve().is_relative_to(SOURCE)\n"
            "    bundle.extractall(SOURCE)\n"
            "manifest = json.loads((SOURCE / 'pilot/source_manifest.json').read_text())\n"
            "for name, expected in manifest['files'].items():\n"
            "    assert hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() == expected, name\n"
            "os.chdir(SOURCE)\nsys.path.insert(0, str(SOURCE))\n"
            "print('SOURCE_VERIFIED', hashlib.sha256(blob).hexdigest())\n")
        install = ("# Chỉ chạy cell này trong notebook cache, trước MODE='cache'.\n"
                   "# Bật Internet để cài/tải weights; chưa khởi chạy GPU fit trong cell này.\n"
                   "# import subprocess, sys\n"
                   "# subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', 'requirements-llm.txt'], check=True)\n")
        run = ("from scripts.research_notebook import run_web\n"
               "run_web(owner=OWNER, seed=SEED, method=METHOD, mode=MODE,\n"
               "        remaining_gpu_hours=REMAINING_GPU_HOURS, timeout_hours=TIMEOUT_HOURS,\n"
               f"        main_plan=MAIN_PLAN, build_llm={cache!r})\n")
        cells = [{"cell_type": "markdown", "metadata": {}, "source": intro.splitlines(True)}]
        for code in (settings, bootstrap, install, run):
            cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                          "source": code.splitlines(True)})
        notebook = {"nbformat": 4, "nbformat_minor": 5,
                    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                 "language_info": {"name": "python"},
                                 "kaggle": {"isGpuEnabled": False, "isInternetEnabled": False}},
                    "cells": cells}
        for i, cell in enumerate(cells):
            cell["id"] = f"research-cell-{i}"
        (directory / f"{name}.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", "utf-8", newline="\n")
    (directory / "handoff_manifest.json").write_text(json.dumps({
        "source_archive_sha256": digest, "files": len(payloads),
        "notebooks": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.glob("*.ipynb"))}
    }, indent=2) + "\n", "utf-8", newline="\n")
    print(f"Generated 4 notebooks, {len(payloads)} source files, archive {len(buffer.getvalue())} bytes")


if __name__ == "__main__":
    build()
