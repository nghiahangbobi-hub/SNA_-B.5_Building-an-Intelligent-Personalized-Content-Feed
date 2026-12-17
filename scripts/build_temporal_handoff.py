"""Build new T01/T00 notebooks without overwriting the frozen four-Pilot handoff."""
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

from src.models.run_provenance import BASE_COMMIT

ROOT = Path(__file__).resolve().parents[1]


def build():
    files = sorted([*ROOT.glob("src/**/*.py"), *ROOT.glob("scripts/*.py"), *ROOT.glob("configs/*.yaml"),
                    *ROOT.glob("configs/*.json"), *ROOT.glob("requirements*.txt")])
    payloads = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in files}
    manifest = {"base_commit": BASE_COMMIT, "files": {n: hashlib.sha256(v).hexdigest() for n, v in payloads.items()}}
    payloads["pilot/source_manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for n, v in sorted(payloads.items()):
            info = zipfile.ZipInfo(n, date_time=(2026, 12, 16, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, v)
    blob = buffer.getvalue()
    digest = hashlib.sha256(blob).hexdigest()
    bootstrap = ("import base64, hashlib, io, json, os, sys, tempfile, zipfile\nfrom pathlib import Path\n"
        f"blob = base64.b64decode({base64.b64encode(blob).decode()!r})\n"
        f"assert hashlib.sha256(blob).hexdigest() == {digest!r}\n"
        "SOURCE = Path(tempfile.mkdtemp(prefix='thg-t01-source-'))\n"
        "with zipfile.ZipFile(io.BytesIO(blob)) as z:\n"
        "    for n in z.namelist():\n"
        "        assert not Path(n).is_absolute() and '..' not in Path(n).parts and '\\\\' not in n\n"
        "        assert (SOURCE / n).resolve().is_relative_to(SOURCE)\n"
        "    z.extractall(SOURCE)\n"
        "manifest = json.loads((SOURCE / 'pilot/source_manifest.json').read_text('utf-8'))\n"
        "for n, h in manifest['files'].items():\n"
        "    assert hashlib.sha256((SOURCE / n).read_bytes()).hexdigest() == h, n\n"
        "os.chdir(SOURCE)\nsys.path.insert(0, str(SOURCE))\nprint('SOURCE_VERIFIED', hashlib.sha256(blob).hexdigest())\n")
    directory = ROOT / "notebooks/temporal_graph"
    directory.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for method, name in (("T01", "huy-t01-hourly-pilot-seed-0"), ("T00", "huy-t00-history-control-seed-0")):
        intro = (f"# {method}: graph theo giờ — Pilot seed 0\n\n"
            "T01 học trên History + clicks nguồn trước đầu mỗi giờ; T00 giữ graph History nhưng dùng cùng minibatch theo giờ. "
            "Giữ G5/MiniLM384, hidden256, loss/optimizer/hyperparameters gốc; không ghép C01/C02/Qwen. "
            "Validation ngày14, seed0, 3epoch; best validation nDCG@10, earliest tie.\n\n"
            "Add Input: dienquochuy/c01-pilot-inputs-20261212-183616 Version1. Không cần input bổ sung. "
            "Source mới nhúng sẵn, khác snapshot Pilot cũ có chủ đích; notebook cũ không bị ghi đè.\n\n"
            "Mặc định MODE='preflight': CPU, Internet off. Khi tự chạy Pilot, chọn T4, đổi MODE='pilot', Save & Run All. "
            "Một version chỉ một fit; dùng notebook còn lại cho đối chứng. Handoff này không có chế độ Main. "
            "T01 cache các toán tử động theo giờ trong /tmp; graph tĩnh tái sử dụng, không cache embedding đã học qua optimizer steps. "
            "Preflight không chứng minh tăng điểm/tốc độ hoặc CUDA readiness.\n")
        settings = f'METHOD = "{method}"\nMODE = "preflight"\nTIMEOUT_HOURS = 5.0\nINPUT_ROOT = "/kaggle/input"\nOUTPUT_ROOT = "/kaggle/working"\n'
        dependencies = ("from importlib.metadata import version\nimport torch\n"
            "EXPECTED_ENV = {'torch':'2.11.0+cu130','numpy':'2.1.3','scipy':'1.16.3','scikit-learn':'1.6.1','PyYAML':'6.0.3'}\n"
            "print('ENV', {p:version(p) for p in EXPECTED_ENV}, 'CUDA', torch.cuda.is_available())\n"
            "if MODE == 'pilot':\n"
            "    assert torch.cuda.is_available(), 'Select GPU for Pilot'\n"
            "    assert all(version(p)==v for p,v in EXPECTED_ENV.items()), 'Review changed Kaggle environment before comparison'\n")
        run = ("from scripts.temporal_notebook import run_web\n"
            "OUTPUT = run_web(method=METHOD, mode=MODE, input_root=INPUT_ROOT, output_root=OUTPUT_ROOT, timeout_hours=TIMEOUT_HOURS)\n"
            "from IPython.display import FileLink, display\n"
            "display(FileLink(str(OUTPUT.with_suffix('.zip'))))\n"
            "display(FileLink(str(OUTPUT.with_suffix('.zip.sha256'))))\n")
        cells = [{"cell_type": "markdown", "metadata": {}, "source": intro.splitlines(True)}]
        for text in (settings, bootstrap, dependencies, run):
            compile(text, name, "exec")
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(True)})
        for i, c in enumerate(cells):
            c["id"] = f"{method.lower()}-{i}"
        notebook = {"nbformat": 4, "nbformat_minor": 5, "cells": cells, "metadata": {
            "kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"},
            "language_info": {"name": "python"}, "kaggle": {"isGpuEnabled": False, "isInternetEnabled": False}}}
        path = directory / f"{name}.ipynb"
        path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (directory / "handoff_manifest.json").write_text(json.dumps({"source_archive_sha256": digest,
        "source_files": len(files), "notebooks": hashes}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    build()
