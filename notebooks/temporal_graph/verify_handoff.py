"""Execute only CPU preflight cells of a built temporal notebook."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def verify(path, input_root):
    notebook = json.loads(path.read_text("utf-8"))
    scope = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        code = "".join(cell["source"])
        compile(code, path.name, "exec")
        if "from IPython.display" in code:
            code = code.split("from IPython.display", 1)[0]
        exec(compile(code, path.name, "exec"), scope)
        if 'MODE = "preflight"' in code:
            scope.update(INPUT_ROOT=str(input_root), OUTPUT_ROOT=str(ROOT / "outputs/research/t01_notebook_cpu"))
    with zipfile.ZipFile(io.BytesIO(scope["blob"])) as z:
        compiled = 0
        for name, digest in scope["manifest"]["files"].items():
            data = z.read(name)
            assert hashlib.sha256(data).hexdigest() == digest
            if name.endswith(".py"):
                compile(data, name, "exec")
                compiled += 1
    output = scope["OUTPUT"]
    receipt = json.loads((output / "execution.json").read_text("utf-8"))
    assert receipt["status"] == "PREFLIGHT_PASS" and not (output / "fit").exists()
    with zipfile.ZipFile(output.with_suffix(".zip")) as z:
        assert z.testzip() is None
        hashes = json.loads(z.read("artifact_manifest.json"))["files"]
        assert all(hashlib.sha256(z.read(n)).hexdigest() == h for n, h in hashes.items())
    result = {"notebook": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "status": "CPU_PREFLIGHT_PASS", "training_performed": False, "source_python_compiled": compiled,
              "source_archive_sha256": hashlib.sha256(scope["blob"]).hexdigest(), "receipt": receipt}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--notebook", type=Path, required=True)
    p.add_argument("--input-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    output_path = args.output.resolve()
    # This program never permits the notebook Pilot mode or any CUDA allocation.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    result = verify(args.notebook.resolve(), args.input_root.resolve())
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "receipt"}, indent=2))
