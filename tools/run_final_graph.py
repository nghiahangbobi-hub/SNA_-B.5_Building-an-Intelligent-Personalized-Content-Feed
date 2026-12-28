"""Run the archived graph study in isolation. Defaults to CPU checks."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

VERSION = "4b066ae049c6657665e17e1beac0d7b290890a8abe91d77f5e75994dbb87a440"


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--code", required=True, type=Path, help="Evidence/Code from submission")
    p.add_argument("--mode", choices=("smoke", "preflight", "main"), default="smoke")
    p.add_argument("--data", type=Path, help="Parent of train and dev")
    p.add_argument("--cache", type=Path, help="Directory with frozen MiniLM embeddings")
    p.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    p.add_argument("--arm", choices=("train_only", "transductive", "both"), default="both")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    code = args.code.resolve()
    archive = code / "frozen.zip"
    if sha(archive) != VERSION:
        p.error("Frozen study SHA-256 mismatch")
    if args.mode == "smoke":
        subprocess.run([sys.executable, "-I", str(code / "smoke.py")], check=True)
        return
    if not all((args.data, args.cache, args.output)):
        p.error("Provide --data, --cache and a NEW --output directory")
    for name, expected in json.loads((code / "research_inputs.json").read_text()).items():
        if sha(args.data / name) != expected:
            p.error("Input SHA-256 mismatch: " + name)
    args.output.mkdir(parents=True, exist_ok=False)
    arms = ["train_only", "transductive"] if args.arm == "both" else [args.arm]
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(archive) as z:
            z.extractall(tmp)
        sys.path.insert(0, tmp)
        from graph_study import run
        run(args.data.resolve(), args.cache.resolve(), args.output.resolve(), args.mode,
            ("hoang", "phuc", "nhiem")[args.seed], args.seed, arms, VERSION)


if __name__ == "__main__":
    main()
