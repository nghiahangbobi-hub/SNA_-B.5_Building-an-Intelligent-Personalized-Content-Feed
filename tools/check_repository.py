"""Non-destructive, standard-library pre-publication checks for this repository."""
from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 50 * 1024**2
# Exact-byte exceptions: existing historical result archive and small E0 source bundle.
# Do not delete or rewrite them without an approved migration.
LEGACY_ARCHIVES = {
    "results/e0_eda/mind_small_outputs_r4fixed.zip": "435fe1f36da58b48c73c8a97144011215362d8831eda8e6db3ee3bcfaeaae5aa",
    "notebooks/e0_eda/mind_small_e0_graphs.zip": "fcc5bbdc2dba7401a65c565046bc37885c63c99e643c60042afa30c28a9c97f0",
}
ARCHIVES = {".zip", ".7z", ".rar", ".tar", ".gz"}
WEIGHTS = {".pt", ".pth", ".ckpt", ".safetensors", ".npy", ".npz"}
PRIVATE_NAMES = {"kaggle.json", "credentials.json", ".env", "id_rsa", "id_ed25519"}
SOURCE_EXTS = {".py", ".md", ".json", ".ipynb", ".yaml", ".yml", ".ps1", ".txt", ".cff"}
# Deliberately heuristic: names are printed, never the matching secret value.
SECRET_PATTERNS = (
    re.compile(r"KGAT_[A-Za-z0-9_-]{20,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,}"),
    re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----"),
)
LOCAL_PATH = re.compile(r"[A-Za-z]:[\\\\/]+Users[\\\\/]+", re.I)


def git_files(include_untracked: bool) -> list[str]:
    # Only this explicit checkout is trusted for this invocation; no global config changes.
    cmd = ["git", "-c", f"safe.directory={ROOT.as_posix()}", "ls-files", "-z", "--cached"]
    if include_untracked:
        cmd += ["--others", "--exclude-standard"]
    output = subprocess.check_output(cmd, cwd=ROOT)
    return sorted(set(p.decode("utf-8") for p in output.split(b"\0") if p))


def inspect_path(relative: str, root: Path = ROOT) -> tuple[list[str], list[str]]:
    errors, warnings = [], []
    f = root / relative
    if not f.is_file():
        return errors, warnings
    if f.stat().st_size > MAX_BYTES:
        errors.append("file exceeds 50 MiB publication guard")
    suffix, name = f.suffix.lower(), f.name.lower()
    if suffix in ARCHIVES:
        if relative in LEGACY_ARCHIVES:
            with f.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != LEGACY_ARCHIVES[relative]:
                errors.append("historical archive SHA-256 changed; review provenance")
            elif relative.startswith("results/"):
                warnings.append("historical E0 archive retained; review data rights before release")
        else:
            errors.append("archive belongs in local/private artifact storage")
    if suffix in WEIGHTS:
        errors.append("model weight/cache belongs in local/private storage")
    if name in PRIVATE_NAMES or name.endswith((".pem", ".key", ".pfx", ".p12")) or (name.startswith(".env.") and name != ".env.example"):
        errors.append("potential credential filename; review without exposing contents")
    if (relative.startswith(("outputs/", "data/MINDsmall_train/", "data/MINDsmall_dev/")) or relative.startswith("data/raw/") or
        relative.startswith("data/cache/") or relative.startswith("data/splits/") or
        relative.startswith("results/e3_thg/thg-seed-")):
        errors.append("generated or raw research data path")
    if suffix in SOURCE_EXTS and relative != "tools/check_repository.py" and f.stat().st_size < 5 * 1024**2:
        try:
            s = f.read_text(encoding="utf-8")
        except UnicodeError:
            warnings.append("non-UTF-8 text; review encoding")
        else:
            if any(p.search(s) for p in SECRET_PATTERNS):
                errors.append("potential token/private-key pattern")
            if LOCAL_PATH.search(s):
                errors.append("machine-specific Windows user path; use parameter or sanitize copy")
    return errors, warnings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-untracked", action="store_true", help="also review non-ignored local publication candidates (never stages them)")
    args = parser.parse_args()
    errors = warnings = 0
    files = git_files(args.include_untracked)
    for rel in files:
        es, ws = inspect_path(rel)
        for msg in es:
            print(f"ERROR {rel}: {msg}")
        for msg in ws:
            print(f"WARNING {rel}: {msg}")
        errors += len(es)
        warnings += len(ws)
    print(f"Checked {len(files)} paths; {errors} error(s), {warnings} warning(s).")
    print("Heuristic check only; manual review of research/data rights and history is still required.")
    return int(errors > 0)


if __name__ == "__main__":
    sys.exit(main())
