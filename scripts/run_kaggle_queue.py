"""Run prepared private Kaggle packages within quota and collect verified main experiments."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
from statistics import mean, stdev
import subprocess
import sys
import time
import zipfile

ACTIVE = {"SUBMITTING", "QUEUED", "RUNNING"}
CACHE = {"news_ids.json": "a090b643c053cfd5e5cdc88aaed583f0e5331159cd54b1b49b828b11a3a20ff5",
         "embeddings.npy": "67c7418a18f67b02049e7005db2d29bb9071372b359354d1b01bf45c9e6715d6"}
EXPECTED_CASES = {(g, p, s) for g in ("G1", "G5") for p in ("gts_static", "random") for s in range(5)} | {
    (g, "gts_clean", s) for g in ("G5_without_R1", "G5_without_R3", "G5_without_R4", "G5_without_R2_R5") for s in range(3)}


def reservation(job, now):
    if job["status"] not in ACTIVE:
        return 0.0
    elapsed = max(0, now - job.get("running_since", now)) / 3600
    return max(.5, job["budget_hours"] - elapsed) if job["status"] == "RUNNING" else job["budget_hours"]


def select_jobs(jobs, remaining_hours, now, *, max_active=2, margin=.25):
    slots = max_active - sum(job["status"] in ACTIVE for job in jobs)
    available = remaining_hours - sum(reservation(job, now) for job in jobs) - margin
    selected = []
    for job in jobs:
        if slots > 0 and job["status"] == "PREPARED" and job["budget_hours"] <= available:
            selected.append(job)
            available -= job["budget_hours"]
            slots -= 1
    return selected


def refresh_budgets(jobs, known_runs):
    observed = defaultdict(list)
    for run in known_runs.values():
        if run.get("observed_hours", 0) > 0:
            observed[run["graph"], run["protocol"]].append(run["observed_hours"])
    for job in jobs:
        if job["status"] != "PREPARED":
            continue
        costs = []
        for task in job["tasks"]:
            measurements = observed.get((task["graph"], task["protocol"]))
            costs.append(max(measurements) * 1.15 + .1 if measurements else task.get("estimated_hours", job["budget_hours"]))
        job["budget_hours"] = max(costs)


def load_plan(packages_dir, skip):
    plan = json.loads((packages_dir / "batches-plan.json").read_text(encoding="utf-8"))
    jobs, cases = [], set()
    for index, item in enumerate(plan):
        if index in skip:
            continue
        folder = packages_dir / f"batch-{index:02d}"
        metadata = json.loads((folder / "kernel-metadata.json").read_text(encoding="utf-8"))
        if (not metadata["is_private"] or not metadata["enable_gpu"]
                or metadata["id"].split("/")[-1] != item["slug"]):
            raise ValueError(f"{folder}: invalid package identity/privacy/accelerator")
        code = folder / metadata["code_file"]
        if hashlib.sha256(code.read_bytes()).hexdigest() != item["kernel_script_sha256"]:
            raise ValueError(f"{folder}: prepared script changed")
        if item["budget_hours"] <= 0 or len(item["tasks"]) != 2 or {t["gpu"] for t in item["tasks"]} != {0, 1}:
            raise ValueError(f"{folder}: invalid task lanes or budget")
        for task in item["tasks"]:
            key = task["graph"], task["protocol"], task["seed"]
            if key in cases or key not in EXPECTED_CASES or task["epochs"] != (6 if task["graph"] == "G1" else 9):
                raise ValueError(f"duplicate or invalid main training case: {key}")
            cases.add(key)
        jobs.append(dict(ref=metadata["id"], package=str(folder), status="PREPARED",
                         tasks=item["tasks"], budget_hours=item["budget_hours"],
                         source_zip_sha256=item["source_zip_sha256"], script_sha256=item["kernel_script_sha256"],
                         metadata_sha256=hashlib.sha256((folder / "kernel-metadata.json").read_bytes()).hexdigest()))
    return jobs


def load_accounts(path, jobs):
    if path is None:
        if len({j['ref'].split('/')[0] for j in jobs}) > 1:
            raise ValueError('multiple owners require explicit account configuration')
        return {}
    accounts = json.loads(path.read_text(encoding='utf-8'))
    if not accounts or not isinstance(accounts, dict):
        raise ValueError('accounts must map usernames to credential directories, in priority order')
    for owner, directory in accounts.items():
        credentials = json.loads((Path(directory) / 'kaggle.json').read_text(encoding='utf-8'))
        if credentials.get('username') != owner or not credentials.get('key'):
            raise ValueError(f'{owner}: credential identity mismatch')
    if {j['ref'].split('/')[0] for j in jobs} - accounts.keys():
        raise ValueError('a package owner has no configured account')
    return accounts


def eligible_jobs(jobs, quotas, now, accounts, not_before):
    if not_before is not None and now < not_before.timestamp():
        return []
    selected = []
    for owner in accounts:
        owned = [j for j in jobs if j['ref'].split('/')[0] == owner]
        ready = select_jobs(owned, float(quotas[owner]['remaining'].rstrip('h')), now)
        if not selected and owner == next(iter(accounts)) and owned and all(j['status'] == 'PREPARED' for j in owned) and not ready:
            return []
        selected.extend(ready)
    return selected


def account_environment(config_dir):
    environment = os.environ.copy()
    if config_dir is not None:
        for name in ('KAGGLE_USERNAME', 'KAGGLE_KEY', 'KAGGLE_API_TOKEN'):
            environment.pop(name, None)
        environment['KAGGLE_CONFIG_DIR'] = str(config_dir)
    return environment


def cli(*args, log=None, timeout=120, config_dir=None):
    command = [sys.executable, "-m", "kaggle", *map(str, args)]
    environment = account_environment(config_dir)
    if log:
        with log.open("w", encoding="utf-8") as handle:
            subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=True, timeout=timeout, env=environment)
        return ""
    return subprocess.check_output(command, text=True, encoding="utf-8", stderr=subprocess.STDOUT, timeout=timeout, env=environment)


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def verify_run(folder, task, protocol=None):
    protocol = protocol or task["protocol"]
    manifest = json.loads((folder / "metrics/manifest.json").read_text(encoding="utf-8"))
    declaration = json.loads((folder / "model_provenance.json").read_text(encoding="utf-8"))
    config = declaration["model_config"]
    if not (manifest["status"] == "completed" and manifest["split"] == "test"
            and manifest["protocol"] == protocol and manifest["seed"] == task["seed"] == declaration["seed"]
            and config["graph"] == task["graph"] and config["epochs"] == task["epochs"]
            and config["torch"] == "2.11.0+cu130"
            and ("libraries" not in manifest or manifest["libraries"].get("numpy") == "2.1.3")
            and len(config["epoch_log"]) == task["epochs"] and config["chosen_epoch"] == task["epochs"]
            and (config["dimension"], config["heads"], config["batch_size"]) == (256, 16, 64)
            and config["text"]["cache_files"] == CACHE
            and manifest["split_stats"]["impressions"] == (23013 if protocol == "random" else 73152)):
        raise ValueError(f"{folder}: main experiment configuration mismatch")
    if protocol != "gts_clean" and manifest["evaluation_impressions_in_training"] != 0:
        raise ValueError(f"{folder}: evaluation impressions used for training")
    for artifact in manifest["artifacts"]:
        stored = Path(artifact["path"])
        with (folder / stored.parent.name / stored.name).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != artifact["sha256"]:
                raise ValueError(f"{folder}: artifact checksum mismatch")
    if protocol == "gts_static":
        clean = verify_run(folder / "paired_clean", task, "gts_clean")
        if clean["model_declaration"]["model_config"]["epoch_log"] != config["epoch_log"]:
            raise ValueError("paired clean and static training differ")
    return manifest


def case_key(run):
    return f"{run['graph']}|{run['protocol']}|{run['seed']}"


def kernel_status(text):
    status = next((s for s in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED",
                              "RUNNING", "QUEUED", "NEW_SCRIPT") if s in text), None)
    if status is None:
        raise ValueError(text)
    return "QUEUED" if status == "NEW_SCRIPT" else status


def freeze_analysis(repo, destination):
    raw = subprocess.check_output(["git", "archive", "--format=zip", "HEAD", "src", "scripts", "configs"], cwd=repo)
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for name in archive.namelist():
            if not (destination / name).resolve().is_relative_to(destination.resolve()):
                raise ValueError("unsafe archive path")
        archive.extractall(destination)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()


def collect(state, root, analysis_python):
    known = state["known_runs"]
    def invoke(module, args, log):
        with log.open("w", encoding="utf-8") as handle:
            subprocess.run([analysis_python, "-m", module, *map(str, args)], cwd=root / "analysis-source",
                           stdout=handle, stderr=subprocess.STDOUT, check=True)
    for graph in ("G1", "G5"):
        reference = Path(known[f"{graph}|gts_static|0"]["path"]) / "paired_clean"
        for seed in range(5):
            pair = f"{graph}|{seed}"
            static, random = known.get(f"{graph}|gts_static|{seed}"), known.get(f"{graph}|random|{seed}")
            if not static or not random or pair in state["collected_e1"]:
                continue
            target = root / "verified/e1" / graph / f"seed-{seed}"
            if target.exists():
                target = target.with_name(target.name + f"-retry-{time.time_ns()}")
            invoke("scripts.summarize_e1_main", ["--graph", graph, "--seed", seed,
                   "--static-run", static["path"], "--random-run", random["path"], "--reference", reference,
                   "--output-dir", target], root / "logs" / f"collect-{graph}-s{seed}.log")
            state["collected_e1"].append(pair)
            state.setdefault("collected_e1_paths", {})[pair] = str(target)
    ablations, refs = [], {}
    for run in known.values():
        if run["graph"].startswith("G5_without_"):
            reference = known.get(f"G5|gts_static|{run['seed']}")
            if reference:
                ablations.append(Path(run["path"]))
                refs[run["seed"]] = Path(reference["path"]) / "paired_clean"
    signature = sorted(str(path) for path in ablations)
    if signature and signature != state.get("collected_e4"):
        target = root / "verified/e4" / f"snapshot-{len(ablations):02d}"
        if target.exists():
            target = target.with_name(target.name + f"-retry-{time.time_ns()}")
        invoke("scripts.summarize_e4", ["--references", *refs.values(), "--ablations", *ablations,
               "--output-dir", target], root / "logs" / f"collect-e4-{len(ablations):02d}.log")
        state["collected_e4"] = signature
        state["latest_e4_summary"] = str(target / "summary.csv")
    rows = []
    for run in known.values():
        if run["graph"] not in ("G1", "G5"):
            continue
        folder = Path(run["path"])
        phases = [(run["protocol"], folder)]
        if run["protocol"] == "gts_static":
            phases.append(("gts_clean", folder / "paired_clean"))
        for protocol, directory in phases:
            manifest = json.loads((directory / "metrics/manifest.json").read_text(encoding="utf-8"))
            rows.extend(dict(graph=run["graph"], protocol=protocol, seed=run["seed"], metric=row["metric"],
                             mean=row["mean"], n_impressions=row["n_impressions"]) for row in manifest["overall"])
    groups = defaultdict(list)
    for row in rows:
        groups[row["graph"], row["protocol"], row["metric"]].append(row)
    summary = [dict(graph=g, protocol=p, metric=m, n_seeds=len(values),
                    seeds=" ".join(str(row["seed"]) for row in sorted(values, key=lambda row: row["seed"])),
                    mean=mean(row["mean"] for row in values),
                    std=stdev(row["mean"] for row in values) if len(values) > 1 else None)
               for (g, p, m), values in sorted(groups.items())]
    for name, table in (("e1_by_seed.csv", rows), ("e1_summary.csv", summary)):
        with (root / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(table[0])); writer.writeheader(); writer.writerows(table)


def run(args):
    jobs = load_plan(args.packages_dir, set(args.skip))
    accounts = load_accounts(args.accounts, jobs)
    if args.not_before is not None and args.not_before.tzinfo is None:
        raise ValueError('--not-before requires an explicit UTC offset')
    if args.dry_run:
        print(json.dumps(dict(packages=len(jobs), training_tasks=sum(len(j["tasks"]) for j in jobs),
                              jobs=[dict(ref=j["ref"], budget_hours=j["budget_hours"]) for j in jobs]), indent=2))
        return
    root = args.state_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(exist_ok=True)
    lock = (root / "queue.lock").open("a+b")
    lock.seek(0); lock.write(b"0"); lock.flush(); lock.seek(0)
    if sys.platform == "win32":
        import msvcrt
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = root / "state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        fields = ("ref", "tasks", "script_sha256", "metadata_sha256")
        if [[j[k] for k in fields] for j in state["jobs"]] != [[j[k] for k in fields] for j in jobs]:
            raise ValueError("saved queue differs from prepared packages")
        if any(job["status"] == "SUBMITTING" for job in state["jobs"]):
            raise ValueError("uncertain previous submission; inspect remote status before resuming")
        for item in state["known_runs"].values():
            verify_run(Path(item["path"]), item)
    else:
        seed_runs = json.loads(args.seed_runs.read_text(encoding="utf-8"))
        known = {case_key(run): run for run in seed_runs}
        pending = {case_key(task) for job in jobs for task in job["tasks"]}
        if len(known) != len(seed_runs) or pending & known.keys():
            raise ValueError("duplicate or already-completed training case in queue")
        if {(r["graph"], r["protocol"], r["seed"]) for r in seed_runs} | {
                (t["graph"], t["protocol"], t["seed"]) for j in jobs for t in j["tasks"]} != EXPECTED_CASES:
            raise ValueError("completed and pending cases must cover the 32 planned main experiments")
        for item in seed_runs:
            verify_run(Path(item["path"]), item)
        state = dict(jobs=jobs, known_runs=known, collected_e1=[], queue_status="initializing",
                     analysis_commit=freeze_analysis(args.repo_dir, root / "analysis-source"))
    if state.get('not_before') not in (None, args.not_before.isoformat() if args.not_before else None):
        raise ValueError('saved start time differs; inspect state before resuming')
    state['not_before'] = args.not_before.isoformat() if args.not_before else None
    state['account_priority'] = list(accounts)
    state["pid"] = os.getpid()
    save(state_path, state)
    signature = None
    while True:
        try:
            for job in state["jobs"]:
                if job["status"] in ("PREPARED", "VERIFIED"):
                    continue
                ref = job["ref"] + (f"/{job['version']}" if job.get("version") else "")
                config_dir = accounts.get(job['ref'].split('/')[0])
                text = cli("kernels", "status", ref, config_dir=config_dir)
                status = kernel_status(text)
                job["status"] = status
                if status == "RUNNING":
                    job.setdefault("running_since", time.time())
                if status in ("ERROR", "CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED"):
                    state["queue_status"] = "failed"
                    save(state_path, state)
                    try:
                        cli("kernels", "output", ref, "-p", root / "raw" / job["ref"].split("/")[-1],
                            "--force", log=root / "logs" / f"failed-{job['ref'].split('/')[-1]}.log", timeout=1800, config_dir=config_dir)
                    except (subprocess.SubprocessError, OSError):
                        pass
                    raise RuntimeError(f"{ref}: {text}")
                if status == "COMPLETE":
                    output = root / "raw" / job["ref"].split("/")[-1]
                    cli("kernels", "output", ref, "-p", output, "--force", log=root / "logs" / f"download-{output.name}.log", timeout=1800, config_dir=config_dir)
                    batch = output / "main-batch"
                    snapshot = json.loads((batch / "batch.json").read_text(encoding="utf-8"))
                    if snapshot["source_zip_sha256"] != job["source_zip_sha256"] or snapshot["tasks"] != job["tasks"]:
                        raise ValueError(f"{ref}: wrong source snapshot or task list")
                    for task in job["tasks"]:
                        folder = batch / f"{task['graph']}-{task['protocol']}-s{task['seed']}"
                        verify_run(folder, task)
                        status_file = batch / (folder.name + ".status.json")
                        timing = json.loads(status_file.read_text(encoding="utf-8"))
                        if timing["status"] != "completed":
                            raise ValueError(f"{ref}: task did not finish")
                        hours = (datetime.fromisoformat(timing["finished_utc"]) - datetime.fromisoformat(timing["started_utc"])).total_seconds() / 3600
                        state["known_runs"][case_key(task)] = dict(task, path=str(folder), observed_hours=hours)
                    job["status"] = "VERIFIED"
                    save(state_path, state)
            current = sorted(state["known_runs"])
            if current != signature:
                collect(state, root, args.analysis_python)
                signature = current
            if all(job["status"] == "VERIFIED" for job in state["jobs"]):
                if len(state["known_runs"]) != 32 or len(state["collected_e1"]) != 10 or len(state.get("collected_e4", [])) != 12:
                    raise ValueError("queue ended without all expected verified results")
                state["queue_status"] = "complete"
                state["updated_utc"] = datetime.now(timezone.utc).isoformat()
                save(state_path, state)
                (root / "progress.txt").write_text("Đã hoàn tất và xác minh 32/32 lượt huấn luyện.\nE1: e1_summary.csv\nE4: " + state["latest_e4_summary"] + "\n", encoding="utf-8")
                break
            stopping = (root / "stop-after-active").exists()
            if stopping and not any(j["status"] in ACTIVE for j in state["jobs"]):
                state["queue_status"] = "stopped_after_active"
                save(state_path, state)
                (root / "progress.txt").write_text("Đã dừng gửi lượt mới; các lượt đang chạy đã được thu kết quả.\n", encoding="utf-8")
                break
            quotas = {owner: next(row for row in csv.DictReader(cli('quota', '--csv', config_dir=directory).splitlines())
                                  if row['resource'] == 'GPU')
                      for owner, directory in (accounts or {'default': None}).items()}
            state.pop('error', None)
            before_start = args.not_before is not None and time.time() < args.not_before.timestamp()
            state.update(quotas=quotas, queue_status='waiting_for_start' if before_start else
                         ('running' if any(j['status'] in ACTIVE for j in state['jobs']) else 'waiting_for_quota'))
            if not accounts:
                state['quota'] = quotas['default']
            refresh_budgets(state["jobs"], state["known_runs"])
            selected = [] if stopping or before_start else (eligible_jobs(state['jobs'], quotas, time.time(), accounts, args.not_before)
                       if accounts else select_jobs(state['jobs'], float(quotas['default']['remaining'].rstrip('h')), time.time()))
            for job in selected:
                folder = Path(job["package"])
                metadata = json.loads((folder / "kernel-metadata.json").read_text(encoding="utf-8"))
                if (hashlib.sha256((folder / metadata["code_file"]).read_bytes()).hexdigest() != job["script_sha256"]
                        or hashlib.sha256((folder / "kernel-metadata.json").read_bytes()).hexdigest() != job["metadata_sha256"]):
                    raise ValueError(f"{folder}: package changed while waiting")
                job["status"] = "SUBMITTING"
                save(state_path, state)
                text = cli("kernels", "push", "-p", job["package"], "--accelerator", "NvidiaTeslaT4", timeout=300,
                           config_dir=accounts.get(job['ref'].split('/')[0]))
                match = re.search(r"Kernel version (\d+) successfully pushed", text)
                if not match or job["ref"] not in text:
                    raise RuntimeError("submission outcome uncertain: " + text)
                job.update(status="QUEUED", version=int(match.group(1)), submitted_utc=datetime.now(timezone.utc).isoformat())
                save(state_path, state)
            if selected:
                state['queue_status'] = 'running'
            state["updated_utc"] = datetime.now(timezone.utc).isoformat()
            save(state_path, state)
            lines = [f"Trạng thái: {state['queue_status']}", f"Đã xác minh: {len(state['known_runs'])}/32 lượt huấn luyện",
                     'Quota GPU còn lại: ' + ', '.join(f"{owner}: {quota['remaining']}" for owner, quota in quotas.items()),
                     'Bắt đầu gửi từ: ' + (state['not_before'] or 'ngay khi đủ quota'),
                     "Cập nhật (giờ Việt Nam): " + datetime.now(timezone(timedelta(hours=7))).strftime("%d/%m/%Y %H:%M"),
                     "Các lượt đã gửi tiếp tục chạy trên Kaggle. Máy này cần bật để gửi lượt mới và tải kết quả."]
            (root / "progress.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            if stopping and not any(j["status"] in ACTIVE for j in state["jobs"]):
                state["queue_status"] = "stopped_after_active"
                save(state_path, state)
                (root / "progress.txt").write_text("Đã dừng gửi lượt mới; các lượt đang chạy đã được thu kết quả.\n", encoding="utf-8")
                break
            delay = 60 if any(j['status'] in ACTIVE for j in state['jobs']) else 300
            if before_start:
                delay = max(1, min(delay, args.not_before.timestamp() - time.time()))
            for _ in range(int(delay // 60)):
                time.sleep(60)
            if delay % 60:
                time.sleep(delay % 60)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            message = str(error.output or error)
            if not any(j["status"] == "SUBMITTING" for j in state["jobs"]) and not any(code in message for code in ("401", "403")):
                state.update(queue_status="waiting_for_connection", error=message[-4000:])
                save(state_path, state)
                (root / "progress.txt").write_text("Đang chờ kết nối Kaggle; chưa gửi thêm lượt mới.\n", encoding="utf-8")
                time.sleep(60)
                continue
            state.update(queue_status="needs_attention", error=message[-4000:])
            save(state_path, state)
            (root / "progress.txt").write_text("Hàng đợi cần kiểm tra; xem error trong state.json.\n", encoding="utf-8")
            raise
        except Exception as error:
            state.update(queue_status="needs_attention", error=str(error), updated_utc=datetime.now(timezone.utc).isoformat())
            save(state_path, state)
            (root / "progress.txt").write_text("Hàng đợi cần kiểm tra; xem error trong state.json.\n", encoding="utf-8")
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages-dir", type=Path, required=True)
    parser.add_argument("--seed-runs", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--analysis-python", default=sys.executable)
    parser.add_argument("--repo-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--skip", nargs="*", type=int, default=[0])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument('--accounts', type=Path, help='Local JSON mapping account names to credential directories, in submission priority order')
    parser.add_argument('--not-before', type=datetime.fromisoformat, help='Earliest submission timestamp, including UTC offset')
    run(parser.parse_args())


if __name__ == "__main__":
    main()
