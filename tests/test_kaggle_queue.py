"""Quota reservations include already-running jobs and never exceed two sessions."""

import hashlib
import json
from datetime import datetime, timezone

import pytest

from scripts.run_kaggle_queue import (CACHE, account_environment, eligible_jobs, kernel_status,
                                     load_accounts, refresh_budgets, reservation, select_jobs, verify_run)


def job(name, status, budget, started=None):
    item = dict(ref=name, status=status, budget_hours=budget)
    if started is not None:
        item["running_since"] = started
    return item


def test_running_gpu_time_is_reserved_before_new_submission():
    now = 10_000
    active = job("active", "RUNNING", 4.2, now - 3600)
    heavy = job("heavy", "PREPARED", 2.1)
    small = job("small", "PREPARED", 1.2)
    assert select_jobs([active, heavy, small], 5.0, now) == [small]


def test_queued_job_reserves_its_entire_budget():
    queued = job("queued", "QUEUED", 3.4)
    candidate = job("next", "PREPARED", 2.1)
    assert reservation(queued, 100_000) == 3.4
    assert select_jobs([queued, candidate], 5.5, 100_000) == []


def test_at_most_two_sessions_are_selected_even_with_fresh_quota():
    pending = [job(str(i), "PREPARED", 1.5) for i in range(4)]
    assert select_jobs(pending, 30, 0) == pending[:2]


def test_running_job_that_exceeds_estimate_still_has_a_tail_reservation():
    active = job("slow", "RUNNING", 2, 0)
    assert reservation(active, 3 * 3600) == .5
    assert select_jobs([active, job("next", "PREPARED", 1)], 1.5, 3 * 3600) == []


def test_second_submission_cannot_spend_the_same_remaining_quota():
    pending = [job(str(i), "PREPARED", 2) for i in range(3)]
    assert select_jobs(pending, 4, 0) == pending[:1]


def test_runtime_measurements_only_rebudget_unsubmitted_jobs():
    task = dict(graph="G1", protocol="random", estimated_hours=2.2)
    pending = dict(job("pending", "PREPARED", 2.2), tasks=[task])
    active = dict(job("active", "RUNNING", 2.2, 0), tasks=[task])
    refresh_budgets([pending, active], {"done": dict(graph="G1", protocol="random", observed_hours=1.5)})
    assert pending["budget_hours"] == 1.5 * 1.15 + .1
    assert active["budget_hours"] == 2.2


@pytest.mark.parametrize("numpy_version", [None, "2.1.3", "2.4.0"])
def test_e1_and_clean_manifest_runtime_schemas(tmp_path, numpy_version):
    config = dict(graph="G1", epochs=6, chosen_epoch=6, dimension=256, heads=16, batch_size=64,
                  torch="2.11.0+cu130", epoch_log=[{"epoch": i} for i in range(1, 7)], text={"cache_files": CACHE})
    for protocol, folder in (("gts_static", tmp_path), ("gts_clean", tmp_path / "paired_clean")):
        metrics = folder / "metrics"
        metrics.mkdir(parents=True)
        content = b"metric,mean\nauc,0.6\n"
        (metrics / "overall.csv").write_bytes(content)
        manifest = dict(status="completed", split="test", protocol=protocol, seed=0,
                        split_stats={"impressions": 73152}, evaluation_impressions_in_training=0,
                        model_declaration={"model_config": config}, artifacts=[dict(
                            path="metrics/overall.csv", sha256=hashlib.sha256(content).hexdigest())])
        if protocol == "gts_clean" or numpy_version is not None:
            manifest["libraries"] = {"numpy": "2.1.3" if protocol == "gts_clean" else numpy_version}
        (metrics / "manifest.json").write_text(json.dumps(manifest))
        (folder / "model_provenance.json").write_text(json.dumps({"seed": 0, "model_config": config}))
    task = dict(graph="G1", seed=0, epochs=6, protocol="gts_static")
    if numpy_version == "2.4.0":
        with pytest.raises(ValueError, match="configuration mismatch"):
            verify_run(tmp_path, task)
    else:
        assert verify_run(tmp_path, task)["protocol"] == "gts_static"


@pytest.mark.parametrize("state", ["NEW_SCRIPT", "QUEUED"])
def test_initial_remote_states_reserve_a_full_session(state):
    status = kernel_status(f'owner/package has status "KernelWorkerStatus.{state}"')
    pending = job("starting", status, 3.4)
    assert reservation(pending, 100_000) == 3.4


def test_two_accounts_get_independent_quota_and_priority():
    jobs = [job(f'{owner}/{i}', 'PREPARED', 2) for owner in ('second', 'first') for i in range(3)]
    quotas = {'first': {'remaining': '5.00h'}, 'second': {'remaining': '3.00h'}}
    chosen = eligible_jobs(jobs, quotas, 100, {'first': '/a', 'second': '/b'}, None)
    assert [j['ref'] for j in chosen] == ['first/0', 'first/1', 'second/0']


def test_start_gate_prevents_early_submission_on_both_accounts():
    start = datetime(2026, 12, 5, 7, tzinfo=timezone.utc)
    jobs = [job('first/a', 'PREPARED', 2), job('second/b', 'PREPARED', 2)]
    accounts = {'first': '/a', 'second': '/b'}
    quotas = {owner: {'remaining': '30.00h'} for owner in accounts}
    assert eligible_jobs(jobs, quotas, start.timestamp() - .01, accounts, start) == []
    assert eligible_jobs(jobs, quotas, start.timestamp(), accounts, start) == jobs


def test_running_account_reservation_does_not_spend_other_account_quota():
    jobs = [job('first/active', 'RUNNING', 4, 0), job('first/next', 'PREPARED', 2),
            job('second/next', 'PREPARED', 2)]
    quotas = {owner: {'remaining': '3.00h'} for owner in ('first', 'second')}
    assert eligible_jobs(jobs, quotas, 3600, dict.fromkeys(quotas), None) == [jobs[2]]


def test_first_submission_waits_for_priority_account_quota():
    jobs = [job('first/a', 'PREPARED', 2), job('second/b', 'PREPARED', 2)]
    quotas = {'first': {'remaining': '0.00h'}, 'second': {'remaining': '30.00h'}}
    assert eligible_jobs(jobs, quotas, 0, dict.fromkeys(quotas), None) == []
    jobs[0]['status'] = 'VERIFIED'
    assert eligible_jobs(jobs, quotas, 0, dict.fromkeys(quotas), None) == [jobs[1]]


def test_account_credentials_are_isolated_from_inherited_environment(monkeypatch):
    for name in ('KAGGLE_USERNAME', 'KAGGLE_KEY', 'KAGGLE_API_TOKEN'):
        monkeypatch.setenv(name, 'inherited')
    monkeypatch.setenv('KAGGLE_CONFIG_DIR', '/original')
    scoped = account_environment('/second')
    assert scoped['KAGGLE_CONFIG_DIR'] == '/second'
    assert not {'KAGGLE_USERNAME', 'KAGGLE_KEY', 'KAGGLE_API_TOKEN'} & scoped.keys()
    assert account_environment(None)['KAGGLE_CONFIG_DIR'] == '/original'


def test_account_map_rejects_credentials_for_the_wrong_owner(tmp_path):
    credentials = tmp_path / 'kaggle.json'
    credentials.write_text(json.dumps({'username': 'actual', 'key': 'test-only'}))
    config = tmp_path / 'accounts.json'
    config.write_text(json.dumps({'expected': str(tmp_path)}))
    with pytest.raises(ValueError, match='identity mismatch'):
        load_accounts(config, [job('expected/a', 'PREPARED', 2)])
    with pytest.raises(ValueError, match='explicit account'):
        load_accounts(None, [job('first/a', 'PREPARED', 2), job('second/b', 'PREPARED', 2)])
