"""The monitor distinguishes observations, historical failures, and stale state."""

from datetime import datetime, timedelta, timezone
import json
import os

from scripts.watch_kaggle_queue import observe, process_alive, render


def state():
    return dict(pid=123, queue_status='running', updated_utc='2026-12-05T02:00:00+00:00',
                known_runs={}, jobs=[dict(ref='owner/sna-main-batch-01-date', status='RUNNING', version=2,
                tasks=[dict(graph='G1', protocol='random', seed=3, epochs=6)],
                failed_attempts=[dict(status='ERROR', version=1)])])


def test_observations_do_not_copy_credentials_or_claim_new_transitions_on_start():
    current = state()
    current['credentials'] = {'key': 'never-write-this'}
    events = observe(None, current)
    assert events[0]['event'] == 'monitor_started'
    assert events[1]['event'] == 'initial_job_snapshot'
    assert 'never-write-this' not in json.dumps(events)
    assert observe(current, current) == []


def test_only_actual_state_changes_create_transition_events():
    before, after = state(), state()
    after['jobs'][0]['status'] = 'VERIFIED'
    assert observe(before, after) == [dict(event='job_status', ref='owner/sna-main-batch-01-date',
                                         status='VERIFIED', version=2)]


def test_historical_failure_is_not_reported_as_a_current_error(tmp_path):
    now = datetime(2026, 12, 5, 2, tzinfo=timezone.utc)
    output = render(state(), tmp_path, now, True)
    assert 'Đang chạy' in output
    assert 'Lịch sử: 1 lần lỗi trước đó' in output
    assert 'LỖI HIỆN TẠI:' not in output
    assert 'không phải log trực tiếp' in output


def test_dead_coordinator_and_stale_snapshot_are_visible(tmp_path):
    now = datetime(2026, 12, 5, 2, tzinfo=timezone.utc) + timedelta(minutes=10)
    output = render(state(), tmp_path, now, False)
    assert 'ĐÃ DỪNG' in output and '10.0 phút' in output
    assert 'có thể chưa phản ánh Kaggle hiện tại' in output


def test_process_liveness_probe_is_read_only():
    assert process_alive(os.getpid()) is True
    assert process_alive(0) is False


def test_successful_queue_exit_is_not_a_dead_coordinator_alarm(tmp_path):
    done = state()
    done['queue_status'] = 'complete'
    now = datetime(2026, 12, 6, 2, tzinfo=timezone.utc)
    output = render(done, tmp_path, now, False)
    assert 'Bộ điều phối: Đã hoàn tất' in output
    assert 'CHÚ Ý:' not in output
