"""Read-only live console for the Kaggle coordinator, with a local observation log."""

import argparse
from collections import Counter
import ctypes
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
import time

LOCAL = timezone(timedelta(hours=7))
LABELS = {'PREPARED': 'Chưa gửi', 'SUBMITTING': 'Đang gửi', 'QUEUED': 'Chờ GPU',
          'RUNNING': 'Đang chạy', 'COMPLETE': 'Đang thu kết quả', 'VERIFIED': 'Đã xác minh',
          'ERROR': 'Lỗi', 'CANCEL_REQUESTED': 'Đang hủy', 'CANCEL_ACKNOWLEDGED': 'Đã hủy'}


def local_time(value):
    if not value:
        return '—'
    return datetime.fromisoformat(value).astimezone(LOCAL).strftime('%d/%m %H:%M:%S')


def process_alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    if sys.platform == 'win32':
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return False if ctypes.get_last_error() == 87 else None
        try:
            code = wintypes.DWORD()
            return code.value == 259 if kernel.GetExitCodeProcess(handle, ctypes.byref(code)) else None
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return None


def observe(previous, state):
    """Whitelist status fields; never copy the full state or account credentials."""
    old = {j['ref']: j for j in previous.get('jobs', [])} if previous else {}
    events = []
    if previous is None:
        events.append({'event': 'monitor_started', 'verified': len(state.get('known_runs', {}))})
    elif previous.get('queue_status') != state.get('queue_status'):
        events.append({'event': 'coordinator_status', 'status': state.get('queue_status')})
    for job in state.get('jobs', []):
        prior = old.get(job['ref'])
        if prior is None or (prior.get('status'), prior.get('version')) != (job.get('status'), job.get('version')):
            events.append({'event': 'initial_job_snapshot' if previous is None else 'job_status',
                           'ref': job['ref'], 'status': job['status'], 'version': job.get('version')})
    if previous is not None and len(previous.get('known_runs', {})) != len(state.get('known_runs', {})):
        events.append({'event': 'verified_count', 'verified': len(state.get('known_runs', {}))})
    return events


def completed_log(state):
    candidates = []
    for run in state.get('known_runs', {}).values():
        folder = Path(run['path'])
        log = folder.parent / (folder.name + '.log')
        if log.is_file():
            candidates.append(log)
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def render(state, root, now, alive):
    counts = Counter(j['status'] for j in state.get('jobs', []))
    known = len(state.get('known_runs', {}))
    updated = state.get('updated_utc')
    age = (now - datetime.fromisoformat(updated)).total_seconds() if updated else None
    complete = state.get('queue_status') == 'complete'
    health = 'Đã hoàn tất' if complete else ('Đang hoạt động' if alive is True else 'ĐÃ DỪNG' if alive is False else 'Chưa xác định được')
    lines = ['THEO DÕI KAGGLE — HUY / PHÚC', '=' * 90,
             f"Bảng xem: {now.astimezone(LOCAL):%d/%m/%Y %H:%M:%S}  |  Dữ liệu hàng đợi: {local_time(updated)}",
             f"Bộ điều phối: {health} (PID {state.get('pid', '—')})  |  {state.get('queue_status', '—')}",
             f"Đã xác minh: {known}/32 lượt huấn luyện  |  Còn: {32-known}",
             f"Phiên đang chạy: {counts['RUNNING']}  |  Chờ GPU: {counts['QUEUED']}  |  Chưa gửi: {counts['PREPARED']}"]
    if alive is False and not complete:
        lines.append('CHÚ Ý: bộ điều phối đã dừng. Trạng thái lưu bên dưới có thể chưa phản ánh Kaggle hiện tại.')
    if age is not None and age > 180 and not complete:
        lines.append(f'CHÚ Ý: chưa có bản cập nhật trong {age/60:.1f} phút; xem log tải kết quả và lỗi.')
    if state.get('error'):
        lines.extend(['LỖI HIỆN TẠI:', str(state['error'])[:1000]])
    quotas = state.get('quotas') or {'mặc định': state.get('quota', {})}
    for owner, quota in quotas.items():
        lines.append(f"Quota {owner}: còn {quota.get('remaining', '—')} / {quota.get('total', '—')}")
    if (root / 'stop-after-active').exists():
        lines.append('Đã yêu cầu ngừng gửi mới; các phiên đã gửi vẫn tiếp tục chạy.')
    lines.extend(['', 'PHIÊN / TÀI KHOẢN       TRẠNG THÁI         TÁC VỤ (mỗi phiên có 2 lượt)', '-' * 90])
    for job in state.get('jobs', []):
        owner, slug = job['ref'].split('/')
        number = slug.split('batch-')[-1].split('-')[0]
        task_text = ', '.join(f"{t['graph']}/{t['protocol']}/s{t['seed']}" for t in job['tasks'])
        label = LABELS.get(job['status'], job['status'])
        lines.append(f"{number:>2}  {owner:<15} {label:<18} {task_text}")
        if job.get('submitted_utc'):
            lines.append(f"    Gửi {local_time(job['submitted_utc'])} · phiên bản {job.get('version', '—')}")
        if job.get('failed_attempts'):
            lines.append(f"    Lịch sử: {len(job['failed_attempts'])} lần lỗi trước đó; trạng thái hiện tại ở dòng trên.")
    lines.extend(['', 'LOG HUẤN LUYỆN GẦN NHẤT ĐÃ TẢI VỀ (không phải log trực tiếp của phiên đang chạy)'])
    log = completed_log(state)
    if log:
        lines.append(str(log))
        for line in log.read_text(encoding='utf-8', errors='replace').splitlines()[-8:]:
            lines.append(line[:230])
    else:
        lines.append('Chưa có log huấn luyện tải về trong hàng đợi này.')
    lines.extend(['', 'Xem links.txt: liên kết Kaggle từng phiên và vị trí các tệp log.',
                  'activity.log: nhật ký thay đổi kể từ lúc bật bảng theo dõi.',
                  'Kaggle đang chạy: xem trang phiên. Log epoch dạng tệp được thu khi phiên kết thúc.',
                  'Bảng đọc lại mỗi 10 giây; bộ điều phối hỏi Kaggle khoảng 1 phút/lần khi có phiên hoạt động.',
                  'Ctrl+C / đóng bảng này chỉ tắt phần xem; các lượt Kaggle và hàng đợi vẫn tiếp tục.'])
    return '\n'.join(lines) + '\n'


def write_links(state, root):
    lines = ['LINK KAGGLE VÀ TỆP LOG — mở bằng đúng tài khoản của phiên', '',
             f'Trạng thái gốc: {root / "state.json"}',
             f'Log tải / tổng hợp: {root / "logs"}', f'Output đầy đủ: {root / "raw"}',
             f'Lịch sử lỗi đã khắc phục: {root / "recovery-20261205-missing-cache-manifest"}', '']
    for job in state.get('jobs', []):
        suffix = f"/versions/{job['version']}" if job.get('version') else ''
        if job['status'] == 'PREPARED':
            lines.append(f"Chưa gửi: {job['ref']} (chưa tạo phiên Kaggle)")
        else:
            lines.append(f"{LABELS.get(job['status'], job['status'])}: https://www.kaggle.com/code/{job['ref']}{suffix}")
        lines.extend(f"  {t['graph']} / {t['protocol']} / seed {t['seed']} / {t['epochs']} epoch" for t in job['tasks'])
    lines.extend(['', 'CÁC LOG HUẤN LUYỆN ĐÃ TẢI'])
    for run in state.get('known_runs', {}).values():
        folder = Path(run['path']); log = folder.parent / (folder.name + '.log')
        if log.is_file():
            lines.append(str(log))
        elif (folder / 'epoch_log.json').is_file():
            lines.append(str(folder / 'epoch_log.json'))
    (root / 'links.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state-dir', type=Path, required=True)
    parser.add_argument('--interval', type=float, default=10)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if args.interval < 1:
        parser.error('--interval must be at least one second')
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    root = args.state_dir.resolve(); previous = None
    try:
        while True:
            try:
                state = json.loads((root / 'state.json').read_text(encoding='utf-8'))
            except (OSError, json.JSONDecodeError) as error:
                print(f'Chưa đọc được trạng thái: {error}', flush=True)
                if args.once:
                    raise
                time.sleep(args.interval)
                continue
            now = datetime.now(timezone.utc)
            events = observe(previous, state)
            if events:
                with (root / 'observations.jsonl').open('a', encoding='utf-8') as handle, (root / 'activity.log').open('a', encoding='utf-8') as readable:
                    for event in events:
                        handle.write(json.dumps(dict(observed_local=now.astimezone(LOCAL).isoformat(), **event), ensure_ascii=False) + '\n')
                        if event['event'] == 'monitor_started':
                            description = f"Bắt đầu phần xem; đã xác minh {event['verified']}/32 lượt."
                        elif 'ref' in event:
                            prefix = 'Ghi nhận ban đầu' if event['event'] == 'initial_job_snapshot' else 'Thay đổi'
                            description = f"{prefix}: {event['ref']} · {LABELS.get(event['status'], event['status'])} · phiên bản {event['version'] or 'chưa gửi'}"
                        elif event['event'] == 'verified_count':
                            description = f"Đã xác minh {event['verified']}/32 lượt."
                        else:
                            description = f"Bộ điều phối: {event.get('status', '—')}"
                        readable.write(f"[{now.astimezone(LOCAL):%d/%m/%Y %H:%M:%S}] {description}\n")
            text = render(state, root, now, process_alive(state.get('pid')))
            (root / 'live-monitor.txt').write_text(text, encoding='utf-8')
            write_links(state, root)
            if sys.stdout.isatty() and not args.once:
                if sys.platform == 'win32':
                    os.system('cls')
                else:
                    print('\033[2J\033[H', end='')
            print(text, flush=True)
            previous = state
            if args.once:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print('\nĐã đóng phần theo dõi. Hàng đợi và các phiên Kaggle vẫn tiếp tục.', flush=True)


if __name__ == '__main__':
    main()
