"""Queue the prepared GPU screens: push sequentially as quota allows, collect, chain.

Kaggle does not queue GPU notebooks itself; with exhausted quota a pushed session
fails to start. This orchestrator instead:
  1. checks GPU quota (available = total - used - reserved);
  2. when available >= --min-quota-hours, pushes the next prepared screen;
  3. waits for it to finish, downloads its outputs via scripts/collect_experiments.py;
  4. advances to the next screen (or stops loudly on ERROR/CANCEL).

Every action is logged to research/raw/queued_screens_log.txt. The queue order is the
approved one from the runbook (shortlist, verification, 12B, then attributions).
"""
import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
COMP = 'gemma-4-developer-agent'
DEFAULT_ORDER = [
    'notebooks/paired_shortlist',
    'notebooks/paired_verification',
    'notebooks/paired_edit_recovery_12b',
    'notebooks/paired_shortlist_prompt',
    'notebooks/paired_optimized_prompt_v2',
    'notebooks/paired_edit_mechanics',
    'notebooks/paired_budget',
]


def log(message):
    stamp = datetime.now(timezone.utc).isoformat()
    line = f'{stamp} {message}'
    print(line, flush=True)
    with (ROOT / 'research/raw/queued_screens_log.txt').open('a') as fh:
        fh.write(line + '\n')


def gpu_available_hours(api):
    quota = api.quota_view()
    q = getattr(quota, 'gpu_quota', None)
    if q is None:
        return 0.0, 0.0, 0.0, 30.0
    used = q.time_used.total_seconds() / 3600
    reserved = q.time_reserved.total_seconds() / 3600
    total = q.total_time_allowed.total_seconds() / 3600
    return max(0.0, total - used - reserved), used, reserved, total


def kernel_status(api, ref):
    try:
        return str(api.kernels_status(ref).status)
    except Exception as exc:  # noqa: BLE001 - classify "never pushed" without crashing the queue
        message = str(exc)
        if any(token in message for token in ('404', 'Not Found', 'Permission', 'denied', 'wrong kernel slug', 'Cannot access')):
            return 'NOT_PUSHED'
        raise


def collect(ref):
    subprocess.run([str(ROOT / '.venv/bin/python'), str(ROOT / 'scripts/collect_experiments.py'), ref],
                   cwd=ROOT, check=False, timeout=1800)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--interval-seconds', type=int, default=1800)
    parser.add_argument('--min-quota-hours', type=float, default=4.0)
    parser.add_argument('--max-wait-hours', type=float, default=96)
    parser.add_argument('--timeout-seconds', type=int, default=7200)
    args = parser.parse_args()
    screens = []
    for folder in DEFAULT_ORDER:
        metadata = json.loads((ROOT / folder / 'kernel-metadata.json').read_text())
        screens.append({'folder': folder, 'ref': metadata['id'], 'done': False})
    api = KaggleApi()
    api.authenticate()
    log(f'queue start: {len(screens)} screens | interval={args.interval_seconds}s '
        f'min_quota={args.min_quota_hours}h max_wait={args.max_wait_hours}h')
    deadline = time.monotonic() + args.max_wait_hours * 3600
    inflight = None
    index = 0
    while index < len(screens) or inflight is not None:
        if time.monotonic() >= deadline:
            log('queue timeout; stopping without pushing remaining screens')
            return
        if inflight is not None:
            status = kernel_status(api, inflight['ref'])
            if status in ('KernelWorkerStatus.COMPLETE', 'KernelWorkerStatus.ERROR', 'KernelWorkerStatus.CANCEL_ACKNOWLEDGED'):
                log(f"{inflight['ref']} -> {status}; collecting outputs")
                collect(inflight['ref'])
                if status != 'KernelWorkerStatus.COMPLETE':
                    log(f"STOP: {inflight['ref']} ended with {status}; inspect before continuing")
                    return
                inflight['done'] = True
                inflight = None
                continue
            sleep = min(args.interval_seconds, 900)
            time.sleep(sleep)
            continue
        if index >= len(screens):
            break
        nxt = screens[index]
        status = kernel_status(api, nxt['ref'])
        if status in ('KernelWorkerStatus.COMPLETE', 'KernelWorkerStatus.ERROR', 'KernelWorkerStatus.CANCEL_ACKNOWLEDGED'):
            log(f"{nxt['ref']} already finished ({status}); collecting and advancing")
            collect(nxt['ref'])
            if status != 'KernelWorkerStatus.COMPLETE':
                log(f"STOP: {nxt['ref']} previously ended with {status}")
                return
            index += 1
            continue
        if status == 'KernelWorkerStatus.RUNNING':
            log(f"{nxt['ref']} is already running; adopting it as inflight")
            inflight = nxt
            index += 1
            continue
        available, used, reserved, total = gpu_available_hours(api)
        if available >= args.min_quota_hours:
            log(f"pushing {nxt['folder']} (available {available:.2f}h of {total:.2f}h; used {used:.2f}h reserved {reserved:.2f}h)")
            result = subprocess.run([str(ROOT / '.venv/bin/kaggle'), 'kernels', 'push', '-p', nxt['folder'],
                                     '-t', str(args.timeout_seconds), '--accelerator', 'NvidiaL4'],
                                    cwd=ROOT, capture_output=True, text=True, timeout=600)
            tail = (result.stdout or result.stderr).strip().splitlines()[-1:] or ['']
            log(f"push result: rc={result.returncode} | {tail[0][:200]}")
            if result.returncode != 0:
                log('push failed; will retry after next interval')
            else:
                inflight = nxt
                index += 1
            time.sleep(min(args.interval_seconds, 600))
            continue
        log(f"waiting: {available:.2f}h available (< {args.min_quota_hours}h); next={nxt['ref']}")
        time.sleep(args.interval_seconds)
    log('queue complete: all screens processed')


if __name__ == '__main__':
    main()
