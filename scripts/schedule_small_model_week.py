"""Install or tick the bounded small-model queue using the user's existing cron."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/small_model_week'
PLAN = ROOT / 'experiments/small_model_week_plan.json'
STATE = OUT / 'state.json'
MARKER = '# gemma-small-model-week-20261111'


def read_cron():
    result = subprocess.run(['crontab', '-l'], capture_output=True, text=True, timeout=10)
    if result.returncode and 'no crontab' not in result.stderr.lower():
        raise RuntimeError(result.stderr)
    return result.stdout


def update_cron(install):
    OUT.mkdir(parents=True, exist_ok=True)
    current = read_cron()
    lines = [line for line in current.splitlines() if MARKER not in line]
    if install:
        (OUT / 'crontab.before.txt').write_text(current)
        command = shlex.join([str(ROOT / '.venv/bin/python'), str(Path(__file__).resolve()), '--tick'])
        lines.append('*/5 * * * * ' + command + ' >> ' + shlex.quote(str(OUT / 'scheduler.log')) + ' 2>&1 ' + MARKER)
    subprocess.run(['crontab', '-'], input='\n'.join(lines) + '\n', text=True, check=True, timeout=10)


def tick():
    # This lock includes cleanup, avoiding two cron ticks racing to remove a schedule.
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'scheduler.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        from seven_day_queue import QueueRunner, SETTLED
        state = QueueRunner(PLAN, STATE).run_once()
        if state.get('locked'):
            return
        print(json.dumps({'checked_at': datetime.now(timezone.utc).isoformat(),
                          'current': state.get('current'),
                          'jobs': {key: entry.get('status') for key, entry in state.get('statuses', {}).items()}}), flush=True)
        entries = state.get('statuses', {})
        if entries and not state.get('current') and all(e.get('status') in SETTLED for e in entries.values()):
            update_cron(False)
            print('All jobs settled; removed this schedule from crontab.', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--install', action='store_true')
    ap.add_argument('--tick', action='store_true')
    args = ap.parse_args()
    if args.install == args.tick:
        ap.error('Choose --install or --tick')
    if args.install:
        from seven_day_queue import load_plan, validate_job_files
        plan = load_plan(PLAN)
        for job in plan['jobs']:
            validate_job_files(job, ROOT)
        update_cron(True)
        print('Installed five-minute scheduler for', plan['expires_at'])
    else:
        tick()


if __name__ == '__main__':
    main()
