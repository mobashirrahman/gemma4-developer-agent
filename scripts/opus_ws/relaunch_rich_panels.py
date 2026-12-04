"""Wait for the weekly GPU quota, then launch and collect the two rich-panel kernels.

Run in the background:
  .venv/bin/python scripts/opus_ws/relaunch_rich_panels.py

The script pushes both kernels with acc='NvidiaL4' (4xL4). New kernels otherwise get
2xT4 and fail the device_count()==4 assertion. It retries while the weekly quota is
still exhausted, then polls until both runs are terminal and downloads their outputs.
"""
from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / 'outputs/opus_ws/relaunch_rich.log'
KERNELS = {
    'rich-a': ROOT / 'notebooks/opus_ws_rich-a',
    'rich-b': ROOT / 'notebooks/opus_ws_rich-b',
}
OUT = {
    'rich-a': ROOT / 'outputs/opus_ws/kaggle_31b_rich_a_run',
    'rich-b': ROOT / 'outputs/opus_ws/kaggle_31b_rich_b_run',
}
REF = {k: f'mdmobashirrahman/gemma-4-opus-ws-{k}' for k in KERNELS}
TERMINAL = {'COMPLETE', 'ERROR', 'CANCELED'}


def log(msg):
    line = f'{dt.datetime.now(dt.timezone.utc).isoformat()} {msg}'
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open('a') as f:
        f.write(line + '\n')


def main():
    api = KaggleApi(); api.authenticate()
    q = api.quota_view()
    refresh = q.quota_refresh_time
    if isinstance(refresh, str):
        refresh = dt.datetime.fromisoformat(refresh.replace('Z', '+00:00'))
    if refresh.tzinfo is None:
        refresh = refresh.replace(tzinfo=dt.timezone.utc)
    now = dt.datetime.now(dt.timezone.utc)
    wait_s = max(0, (refresh - now).total_seconds()) + 45
    log(f'quota refresh {refresh.isoformat()}; sleeping {wait_s/3600:.2f} h')
    while wait_s > 0:
        time.sleep(min(300, wait_s))
        wait_s -= 300

    done = set()
    for attempt in range(1, 200):
        for name, folder in KERNELS.items():
            if name in done:
                continue
            try:
                r = api.kernels_push(str(folder), acc='NvidiaL4')
                err = (r or {}).get('error') if isinstance(r, dict) else getattr(r, 'error', None)
                if err:
                    log(f'push {name} attempt {attempt}: {err}')
                else:
                    done.add(name)
                    log(f'push {name} ok: {r}')
            except Exception as e:
                log(f'push {name} attempt {attempt}: {type(e).__name__}: {str(e)[:200]}')
        if len(done) == len(KERNELS):
            break
        time.sleep(600)
    else:
        log('gave up pushing')
        return

    # Poll until both are terminal.
    for _ in range(600):
        status = {}
        for name, ref in REF.items():
            try:
                status[name] = api.kernels_status(ref).status.name
            except Exception as e:
                status[name] = f'ERR:{type(e).__name__}'
        log(f'status {status}')
        if all(s in TERMINAL for s in status.values()):
            break
        time.sleep(300)

    for name, ref in REF.items():
        dest = OUT[name]
        try:
            api.kernels_output(ref, str(dest), force=True, quiet=True)
            log(f'output {name} -> {dest}')
        except Exception as e:
            log(f'output {name} failed: {type(e).__name__}: {str(e)[:200]}')
        try:
            subprocess.run([sys.executable, 'scripts/opus_ws/analyze_multiarm.py', str(dest / 'opus_ws')],
                           cwd=ROOT, check=False)
        except Exception as e:
            log(f'analyze {name} failed: {e}')
    log('done')


if __name__ == '__main__':
    main()
