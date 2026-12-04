"""Collect the two rich-panel kernels when they finish and run the analyzer.

Usage:
  nohup .venv/bin/python scripts/opus_ws/collect_rich_panels.py >/dev/null 2>&1 &

Polls every five minutes, downloads each kernel output once, and writes the
multi-arm comparison to outputs/opus_ws/collect_rich_panels.log.  It does not
launch any GPU job.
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
LOG = ROOT / 'outputs/opus_ws/collect_rich_panels.log'
KERNELS = {
    'rich-c': ('mdmobashirrahman/gemma-4-opus-ws-rich-c',
               ROOT / 'outputs/opus_ws/kaggle_31b_rich_c_run'),
    'rich-d': ('mdmobashirrahman/gemma-4-opus-ws-rich-d',
               ROOT / 'outputs/opus_ws/kaggle_31b_rich_d_run'),
}
TERMINAL = {'COMPLETE', 'ERROR', 'CANCELED'}


def log(msg: str) -> None:
    line = f'{dt.datetime.now(dt.timezone.utc).isoformat()} {msg}'
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open('a') as fh:
        fh.write(line + '\n')


def main() -> None:
    api = KaggleApi()
    api.authenticate()
    done: set[str] = set()
    deadline = time.monotonic() + 12 * 3600
    while time.monotonic() < deadline:
        statuses = {}
        for name, (ref, _) in KERNELS.items():
            if name in done:
                continue
            try:
                statuses[name] = api.kernels_status(ref).status.name
            except Exception as exc:  # noqa: BLE001 - keep polling
                statuses[name] = f'ERR:{type(exc).__name__}'
        log(f'status {json.dumps(statuses)}')
        for name, status in statuses.items():
            if status not in TERMINAL:
                continue
            ref, dest = KERNELS[name]
            try:
                dest.mkdir(parents=True, exist_ok=True)
                api.kernels_output(ref, str(dest), force=True, quiet=True)
                log(f'output {name} -> {dest}')
            except Exception as exc:  # noqa: BLE001
                log(f'output {name} failed: {type(exc).__name__}: {str(exc)[:200]}')
            try:
                subprocess.run(
                    [sys.executable, 'scripts/opus_ws/analyze_multiarm.py',
                     str(dest / 'opus_ws')],
                    cwd=ROOT, check=False,
                )
            except Exception as exc:  # noqa: BLE001
                log(f'analyze {name} failed: {exc}')
            done.add(name)
        if len(done) == len(KERNELS):
            log('both kernels collected')
            return
        time.sleep(300)
    log('collector timeout; rerun manually if a kernel is still running')


if __name__ == '__main__':
    main()
