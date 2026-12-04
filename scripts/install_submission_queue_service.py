"""Install or remove the automatic submission-queue user service.

Usage:
  .venv/bin/python scripts/install_submission_queue_service.py --install
  .venv/bin/python scripts/install_submission_queue_service.py --status
  .venv/bin/python scripts/install_submission_queue_service.py --uninstall
"""
from __future__ import annotations

import argparse
import getpass
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UNIT_NAME = 'gemma-submission-queue.service'
UNIT_PATH = Path.home() / '.config/systemd/user' / UNIT_NAME
SERVICE = ROOT / 'scripts/submission_queue.py'
PYTHON = ROOT / '.venv/bin/python'
LOG = ROOT / 'outputs/submission_queue/daemon.log'


def unit_text() -> str:
    return f'''[Unit]
Description=Gemma 4 automatic submission queue
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory={ROOT}
ExecStart={PYTHON} {SERVICE} --daemon --poll-seconds 300
Restart=always
RestartSec=60
StandardOutput=append:{LOG}
StandardError=append:{LOG}

[Install]
WantedBy=default.target
'''


def run(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(list(args), capture_output=True, text=True, check=check)


def install() -> None:
    sys.path.insert(0, str(ROOT / 'scripts'))
    from submission_queue import load_plan  # noqa: WPS433 - local import
    load_plan(ROOT / 'experiments/submission_queue_plan.json')
    UNIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    UNIT_PATH.write_text(unit_text())
    run('systemctl', '--user', 'daemon-reload')
    run('systemctl', '--user', 'enable', '--now', UNIT_NAME)
    # Best effort: keep the user manager alive after logout. May need polkit.
    run('loginctl', 'enable-linger', getpass.getuser(), check=False)
    print(f'installed {UNIT_PATH}')
    print(run('systemctl', '--user', 'is-active', UNIT_NAME, check=False).stdout.strip())


def uninstall() -> None:
    run('systemctl', '--user', 'stop', UNIT_NAME, check=False)
    run('systemctl', '--user', 'disable', UNIT_NAME, check=False)
    if UNIT_PATH.exists():
        UNIT_PATH.unlink()
    run('systemctl', '--user', 'daemon-reload', check=False)
    print(f'removed {UNIT_PATH}; queue state and plan were not touched')


def status() -> None:
    result = run('systemctl', '--user', 'status', UNIT_NAME, '--no-pager', check=False)
    print(result.stdout or result.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description='Manage the submission-queue user service')
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--install', action='store_true')
    action.add_argument('--uninstall', action='store_true')
    action.add_argument('--status', action='store_true')
    args = parser.parse_args()
    if args.install:
        install()
    elif args.uninstall:
        uninstall()
    else:
        status()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
