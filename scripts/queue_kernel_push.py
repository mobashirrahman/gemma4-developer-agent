"""Push Kaggle notebooks when a GPU session slot is free.

The account allows two concurrent batch GPU sessions. This waits for a slot
instead of failing, pushes each notebook in order, and logs every attempt.

Run:
  .venv/bin/python scripts/queue_kernel_push.py \
      --notebook notebooks/opus_ws_31b-base --notebook notebooks/opus_ws_31b-v4
"""
from __future__ import annotations

import argparse
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = ROOT / ".venv/bin/kaggle"
PRESSURE = "Maximum batch GPU session count"


def gpu_hours_available() -> float:
    """Account quota, so a push is not wasted while the GPU allowance is spent."""
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    q = api.quota_view().gpu_quota
    to_h = lambda td: td.total_seconds() / 3600 if hasattr(td, "total_seconds") else float(td or 0)
    used, reserved = to_h(q.time_used), to_h(q.time_reserved)
    total = to_h(q.total_time_allowed) or 30.0
    return max(0.0, total - used - reserved)


def push(folder: Path, accelerator: str, timeout: int) -> tuple[bool, str]:
    proc = subprocess.run(
        [str(KAGGLE), "kernels", "push", "-p", str(folder),
         "--accelerator", accelerator, "--timeout", str(timeout)],
        capture_output=True, text=True, check=False)
    out = (proc.stdout + proc.stderr).strip()
    return proc.returncode == 0 and "successfully pushed" in out.lower(), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notebook", action="append", required=True)
    ap.add_argument("--accelerator", default="NvidiaL4")
    ap.add_argument("--timeout", type=int, default=10800)
    ap.add_argument("--interval-seconds", type=int, default=300)
    ap.add_argument("--max-wait-hours", type=float, default=12)
    ap.add_argument("--min-gpu-hours", type=float, default=1.0,
                    help="do not launch until at least this much GPU quota is free")
    args = ap.parse_args()

    deadline = time.monotonic() + args.max_wait_hours * 3600
    log = ROOT / "outputs/kernel_push_queue.log"
    for name in args.notebook:
        folder = ROOT / name if not Path(name).is_absolute() else Path(name)
        while True:
            stamp = datetime.now(timezone.utc).isoformat()
            free = gpu_hours_available()
            if free < args.min_gpu_hours:
                line = f"{stamp} {Path(name).name} waiting: {free:.2f} GPU-h free < {args.min_gpu_hours}"
                print(line, flush=True)
                with log.open("a") as fh:
                    fh.write(line + "\n")
                if time.monotonic() >= deadline:
                    raise SystemExit(f"timed out waiting for quota for {name}")
                time.sleep(args.interval_seconds)
                continue
            ok, out = push(folder, args.accelerator, args.timeout)
            line = f"{stamp} {Path(name).name} ok={ok} :: {out.splitlines()[-1][:160] if out else 'no output'}"
            print(line, flush=True)
            with log.open("a") as fh:
                fh.write(line + "\n")
            if ok:
                break
            if PRESSURE not in out:
                with log.open("a") as fh:
                    fh.write(f"{stamp} {Path(name).name} ABORT: unexpected error\n")
                raise SystemExit(f"push failed for {name}: {out[-400:]}")
            if time.monotonic() >= deadline:
                with log.open("a") as fh:
                    fh.write(f"{stamp} {Path(name).name} TIMEOUT after {args.max_wait_hours}h\n")
                raise SystemExit(f"timed out waiting for a GPU slot for {name}")
            time.sleep(args.interval_seconds)


if __name__ == "__main__":
    main()
