"""Summarize one or more completed Opus weight-space panel runs.

Usage:
  .venv/bin/python scripts/opus_ws/summarize_panel.py outputs/.../opus_ws [more ...]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def load(root: Path):
    summary = json.loads((root / "summary.json").read_text())
    records = json.loads((root / "records.json").read_text())
    return summary, records


def trace_calls(root: Path, arm: str, task_id: str):
    path = root / "inference" / arm / "traces" / f"trace_{task_id}.json"
    if not path.exists():
        return [], []
    data = json.loads(path.read_text())
    calls, edits = [], []
    for step in data.get("steps", []):
        observation = step.get("observation") or {}
        try:
            obs = json.loads(observation.get("content") or "{}")
        except Exception:
            obs = {}
        for call in step.get("tool_calls") or []:
            name = call.get("function_name")
            calls.append(name)
            if name == "edit_file":
                edits.append((obs.get("status"), obs.get("error_type"),
                              (obs.get("error_message") or "")[:80]))
    return calls, edits


def report(root: Path, label: str):
    summary, records = load(root)
    arms = summary.get("arms", {})
    arm = next(iter(arms), "unchanged")
    inf = [r for r in records if r.get("kind") == "inference" and r.get("arm") == arm]
    inf.sort(key=lambda r: r["task_id"])
    resolved = sum(bool(r.get("resolved")) for r in inf)
    durations = sorted(round(r.get("duration_seconds") or 0) for r in inf)
    zero_patch = [r["task_id"] for r in inf if not r.get("patch_chars")]
    print(f"\n=== {label} :: {root}")
    print(f"stage={summary.get('stage')} arm={arm} resolved={resolved}/{len(inf)} "
          f"hours={summary.get('seconds', 0) / 3600:.2f}")
    if durations:
        print(f"duration s: min={durations[0]} median={durations[len(durations) // 2]} "
              f"mean={sum(durations) / len(durations):.0f} max={durations[-1]}")
    print(f"zero-patch ({len(zero_patch)}): {zero_patch}")
    print(f"\n{'task':<16} {'res':<5} {'dur':>5} {'patch':>6} {'calls':>5} "
          f"{'run':>4} {'read':>4} {'edit':>4} {'write':>5} {'submit':>6}  edit_errors")
    cap_hits = []
    edit_error_total = 0
    for rec in inf:
        tid = rec["task_id"]
        calls, edits = trace_calls(root, arm, tid)
        by = Counter(calls)
        errs = [e for e in edits if e[0] == "error"]
        edit_error_total += len(errs)
        if len(calls) >= 28:
            cap_hits.append(tid)
        print(f"{tid:<16} {str(bool(rec.get('resolved')))[0]:<5} "
              f"{round(rec.get('duration_seconds') or 0):>5} {rec.get('patch_chars') or 0:>6} "
              f"{len(calls):>5} {by.get('run_command', 0):>4} {by.get('read_file', 0):>4} "
              f"{by.get('edit_file', 0):>4} {by.get('write_file', 0):>5} "
              f"{by.get('submit_patch', 0):>6}  {errs}")
    print(f"\ncall-cap hits (>=28): {cap_hits}")
    print(f"edit errors: {edit_error_total}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+", type=Path)
    args = ap.parse_args()
    for root in args.roots:
        report(root, root.parent.name)


if __name__ == "__main__":
    main()
