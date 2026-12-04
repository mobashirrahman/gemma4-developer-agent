"""Failure taxonomy for archived SWE-agent attempts.

Classifies each attempt into one bucket and writes a JSON summary. Read-only:
no model calls, no GPU.

Buckets:
  resolved              verification tests passed
  no_edit_attempt       no edit_file/write_file call, empty patch
  edit_blocked          edit tools called, every one errored, empty patch
  edit_unsubmitted      at least one successful edit, but no patch
  wrong_file            patch touches no file the gold patch touches
  right_file_wrong_fix  patch touches a gold file but still fails
  infra                 harness reported an infrastructure error

Usage:
  python scripts/analyze_weight_space_failures.py                       # v3 E2B, both arms
  python scripts/analyze_weight_space_failures.py --run outputs/opus_ws/kaggle_e4b_base
  python scripts/analyze_weight_space_failures.py --compare research/weight_space_e2b/failure_taxonomy.json
"""
from __future__ import annotations

import argparse
import ast
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EDIT_TOOLS = {"edit_file", "write_file"}
PATCH_FILE = re.compile(r"^\+\+\+ b/(.+)$", re.M)


def calls_of(trace):
    """Tool calls, with the step-level observation attached."""
    out = []
    for step in trace.get("steps", []):
        tc = step.get("tool_calls")
        if not tc:
            continue
        if isinstance(tc, str):
            try:
                tc = ast.literal_eval(tc)
            except (ValueError, SyntaxError):
                continue
        obs = str(step.get("observation", ""))
        for c in tc:
            out.append({**c, "observation": obs})
    return out


def is_ok(call):
    m = re.search(r"status['\"]?\s*:\s*['\"](\w+)", str(call.get("observation", "")))
    return bool(m) and m.group(1) == "ok"


def patch_files(path):
    return sorted(set(PATCH_FILE.findall(path.read_text(errors="replace")))) if path.exists() else []


def locate(run):
    run = Path(run)
    return run / "opus_ws" if (run / "opus_ws").is_dir() else run


def analyze(run, records_path):
    base = locate(run)
    records = json.loads(Path(records_path).read_text())
    if isinstance(records, dict):
        records = records["records"]
    meta = {(r["arm"], r["task_id"]): r for r in records if r.get("kind") == "inference"}

    rows = []
    for arm_dir in sorted((base / "inference").iterdir()):
        if not arm_dir.is_dir():
            continue
        arm = arm_dir.name
        for trace_path in sorted((arm_dir / "traces").glob("trace_*.json")):
            task_id = trace_path.stem.removeprefix("trace_")
            rec = meta.get((arm, task_id))
            if rec is None:
                continue
            calls = calls_of(json.loads(trace_path.read_text()))
            fn = Counter(c.get("function_name") for c in calls)
            edit_calls = [c for c in calls if c.get("function_name") in EDIT_TOOLS]
            edit_ok = sum(1 for c in edit_calls if is_ok(c))
            ok = sum(1 for c in calls if is_ok(c))
            patch_path = arm_dir / f"{task_id}.patch"
            files = patch_files(patch_path)
            lines = patch_path.read_text(errors="replace").splitlines() if patch_path.exists() else []
            removed = sum(1 for l in lines if l.startswith("-") and not l.startswith("---"))
            added = sum(1 for l in lines if l.startswith("+") and not l.startswith("+++"))
            gold = patch_files(base / "controls" / "gold" / f"{task_id}.patch")
            touched_gold = sorted(set(files) & set(gold))

            if rec.get("resolved"):
                bucket = "resolved"
            elif rec.get("infrastructure_error"):
                bucket = "infra"
            elif not files and not edit_calls:
                bucket = "no_edit_attempt"
            elif not files and edit_ok == 0:
                bucket = "edit_blocked"
            elif not files:
                bucket = "edit_unsubmitted"
            elif not touched_gold:
                bucket = "wrong_file"
            else:
                bucket = "right_file_wrong_fix"

            rows.append({
                "arm": arm,
                "task_id": task_id,
                "repo": rec["repo"],
                "resolved": bool(rec.get("resolved")),
                "bucket": bucket,
                "tool_calls": len(calls),
                "tool_errors": len(calls) - ok,
                "edit_calls": len(edit_calls),
                "edit_ok": edit_ok,
                "submitted": bool(fn["submit_patch"]),
                "patch_files": files,
                "gold_files": gold,
                "touched_gold": touched_gold,
                "patch_chars": rec.get("patch_chars"),
                "removed_lines": removed,
                "added_lines": added,
                "truncation": removed >= 100 and added <= 30,
                "elapsed_s": round(float(rec.get("elapsed") or 0), 1),
            })
    return rows


def summarize(rows):
    out = {}
    for arm in sorted({r["arm"] for r in rows}):
        sub = [r for r in rows if r["arm"] == arm]
        c = Counter(r["bucket"] for r in sub)
        out[arm] = {
            "n": len(sub),
            "buckets": dict(c.most_common()),
            "resolved": c.get("resolved", 0),
            "resolved_rate": round(c.get("resolved", 0) / len(sub), 3) if sub else 0.0,
            "mean_tool_calls": round(sum(r["tool_calls"] for r in sub) / len(sub), 2),
            "mean_tool_errors": round(sum(r["tool_errors"] for r in sub) / len(sub), 2),
            "empty_patches": sum(1 for r in sub if not r["patch_files"]),
            "touched_gold_file": sum(1 for r in sub if r["touched_gold"]),
            "never_submitted": sum(1 for r in sub if not r["submitted"]),
            "truncations": sum(1 for r in sub if r["truncation"]),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="outputs/opus_ws/kaggle_v3")
    ap.add_argument("--records", default=None,
                    help="records.json; defaults to <run>/records.json")
    ap.add_argument("--out", default="research/weight_space_e2b/failure_taxonomy.json")
    ap.add_argument("--compare", default=None, help="another taxonomy JSON to compare on shared tasks")
    args = ap.parse_args()

    run = locate(args.run)
    records = args.records or (run / "records.json")
    if not Path(records).exists():
        raise SystemExit(f"no records at {records}; pass --records")

    rows = analyze(args.run, records)
    result = {
        "source": str(run),
        "records": str(records),
        "note": "Retrospective classification of already-measured attempts; no new inference.",
        "summary": summarize(rows),
        "by_repo": {k: dict(Counter(r["bucket"] for r in rows if r["repo"] == k).most_common())
                    for k in sorted({r["repo"] for r in rows})},
        "rows": rows,
    }

    if args.compare:
        prev = json.loads(Path(args.compare).read_text())
        prev_rows = {r["task_id"]: r for r in prev["rows"] if r["arm"] == "unchanged"}
        cur = {r["task_id"]: r for r in rows if r["arm"] == "unchanged"}
        shared = sorted(set(prev_rows) & set(cur))
        table = defaultdict(lambda: {"first": 0, "second": 0})
        for t in shared:
            table[prev_rows[t]["bucket"]]["first"] += 1
            table[cur[t]["bucket"]]["second"] += 1
        result["comparison"] = {
            "against": args.compare,
            "arms": {"first": prev.get("model", "E2B"), "second": "current"},
            "shared_tasks": len(shared),
            "first_resolved": sum(prev_rows[t]["resolved"] for t in shared),
            "second_resolved": sum(cur[t]["resolved"] for t in shared),
            "bucket_table": dict(table),
        }

    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
