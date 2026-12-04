"""Replay the submit_guard checkpoints against historical 31B traces.

This is a trace-level accounting exercise, not a model run.  It answers:

  At calls 12, 18 and 22, did the trace already have a source edit, a targeted
  test and a submit_patch?  How many resolved traces would have been submitted
  earlier, and how many unresolved traces had a source edit that could have
  been submitted before the 28-call cap?

The counterfactual "would the earlier patch pass?" cannot be answered from the
trace alone, so the report separates safe-looking early submissions (edit and
test present) from untested early submissions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INDEX = ROOT / "outputs/opus_ws/trace_mining.json"
DEFAULT_OUT = ROOT / "research/analysis/submission_policy_replay.json"
TEST_PATH = re.compile(r"(^|/)(tests?/|test_|.*_test\.py$|conftest\.py$)")


def load_json(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None


def nearest_result(trace_path: Path):
    d = trace_path.parent
    for _ in range(6):
        for name in ("result.json", "record.json"):
            data = load_json(d / name)
            if data and "resolved" in data:
                return data
        if d == d.parent:
            break
        d = d.parent
    return {}


def extract(trace_path: Path):
    trace = load_json(trace_path)
    if not trace:
        return None
    result = nearest_result(trace_path)
    first_edit = first_test = first_submit = -1
    calls = 0
    for step in trace.get("steps", []):
        for call in step.get("tool_calls") or []:
            calls += 1
            fn = call.get("function_name")
            args = call.get("arguments") or {}
            path = str(args.get("filepath") or args.get("path") or "")
            if fn in ("edit_file", "write_file") and first_edit < 0 and not TEST_PATH.search(path):
                first_edit = calls
            if fn == "run_command" and first_edit > 0 and calls > first_edit and first_test < 0:
                first_test = calls
            if fn == "submit_patch" and first_submit < 0:
                first_submit = calls
    return {
        "path": str(trace_path.relative_to(ROOT)) if trace_path.is_relative_to(ROOT) else str(trace_path),
        "task": result.get("task_id"),
        "repo": result.get("repo"),
        "resolved": result.get("resolved"),
        "patch_chars": result.get("patch_chars"),
        "calls": calls,
        "first_source_edit": first_edit,
        "first_test_after_edit": first_test,
        "first_submit": first_submit,
    }


def summarize(rows):
    known = [r for r in rows if r["resolved"] is not None]
    resolved = [r for r in known if r["resolved"]]
    unresolved = [r for r in known if not r["resolved"]]

    def count(rows_, pred):
        return sum(bool(pred(r)) for r in rows_)

    def median(values):
        values = sorted(v for v in values if v >= 0)
        return values[len(values) // 2] if values else None

    out = {
        "traces": len(rows),
        "known_resolution": len(known),
        "resolved": len(resolved),
        "unresolved": len(unresolved),
        "median_calls": median([r["calls"] for r in known]),
        "median_first_source_edit": median([r["first_source_edit"] for r in known]),
        "median_first_test_after_edit": median([r["first_test_after_edit"] for r in known]),
        "median_first_submit": median([r["first_submit"] for r in known]),
        "checkpoints": {},
    }
    for cutoff in (12, 18, 22, 24):
        no_edit = [r for r in known if r["first_source_edit"] < 0 or r["first_source_edit"] > cutoff]
        edit = [r for r in known if 0 < r["first_source_edit"] <= cutoff]
        no_submit = [r for r in edit if r["first_submit"] < 0 or r["first_submit"] > cutoff]
        tested = [r for r in no_submit if 0 < r["first_test_after_edit"] <= cutoff + 2]
        untested = [r for r in no_submit if r not in tested]
        out["checkpoints"][str(cutoff)] = {
            "no_source_edit_by": len(no_edit),
            "no_source_edit_resolved": count(no_edit, lambda r: r["resolved"]),
            "source_edit_by": len(edit),
            "source_edit_resolved": count(edit, lambda r: r["resolved"]),
            "would_force_submit": len(no_submit),
            "would_force_submit_resolved": count(no_submit, lambda r: r["resolved"]),
            "would_force_submit_tested": len(tested),
            "would_force_submit_tested_resolved": count(tested, lambda r: r["resolved"]),
            "would_force_submit_untested": len(untested),
            "would_force_submit_untested_resolved": count(untested, lambda r: r["resolved"]),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    ap.add_argument("--model", default="gemma-4-31b")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    index = load_json(args.index)
    if not index:
        raise SystemExit(f"cannot read {args.index}")
    indexed = [r for r in index.get("rows", []) if r.get("model") == args.model]
    indexed.sort(key=lambda r: (0 if r["path"].endswith("trace_atif.json") else 1, r["path"]))
    seen = set()
    rows = []
    for entry in indexed:
        path = ROOT / entry["path"]
        if not path.exists():
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        row = extract(path)
        if row:
            rows.append(row)

    report = {
        "source_index": str(args.index.relative_to(ROOT)) if args.index.is_relative_to(ROOT) else str(args.index),
        "model": args.model,
        "unique_traces": len(rows),
        "rows_before_dedup": len(indexed),
        "summary": summarize(rows),
        "note": (
            "Trace accounting only. A forced earlier submit may lose a later "
            "correction; the report separates tested from untested early patches. "
            "It does not estimate the Kaggle score effect."
        ),
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    s = report["summary"]
    print(f"wrote {args.out}")
    print(f"unique traces {s['traces']} known {s['known_resolution']} "
          f"resolved {s['resolved']}/{s['known_resolution']}")
    print(f"medians: calls={s['median_calls']} first_edit={s['median_first_source_edit']} "
          f"first_test={s['median_first_test_after_edit']} submit={s['median_first_submit']}")
    print(f"{'cutoff':>6} {'no edit':>8} {'(res)':>6} {'edit':>6} {'force submit':>12} {'tested':>7} {'untested':>8}")
    for cutoff, c in s["checkpoints"].items():
        print(f"{cutoff:>6} {c['no_source_edit_by']:>8} {c['no_source_edit_resolved']:>6} "
              f"{c['source_edit_by']:>6} {c['would_force_submit']:>12} "
              f"{c['would_force_submit_tested']:>7} {c['would_force_submit_untested']:>8}")


if __name__ == "__main__":
    main()
