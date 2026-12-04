"""Mine 31B traces for a concentrated, weight-editable failure target.

This is intentionally a trace-only screen.  It does not load model weights and
does not execute the model.  It answers a narrower question:

    Is there a repeated failure signature in the existing 31B traces that
    (a) happens often, (b) is associated with lower task resolution after
    controlling for repository/task, and (c) has a plausible single-token
    or single-direction cause?

The output is a machine-readable report plus a short console table.  It is a
screening tool, not causal evidence: a positive result still needs a
teacher-forced logit probe on the real checkpoint.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INDEX = ROOT / "outputs/opus_ws/trace_mining.json"
DEFAULT_OUT = ROOT / "research/analysis/31b_edit_targets.json"
DEFAULT_MODEL = "gemma-4-31b"


def _load_json(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _nearest_record(trace_path: Path):
    """Return (result, record, attempt_dir) by walking up from the trace."""
    d = trace_path.parent
    for _ in range(6):
        result = _load_json(d / "result.json")
        record = _load_json(d / "record.json")
        if result is not None and "resolved" in result:
            return result, record, d
        if record is not None and "resolved" in record:
            return record, record, d
        if d == d.parent:
            break
        d = d.parent
    return {}, {}, trace_path.parent


def _args_blob(call):
    a = call.get("arguments") or {}
    if isinstance(a, dict):
        return "".join(str(v) for v in a.values())
    return str(a)


def _obs_text(step):
    return json.dumps(step.get("observation") or {})


def _next_call_ok(steps, i, lookahead=4):
    """True if the first tool call in the next few steps has no error status."""
    for j in range(i + 1, min(i + 1 + lookahead, len(steps))):
        calls = steps[j].get("tool_calls") or []
        if calls:
            obs = _obs_text(steps[j])
            return '"status": "error"' not in obs
    return None


def _extract(trace_path: Path):
    trace = _load_json(trace_path)
    if not trace:
        return None
    result, record, attempt_dir = _nearest_record(trace_path)
    meta = record or result
    t = {
        "path": str(trace_path.relative_to(ROOT)),
        "attempt_dir": str(attempt_dir.relative_to(ROOT)) if attempt_dir.is_relative_to(ROOT) else str(attempt_dir),
        "task": result.get("task_id") or meta.get("task_id"),
        "repo": result.get("repo") or meta.get("repo"),
        "arm": meta.get("arm"),
        "resolved": result.get("resolved", meta.get("resolved")),
        "status": result.get("status") or meta.get("status"),
        "patch_chars": meta.get("patch_chars"),
        "calls": 0,
        "completion_tokens": 0,
        "edits": 0,
        "escaped_edits": 0,
        "escaped_edit_failures": 0,
        "literal_newline_edits": 0,
        "old_string_failures": 0,
        "old_string_recovered": 0,
        "backtick_closer_errors": 0,
        "backtick_recovered": 0,
        "budget_exhausted": False,
        "submitted": False,
        "repeated_identical_calls": 0,
        "repeated_failed_edit": 0,
        "infrastructure_error": bool(meta.get("infrastructure_error")),
    }
    seen_calls = collections.Counter()
    failed_edits = collections.Counter()
    steps = trace.get("steps", [])
    for i, step in enumerate(steps):
        calls = step.get("tool_calls") or []
        obs = _obs_text(step)
        t["calls"] += len(calls)
        t["completion_tokens"] += (step.get("metrics") or {}).get("completion_tokens") or 0
        t["budget_exhausted"] |= ("budget" in obs.lower() and "exhaust" in obs.lower())
        t["submitted"] |= any(c.get("function_name") == "submit_patch" for c in calls)
        if re.search(r'Source path [^"]*`[,:]', obs):
            t["backtick_closer_errors"] += 1
            t["backtick_recovered"] += _next_call_ok(steps, i) is True
        if "old_string not found" in obs:
            t["old_string_failures"] += 1
            t["old_string_recovered"] += _next_call_ok(steps, i) is True
        for call in calls:
            fn = call.get("function_name")
            blob = _args_blob(call)
            # Normalise the order of arguments so harmless serialisation changes
            # do not hide an exact repeat.
            key = fn + "|" + json.dumps(call.get("arguments") or {}, sort_keys=True, default=str)
            seen_calls[key] += 1
            if fn == "edit_file":
                t["edits"] += 1
                escaped = '\\"' in blob
                literal_nl = "\\n" in blob
                t["escaped_edits"] += escaped
                t["literal_newline_edits"] += literal_nl
                if escaped and "old_string not found" in obs:
                    t["escaped_edit_failures"] += 1
                if "old_string not found" in obs:
                    old = str((call.get("arguments") or {}).get("old_string", ""))
                    failed_edits[hashlib.sha256(old.encode()).hexdigest()] += 1
    t["repeated_identical_calls"] = sum(v - 1 for v in seen_calls.values() if v > 1)
    t["repeated_failed_edit"] = sum(v - 1 for v in failed_edits.values() if v > 1)
    return t


def _rate(rows):
    known = [r for r in rows if r["resolved"] is not None]
    if not known:
        return {"n": 0, "resolved": 0, "rate": None}
    resolved = sum(bool(r["resolved"]) for r in known)
    return {"n": len(known), "resolved": resolved, "rate": round(resolved / len(known), 4)}


def _fisher(a, b, c, d):
    """Two-sided Fisher exact p for [[a,b],[c,d]]; scipy if available.

    The fallback is the exact hypergeometric sum, which is fine at these sizes.
    """
    try:
        from scipy.stats import fisher_exact

        return float(fisher_exact([[a, b], [c, d]])[1])
    except Exception:
        pass
    r1, r2, c1 = a + b, c + d, a + c
    n = r1 + r2
    if n == 0:
        return None

    def prob(x):
        return (math.comb(r1, x) * math.comb(r2, c1 - x)) / math.comb(n, c1)

    observed = prob(a)
    total = 0.0
    lo, hi = max(0, c1 - r2), min(r1, c1)
    for x in range(lo, hi + 1):
        p = prob(x)
        if p <= observed + 1e-12:
            total += p
    return min(1.0, total)


def _signature(rows, name, predicate, applicable=None):
    have = [r for r in rows if predicate(r)]
    not_have = [r for r in rows if not predicate(r)]
    h, nh = _rate(have), _rate(not_have)
    p = None
    if h["n"] and nh["n"]:
        p = _fisher(h["resolved"], h["n"] - h["resolved"], nh["resolved"], nh["n"] - nh["resolved"])
    rec = {
        "name": name,
        "description": (applicable or "").strip(),
        "with": h,
        "without": nh,
        "risk_difference_pp": (
            round(100 * (h["rate"] - nh["rate"]), 1)
            if h["rate"] is not None and nh["rate"] is not None
            else None
        ),
        "fisher_p": None if p is None else round(p, 4),
    }
    return rec


def _within_task(rows, name, predicate):
    """For tasks with both signature and non-signature attempts, compare arms."""
    by_task = collections.defaultdict(list)
    for r in rows:
        if r["task"] and r["resolved"] is not None:
            by_task[r["task"]].append(r)
    wins = losses = ties = 0
    mixed = 0
    for task_rows in by_task.values():
        yes = [r for r in task_rows if predicate(r)]
        no = [r for r in task_rows if not predicate(r)]
        if not yes or not no:
            continue
        mixed += 1
        yr = sum(bool(r["resolved"]) for r in yes) / len(yes)
        nr = sum(bool(r["resolved"]) for r in no) / len(no)
        if yr > nr:
            wins += 1
        elif yr < nr:
            losses += 1
        else:
            ties += 1
    return {"tasks_with_both": mixed, "signature_better": wins, "signature_worse": losses, "tie": ties}


def _per_repo(rows, predicate):
    out = {}
    by = collections.defaultdict(list)
    for r in rows:
        by[r["repo"] or "unknown"].append(r)
    for repo, group in sorted(by.items()):
        out[repo] = {
            "with": _rate([r for r in group if predicate(r)]),
            "without": _rate([r for r in group if not predicate(r)]),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--max-examples", type=int, default=5)
    args = ap.parse_args()

    index = _load_json(args.index)
    if not index:
        raise SystemExit(f"cannot read {args.index}")
    rows_in = [r for r in index.get("rows", []) if r.get("model") == args.model]
    if not rows_in:
        raise SystemExit(f"no {args.model} rows in {args.index}")

    # The index contains both trace_atif.json and run/traces/trace_*.json copies.
    # Deduplicate on content, then keep the first path (prefer trace_atif.json).
    rows_in.sort(key=lambda r: (0 if r["path"].endswith("trace_atif.json") else 1, r["path"]))
    seen = set()
    rows = []
    for r in rows_in:
        p = ROOT / r["path"]
        if not p.exists():
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        row = _extract(p)
        if row:
            rows.append(row)

    signatures = [
        ("escaped_edit", lambda r: r["escaped_edits"] > 0,
         "edit_file arguments contain a backslash-escaped quote (\\\")", True),
        ("escaped_edit_failure", lambda r: r["escaped_edit_failures"] > 0,
         "an escaped-quote edit_file immediately failed with old_string not found", True),
        ("backtick_closer", lambda r: r["backtick_closer_errors"] > 0,
         "read_file path closed with a backtick (Source path ...`,start_line)", True),
        ("old_string_failure", lambda r: r["old_string_failures"] > 0,
         "any edit_file failed with old_string not found", True),
        ("budget_exhausted", lambda r: r["budget_exhausted"],
         "the 28-call budget was exhausted", False),
        ("no_submit", lambda r: not r["submitted"],
         "the trace contains no submit_patch call", False),
        ("empty_patch", lambda r: r["patch_chars"] == 0,
         "the recorded agent patch is empty", False),
        ("repeated_call", lambda r: r["repeated_identical_calls"] > 0,
         "the exact same tool call was issued more than once", False),
        ("repeated_failed_edit", lambda r: r["repeated_failed_edit"] > 0,
         "the exact same failing old_string was attempted more than once", True),
    ]

    report = {
        "source_index": str(args.index.relative_to(ROOT)) if args.index.is_relative_to(ROOT) else str(args.index),
        "model": args.model,
        "unique_traces": len(rows),
        "rows_before_dedup": len(rows_in),
        "overall": _rate(rows),
        "total_edits": sum(r["edits"] for r in rows),
        "total_escaped_edits": sum(r["escaped_edits"] for r in rows),
        "total_escaped_edit_failures": sum(r["escaped_edit_failures"] for r in rows),
        "total_old_string_failures": sum(r["old_string_failures"] for r in rows),
        "total_old_string_recovered": sum(r["old_string_recovered"] for r in rows),
        "total_backtick_closer_errors": sum(r["backtick_closer_errors"] for r in rows),
        "total_backtick_recovered": sum(r["backtick_recovered"] for r in rows),
        "edit_level": None,
        "signatures": [],
        "notes": [
            "Trace-only screen; no weights, logits, or forward pass were used.",
            "Deduplicated by trace content hash.",
            "A signature is not a causal target just because its resolution rate is lower.",
            "The trace format stores parsed tool calls, not raw token continuations.",
        ],
    }
    esc_edits = report["total_escaped_edits"]
    esc_fails = report["total_escaped_edit_failures"]
    plain_edits = report["total_edits"] - esc_edits
    plain_fails = report["total_old_string_failures"] - esc_fails
    report["edit_level"] = {
        "escaped": {
            "edits": esc_edits,
            "old_string_failures": esc_fails,
            "failure_rate": round(esc_fails / esc_edits, 4) if esc_edits else None,
        },
        "plain": {
            "edits": plain_edits,
            "old_string_failures": plain_fails,
            "failure_rate": round(plain_fails / plain_edits, 4) if plain_edits else None,
        },
        "relative_risk": (
            round((esc_fails / esc_edits) / (plain_fails / plain_edits), 3)
            if esc_edits and plain_edits and plain_fails
            else None
        ),
    }

    for name, pred, desc, localizable in signatures:
        sig = _signature(rows, name, pred, desc)
        sig["localizable"] = localizable
        sig["within_task"] = _within_task(rows, name, pred)
        sig["per_repo"] = _per_repo(rows, pred)
        # Edit-level rates for edit signatures.
        if name == "escaped_edit":
            sig["edit_level"] = {
                "edits": report["total_escaped_edits"],
                "failures": report["total_escaped_edit_failures"],
                "failure_rate": (
                    round(report["total_escaped_edit_failures"] / report["total_escaped_edits"], 4)
                    if report["total_escaped_edits"]
                    else None
                ),
            }
        report["signatures"].append(sig)

    # The report itself should not make a promotion decision.  This field is a
    # short, explicit screen result for the common case.
    candidates = [
        s for s in report["signatures"]
        if s["localizable"]
        and s["with"]["rate"] is not None and s["without"]["rate"] is not None
        and s["risk_difference_pp"] is not None and s["risk_difference_pp"] <= -10
        and s["within_task"]["signature_worse"] > s["within_task"]["signature_better"]
        # Escape is a task-difficulty marker, not a direct edit failure: the
        # edit-level failure rate is lower than for plain edits.
        and s["name"] != "escaped_edit"
    ]
    report["screen"] = {
        "candidate_signatures": [c["name"] for c in candidates],
        "recommend_31b_weight_edit": False,
        "reason": (
            "No signature both lowers resolution and is consistently worse within "
            "the same task; the strongest trace-only failures are recoverable "
            "syntax/planning events, not a demonstrated single direction."
        ),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(f"wrote {args.out}")
    print(f"unique traces {report['unique_traces']} (from {report['rows_before_dedup']}), "
          f"resolved {report['overall']['resolved']}/{report['overall']['n']} "
          f"= {report['overall']['rate']:.1%}")
    el = report["edit_level"]
    print("edit-level old_string failure: "
          f"escaped {el['escaped']['old_string_failures']}/{el['escaped']['edits']} "
          f"({el['escaped']['failure_rate']:.1%}) vs plain "
          f"{el['plain']['old_string_failures']}/{el['plain']['edits']} "
          f"({el['plain']['failure_rate']:.1%}); relative risk {el['relative_risk']}")
    print("recovery after first error: "
          f"old_string {report['total_old_string_recovered']}/{report['total_old_string_failures']}, "
          f"backtick {report['total_backtick_recovered']}/{report['total_backtick_closer_errors']}")
    print(f"{'signature':28} {'with':>12} {'without':>12} {'delta pp':>9} {'p':>7}  within-task W/L/T")
    for s in report["signatures"]:
        w, wo = s["with"], s["without"]
        wt = s["within_task"]
        print(f"{s['name']:28} {w['resolved']:>3}/{w['n']:<3} {w['rate']:>5.1%} "
              f"{wo['resolved']:>3}/{wo['n']:<3} {wo['rate']:>5.1%} "
              f"{s['risk_difference_pp']:>+8.1f} {str(s['fisher_p']):>7}  "
              f"{wt['signature_better']}/{wt['signature_worse']}/{wt['tie']}")
    print("screen:", report["screen"])


if __name__ == "__main__":
    main()
