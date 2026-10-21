"""Filter converted SWE-smith trajectories (output of convert_swe_smith.py).

Keeps a trajectory only if all of these hold:
  1. resolved is true;
  2. every tool call name is in ALLOWED_TOOLS;
  3. no edit_file call is missing old_string (absent, non-string, or empty);
  4. at most MAX_ASSISTANT_TURNS assistant messages.

Each dropped trajectory is attributed to the FIRST failing check (in the order above),
so exclusive drop reasons sum to the total dropped. Per-check failure counts overlap and
are reported separately.

The report holds aggregate counts only: no trajectory text, instance ids, or tokens.
Dataset license (from the HF dataset card metadata, SWE-bench/SWE-smith-trajectories):
MIT.
"""
from collections import Counter
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = 'SWE-bench/SWE-smith-trajectories'
LICENSE = {'spdx': 'MIT', 'source': 'HF dataset card metadata (license: mit) and README at '
           f'https://huggingface.co/datasets/{DATASET}'}
ALLOWED_TOOLS = {'run_command', 'read_file', 'write_file', 'edit_file', 'submit_patch',
                 'search_similar_code', 'get_code_subgraph', 'get_status'}
MAX_ASSISTANT_TURNS = 40


def edit_missing_old_string(tool_calls):
    for call in tool_calls:
        if call.get('name') != 'edit_file':
            continue
        old = (call.get('arguments') or {}).get('old_string')
        if not isinstance(old, str) or old == '':
            return True
    return False


def check(record):
    """Return (exclusive_reason_or_None, dict of per-check failure flags)."""
    calls = [c for m in record.get('messages', []) for c in m.get('tool_calls', [])]
    turns = sum(1 for m in record.get('messages', []) if m.get('role') == 'assistant')
    failed = {
        'unresolved': not bool(record.get('resolved')),
        'tool_outside_allowlist': any(c.get('name') not in ALLOWED_TOOLS for c in calls),
        'edit_missing_old_string': edit_missing_old_string(calls),
        'too_many_assistant_turns': turns > MAX_ASSISTANT_TURNS,
    }
    for reason, bad in failed.items():
        if bad:
            return reason, failed
    return None, failed


def rel(path):
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--in', dest='src', default='data/sft/swe_smith/converted.jsonl')
    parser.add_argument('--out', default='data/sft/swe_smith/filtered.jsonl')
    parser.add_argument('--report', default='research/raw/swe_smith_filter_report.json')
    args = parser.parse_args()

    src, out, report_path = ROOT / args.src, ROOT / args.out, ROOT / args.report
    out.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    read = kept = 0
    drop_reasons, check_failures = Counter(), Counter()
    kept_tool_usage, kept_turns = Counter(), []
    with src.open() as fin, out.open('w') as fout:
        for line in fin:
            if not line.strip():
                continue
            record = json.loads(line)
            read += 1
            reason, failed = check(record)
            for name, bad in failed.items():
                if bad:
                    check_failures[name] += 1
            if reason is not None:
                drop_reasons[reason] += 1
                continue
            kept += 1
            fout.write(json.dumps(record) + '\n')
            turns = 0
            for message in record['messages']:
                if message.get('role') == 'assistant':
                    turns += 1
                for call in message.get('tool_calls', []):
                    kept_tool_usage[call['name']] += 1
            kept_turns.append(turns)

    report = {
        'created_at': datetime.now(timezone.utc).isoformat(),
        'dataset': DATASET,
        'license': LICENSE,
        'input': rel(src),
        'output': rel(out),
        'criteria': {
            'resolved': True,
            'allowed_tools': sorted(ALLOWED_TOOLS),
            'edit_file_old_string': 'must be a non-empty string',
            'max_assistant_turns': MAX_ASSISTANT_TURNS,
        },
        'rows_read': read,
        'kept': kept,
        'dropped': read - kept,
        'keep_rate': round(kept / max(1, read), 4),
        'drop_reasons_exclusive': dict(drop_reasons),
        'failed_checks_overlapping': dict(check_failures),
        'kept_tool_usage': dict(kept_tool_usage),
        'kept_assistant_turns': {
            'min': min(kept_turns) if kept_turns else None,
            'max': max(kept_turns) if kept_turns else None,
            'mean': round(sum(kept_turns) / len(kept_turns), 1) if kept_turns else None,
        },
        'note': 'Aggregate counts only; no trajectory content or tokens. Sample conversion '
                'pipeline; no training and no quality claim.',
    }
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
