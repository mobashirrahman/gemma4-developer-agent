"""Per-screen report: collect outputs, paired statistics, trace metrics.

Usage: .venv/bin/python scripts/screen_report.py <kernel-ref> [--no-collect]

Collects a completed screen's outputs (unless --no-collect), computes paired
win/loss statistics for the two arms, control-validity counts, and trace-level
metrics (tool calls, malformed edit calls, rejection streaks, first successful
edit, tokens), then writes:
  research/analysis/screen_report_<kernel>.md
  research/analysis/screen_report_<kernel>.json
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from audit_traces import audit_trace  # noqa: E402


def find_outputs_folder(kernel_name):
    base = ROOT / 'outputs/experiments' / kernel_name
    if not base.exists():
        return None
    return base


def load_json(path):
    return json.loads(Path(path).read_text()) if path and Path(path).exists() else None


def paired_stats(inference):
    arms = sorted({r['arm'] for r in inference})
    stats = {'arms': {}}
    for arm in arms:
        rows = [r for r in inference if r['arm'] == arm]
        stats['arms'][arm] = {
            'n': len(rows),
            'resolved': sum(bool(r.get('resolved')) for r in rows),
            'errors': sum(bool(r.get('error')) for r in rows),
            'mean_seconds': round(sum(float(r.get('duration_seconds') or 0) for r in rows) / max(1, len(rows)), 1),
            'mean_tool_calls': round(sum(float(r.get('tool_calls') or 0) for r in rows) / max(1, len(rows)), 1),
        }
    if len(arms) == 2:
        lookup = {(r['arm'], r['task_id']): r for r in inference}
        a_only = b_only = 0
        pairs = []
        for task_id in sorted({r['task_id'] for r in inference}):
            a, b = [lookup.get((arm, task_id)) for arm in arms]
            if a is None or b is None:
                continue
            ar, br = bool(a.get('resolved')), bool(b.get('resolved'))
            a_only += ar and not br
            b_only += br and not ar
            pairs.append({'task_id': task_id, arms[0]: ar, arms[1]: br,
                          f'{arms[0]}_seconds': a.get('duration_seconds'),
                          f'{arms[1]}_seconds': b.get('duration_seconds')})
        n = a_only + b_only
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a_only, b_only) + 1)) / 2**n) if n else 1.0
        stats['paired'] = {'a': arms[0], 'b': arms[1], 'a_only': a_only, 'b_only': b_only,
                           'exact_sign_p': round(p, 4), 'pairs': pairs}
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('ref')
    parser.add_argument('--no-collect', action='store_true')
    args = parser.parse_args()
    kernel_name = args.ref.split('/')[-1]
    if not args.no_collect:
        subprocess.run([str(ROOT / '.venv/bin/python'), str(ROOT / 'scripts/collect_experiments.py'), args.ref],
                       cwd=ROOT, check=False, timeout=1800)
    base = find_outputs_folder(kernel_name)
    if base is None:
        print(f'no outputs for {kernel_name}')
        return
    records = None
    for candidate in base.rglob('records.json'):
        records = json.loads(candidate.read_text())
        break
    if not records:
        print(f'{kernel_name}: no records.json found (CPU-only screen? use the summary/control files)')
        return
    inference = [r for r in records if r.get('kind') == 'inference']
    controls = [r for r in records if r.get('kind') == 'controls']
    control_screen = next(base.rglob('control_screen.json'), None)
    controls_summary = load_json(control_screen) or []
    summary = load_json(next(base.rglob('summary.json'), None)) or {}
    stats = paired_stats(inference)
    traces = sorted(base.rglob('inference/*/traces/trace_*.json'))
    per_arm = {}
    for trace_path in traces:
        row = audit_trace(trace_path)
        arm = trace_path.parent.parent.name
        acc = per_arm.setdefault(arm, {'n': 0, 'tool_calls': 0, 'missing_argument': 0, 'no_change': 0,
                                       'command_error': 0, 'longest_streak': 0, 'first_edit_sum': 0, 'first_edit_n': 0,
                                       'tokens': 0})
        acc['n'] += 1
        acc['tool_calls'] += row['tool_calls']
        acc['missing_argument'] += row['status_counts'].get('missing_argument', 0)
        acc['no_change'] += row['status_counts'].get('no_change', 0)
        acc['command_error'] += row['status_counts'].get('command_error', 0)
        acc['longest_streak'] = max(acc['longest_streak'], row['longest_rejected_edit_streak'])
        if row['first_successful_edit_call_index']:
            acc['first_edit_sum'] += row['first_successful_edit_call_index']
            acc['first_edit_n'] += 1
        acc['tokens'] += row['total_tokens'] or 0
    lines = [f'# Screen report: {kernel_name}', '']
    lines.append(f"- session summary: `{json.dumps(summary)[:400]}`")
    lines.append(f"- control tasks: {len(controls)} records; "
                 f"valid tasks: {sum(1 for c in controls_summary if c.get('valid'))} of {len(controls_summary)}")
    lines.append('')
    lines.append('## Paired results (inference)')
    if 'paired' in stats:
        p = stats['paired']
        lines.append(f"- arms: `{p['a']}` vs `{p['b']}`")
        lines.append(f"- discordant: {p['a']}_only={p['a_only']}, {p['b']}_only={p['b_only']}, "
                     f"exact sign p={p['exact_sign_p']}")
        lines.append('')
        lines.append('| task | ' + ' | '.join([p['a'], p['b']]) + ' | seconds A | seconds B |')
        lines.append('|---|' + '---|' * (len(p['pairs'][0]) if p['pairs'] else 2))
        for row in p['pairs']:
            lines.append(f"| {row['task_id']} | {row[p['a']]} | {row[p['b']]} | "
                         f"{row.get(p['a'] + '_seconds', '')} | {row.get(p['b'] + '_seconds', '')} |")
    lines.append('')
    lines.append('## Per-arm records')
    for arm, values in stats['arms'].items():
        lines.append(f"- `{arm}`: {values}")
    lines.append('')
    lines.append('## Trace metrics')
    for arm, acc in per_arm.items():
        first = round(acc['first_edit_sum'] / acc['first_edit_n'], 1) if acc['first_edit_n'] else None
        lines.append(f"- `{arm}`: runs={acc['n']}, tool_calls={acc['tool_calls']}, "
                     f"missing_argument={acc['missing_argument']}, no_change={acc['no_change']}, "
                     f"command_error={acc['command_error']}, longest_reject_streak={acc['longest_streak']}, "
                     f"mean_first_edit_call={first}, tokens={acc['tokens']}")
    lines.append('')
    lines.append('Small diagnostic panel; not an unbiased accuracy estimate.')
    report = '\n'.join(lines) + '\n'
    out_md = ROOT / 'research/analysis' / f'screen_report_{kernel_name}.md'
    out_json = ROOT / 'research/analysis' / f'screen_report_{kernel_name}.json'
    out_md.write_text(report)
    out_json.write_text(json.dumps({'summary': summary, 'controls': controls_summary, 'paired': stats,
                                    'trace_metrics': per_arm}, indent=2, default=str) + '\n')
    print(report)


if __name__ == '__main__':
    main()
