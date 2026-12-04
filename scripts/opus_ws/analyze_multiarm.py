"""Analyze a multi-arm prompt panel run.

Usage:
  .venv/bin/python scripts/opus_ws/analyze_multiarm.py outputs/.../opus_ws [more...]

Reads records.json, summary.json and inference/<arm>/traces/*.json. Joins against
data/competition/tasks.jsonl to check whether the patch touched a gold-patch file.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
from pathlib import Path


def load_tasks(path=Path('data/competition/tasks.jsonl')):
    return {json.loads(line)['instance_id']: json.loads(line) for line in open(path)}


def patch_files(text):
    return re.findall(r'^--- a/(.+)$', text or '', re.M)


def trace_stats(root, arm, task_id):
    path = root / 'inference' / arm / 'traces' / f'trace_{task_id}.json'
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    calls, first_edit = [], None
    errors = collections.Counter()
    write_tmp = 0
    for step in data.get('steps', []):
        obs = step.get('observation') or {}
        try:
            o = json.loads(obs.get('content') or '{}')
        except Exception:
            o = {}
        for call in step.get('tool_calls') or []:
            name = call.get('function_name')
            calls.append(name)
            if name == 'edit_file' and first_edit is None:
                first_edit = len(calls)
            if isinstance(o, dict) and o.get('status') == 'error':
                et = o.get('error_type', '?')
                errors[et] += 1
                if name == 'write_file' and 'traversal' in (o.get('error_message') or '').lower():
                    write_tmp += 1
    return {'calls': calls, 'first_edit': first_edit, 'errors': errors, 'write_tmp': write_tmp}


def analyze(root: Path, tasks):
    summary = json.loads((root / 'summary.json').read_text())
    records = json.loads((root / 'records.json').read_text())
    arms = list(summary.get('arms', {}))
    print(f"\n{'='*110}\n{root}\nstage={summary.get('stage')} hours={summary.get('seconds', 0)/3600:.2f} arms={arms}\n{'='*110}")
    per_arm = {}
    for arm in arms:
        inf = [r for r in records if r.get('kind') == 'inference' and r.get('arm') == arm]
        if not inf:
            continue
        st = [trace_stats(root, arm, r['task_id']) for r in inf]
        st = [s for s in st if s]
        first = [s['first_edit'] for s in st if s['first_edit']]
        errs = collections.Counter()
        for s in st:
            errs.update(s['errors'])
        gold_hits = 0
        touched = 0
        whole_gold = 0
        partial_gold = 0
        missing_gold = []
        for r in inf:
            p = root / 'inference' / arm / (r['task_id'] + '.patch')
            pf = patch_files(p.read_text() if p.exists() else '')
            gf = patch_files(tasks[r['task_id']].get('patch', ''))
            if pf:
                touched += 1
                if set(pf) & set(gf):
                    gold_hits += 1
            if gf:
                hit = set(pf) & set(gf)
                if hit == set(gf):
                    whole_gold += 1
                elif hit:
                    partial_gold += 1
                else:
                    missing_gold.append(r['task_id'])
        per_arm[arm] = {
            'n': len(inf), 'resolved': sum(bool(r.get('resolved')) for r in inf),
            'zero_patch': sum(not r.get('patch_chars') for r in inf),
            'first_edit_median': statistics.median(first) if first else None,
            'patch_median': statistics.median([r.get('patch_chars') or 0 for r in inf]),
            'gold_hit': gold_hits, 'touched': touched,
            'whole_gold': whole_gold, 'partial_gold': partial_gold, 'missing_gold': missing_gold,
            'write_tmp': sum(s['write_tmp'] for s in st),
            'errs': dict(errs),
            'resolved_tasks': [r['task_id'] for r in inf if r.get('resolved')],
        }
    print(f"{'arm':14s} {'n':>3} {'res':>4} {'zero':>4} {'1stEd':>6} {'patch':>6} {'goldFile':>8} {'allGold':>7} {'partGold':>8} {'/tmpErr':>7}  errors")
    for arm, d in per_arm.items():
        print(f"{arm:14s} {d['n']:>3} {d['resolved']:>4} {d['zero_patch']:>4} "
              f"{str(d['first_edit_median']):>6} {d['patch_median']:>6.0f} "
              f"{d['gold_hit']:>4}/{d['touched']:<3} {d['whole_gold']:>7} {d['partial_gold']:>8} {d['write_tmp']:>7}  {d['errs']}")
        print(f"{'':14s} resolved: {d['resolved_tasks']}")
        print(f"{'':14s} missing gold files: {d['missing_gold']}")
    # per-task matrix
    all_tasks = sorted({r['task_id'] for r in records if r.get('kind') == 'inference'})
    print(f"\n{'task':16s} " + ' '.join(f'{a:>10s}' for a in arms))
    for t in all_tasks:
        cells = []
        for a in arms:
            r = next((x for x in records if x.get('kind') == 'inference' and x.get('arm') == a and x['task_id'] == t), None)
            if not r:
                cells.append('-')
            else:
                st = trace_stats(root, a, t)
                fe = st['first_edit'] if st else None
                cells.append(('Y' if r.get('resolved') else 'n') + f"@{fe or '-'}")
        print(f"{t:16s} " + ' '.join(f'{c:>10s}' for c in cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('roots', nargs='+', type=Path)
    ap.add_argument('--tasks', type=Path, default=Path('data/competition/tasks.jsonl'))
    args = ap.parse_args()
    tasks = load_tasks(args.tasks)
    for root in args.roots:
        analyze(root, tasks)


if __name__ == '__main__':
    main()
