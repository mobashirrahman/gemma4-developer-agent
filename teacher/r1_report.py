#!/usr/bin/env python3
"""Aggregate teacher round 1 (data/teacher_runs/r1_s*) -> research/analysis/teacher_r1.json + clean SFT export."""
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from teacher import convert as cv  # noqa: E402

runs = sorted((ROOT / 'data/teacher_runs').glob('r1_s*'))
recs = []
for d in runs:
    for rp in sorted(d.glob('*/*/result.json')):
        r = json.loads(rp.read_text())
        msgs, _ = cv.events_to_messages(rp.parent / f"events{r['attempt']}.jsonl", '')
        r['_flags'] = cv.memorization_flags(msgs, r['instance_id'])
        r['_sample'] = d.name
        recs.append(r)
per = defaultdict(lambda: {'n': 0, 'resolved': 0, 'calls': 0, 'wall': 0.0, 'flagged': 0, 'resolved_clean': 0})
for r in recs:
    for k in (r['repo'], 'ALL'):
        p = per[k]
        p['n'] += 1; p['resolved'] += bool(r['resolved']); p['calls'] += r['tool_calls']; p['wall'] += r['wall_total']
        p['flagged'] += bool(r['_flags']); p['resolved_clean'] += bool(r['resolved'] and not r['_flags'] and not r.get('builtin_tools_used'))
out = {'models': ['opencode/deepseek-v4.1-flash-free'], 'samples_per_task': 2, 'n_runs': len(recs),
       'per_repo': {k: {**v, 'resolve_rate': round(v['resolved'] / v['n'], 3), 'mean_calls': round(v['calls'] / v['n'], 1),
                        'mean_wall_s': round(v['wall'] / v['n'], 1)} for k, v in sorted(per.items())},
       'flagged_memorization': sum(bool(r['_flags']) for r in recs),
       'flagged_and_resolved': sum(bool(r['_flags']) and bool(r['resolved']) for r in recs),
       'used_builtin_tool': sum(bool(r.get('builtin_tools_used')) for r in recs),
       'failure_causes': dict(Counter(r.get('failure_cause') for r in recs if not r['resolved'])),
       'throttle_events': sum(len(r['throttle_events']) for r in recs),
       'dev_tasks_in_runs': sum(1 for r in recs if r['instance_id'] in json.load(open(ROOT / 'research/analysis/validated_panel.json'))['split']['dev']),
       'heldout_in_runs': sum(1 for r in recs if r['instance_id'] in json.load(open(ROOT / 'research/analysis/validated_panel.json'))['split']['heldout_eval'])}
(ROOT / 'research/analysis/teacher_r1.json').write_text(json.dumps(out, indent=1))
lines = []
for d in runs:
    tmp = ROOT / f'data/teacher_runs/{d.name}.clean.jsonl'
    subprocess.run([sys.executable, str(ROOT / 'teacher/convert.py'), str(d), '--out', str(tmp)], check=True)
    lines += tmp.read_text().splitlines()
dst = ROOT / 'research/analysis/trajectories/teacher_r1.jsonl'
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text('\n'.join(lines) + ('\n' if lines else ''))
print(json.dumps(out['per_repo']['ALL']), len(lines))
