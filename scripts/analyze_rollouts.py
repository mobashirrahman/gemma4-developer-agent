"""Summarize on-policy dev rollouts into research/analysis/rollouts_dev_r1.json."""
import json, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
slug = sys.argv[1] if len(sys.argv) > 1 else 'gemma-4-rollouts-dev-r1'
base = ROOT / 'outputs/experiments' / slug
recs = [json.loads(p.read_text()) for p in sorted(base.rglob('attempts/*/record.json'))]
manifest = json.loads(next(base.rglob('rollouts_dev_r1/manifest.json')).read_text())
good = [r for r in recs if not r.get('infrastructure_error')]
by = defaultdict(list)
for r in good:
    by[r['task_id']].append(r)
per_task = {}
for t, rs in sorted(by.items()):
    rs.sort(key=lambda r: r['attempt'])
    first = next((r for r in rs if r['attempt'] == 1), None)
    per_task[t] = {'attempts': len(rs), 'resolved': [bool(r.get('resolved')) for r in rs],
                   'pass_at_1': float(bool(first and first.get('resolved'))) if first else None,
                   'pass_at_k': float(any(r.get('resolved') for r in rs)),
                   'mean_resolve_rate': sum(bool(r.get('resolved')) for r in rs) / len(rs)}
calls = sum(sum((r.get('tool_call_counts') or {}).values()) for r in good)
rej = sum(r.get('rejected_calls') or 0 for r in good)
out = {'slug': slug, 'k': manifest['attempts_per_task'], 'dev_tasks': len(manifest['dev_task_ids']),
       'attempts_recorded': len(recs), 'attempts_valid': len(good),
       'infrastructure_errors': len(recs) - len(good), 'tasks_covered': len(by),
       'overall_solve_rate': sum(bool(r.get('resolved')) for r in good) / max(len(good), 1),
       'mean_pass_at_1': sum(v['pass_at_1'] for v in per_task.values() if v['pass_at_1'] is not None) /
                         max(sum(v['pass_at_1'] is not None for v in per_task.values()), 1),
       'mean_pass_at_k': sum(v['pass_at_k'] for v in per_task.values()) / max(len(per_task), 1),
       'rejected_call_rate': rej / max(calls, 1), 'tool_calls_total': calls, 'rejected_calls_total': rej,
       'mean_wall_seconds': sum(r['wall_seconds'] for r in good) / max(len(good), 1),
       'mean_agent_seconds': sum(float(r.get('agent_duration_seconds') or 0) for r in good) / max(len(good), 1),
       'sampling': manifest['sampling'], 'sampling_note': manifest['sampling_note'], 'per_task': per_task}
(ROOT / 'research/analysis/rollouts_dev_r1.json').write_text(json.dumps(out, indent=2))
print({k: v for k, v in out.items() if k != 'per_task'})
