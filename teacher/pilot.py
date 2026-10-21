#!/usr/bin/env python3
"""Teacher-distillation pilot: 10 validated mined tasks x 2 free OpenCode models, concurrency 2, one command.

  nohup python teacher/pilot.py > data/teacher_runs/pilot.log 2>&1 &
Writes research/analysis/teacher_pilot.json and (resolved, clean runs only) the converted trajectories.
"""
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from teacher import common as c  # noqa: E402
from teacher import run_task as rt  # noqa: E402

MODELS = ['opencode/glm-5.3-flash-free', 'opencode/deepseek-v4.1-flash-free']
MIX = {'httpx': 5, 'rich': 3, 'fastapi': 1, 'requests': 1}
OUT = c.ROOT / 'data/teacher_runs/pilot'


def select():
    rows = [r for r in json.load(open(c.ROOT / 'data/teacher_envs/validated.json')) if r['valid']]
    pick = []
    for repo, k in MIX.items():
        cand = sorted((r for r in rows if r['repo'] == repo), key=lambda r: -len(r['f2p']))
        pick += cand[:k]
    sel = c.ROOT / 'data/teacher_envs/pilot_tasks.json'
    sel.write_text(json.dumps(pick, indent=1))
    return sel, pick


def analyse(pick):
    recs = [json.loads(p.read_text()) for p in sorted(OUT.glob('*/*/result.json'))]
    out = {'tasks': [r['instance_id'] for r in pick], 'task_mix': dict(Counter(r['repo'] for r in pick)),
           'limits': {'max_minutes': 20, 'max_tool_calls': 40, 'concurrency': 2}, 'models': {}}
    for m in MODELS:
        rs = [r for r in recs if r['model'] == m]
        n = len(rs) or 1
        mean = lambda k: round(sum(r.get(k) or 0 for r in rs) / n, 1)  # noqa: E731
        out['models'][m] = {
            'n': len(rs), 'resolved': sum(r['resolved'] for r in rs),
            'resolve_rate': round(sum(r['resolved'] for r in rs) / n, 3),
            'mean_wall_s': mean('wall_total'), 'mean_tool_calls': mean('tool_calls'),
            'mean_reasoning_chars': mean('reasoning_chars'),
            'mean_tokens_out': round(sum(r.get('tokens', {}).get('output', 0) for r in rs) / n),
            'mean_retry_steps': mean('retry_steps'),
            'throttling_events': sum(len(r['throttle_events']) for r in rs),
            'runs_with_throttle_error': sum(any(a.get('error_kind') == 'throttled' for a in r['attempts']) for r in rs),
            'failures_by_cause': dict(Counter(r['failure_cause'] for r in rs if not r['resolved'])),
            'by_repo': {rp: f"{sum(r['resolved'] for r in rs if r['repo'] == rp)}/{sum(1 for r in rs if r['repo'] == rp)}"
                        for rp in MIX},
            'submitted_patch': sum(bool(r.get('submitted')) for r in rs),
            'used_builtin_tool': sum(bool(r.get('builtin_tools_used')) for r in rs),
            'per_task': {r['instance_id']: {'resolved': r['resolved'], 'cause': r['failure_cause'],
                                            'calls': r['tool_calls'], 'wall': r['wall_total']} for r in rs}}
    return out


if __name__ == '__main__':
    sel, pick = select()
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(c.ROOT / 'teacher/run_task.py'), '--tasks', str(sel), '--out', str(OUT),
           '--concurrency', '2', '--models', *MODELS]
    # run_task.load_jobs keeps entries with valid=True; pilot_tasks.json already holds only those
    subprocess.run(cmd, check=False)
    res = analyse(pick)
    dest = c.ROOT / 'research/analysis/teacher_pilot.json'
    dest.write_text(json.dumps(res, indent=1))
    subprocess.run([sys.executable, str(c.ROOT / 'teacher/convert.py'), str(OUT), '--out',
                    str(c.ROOT / 'research/analysis/trajectories/teacher_pilot.jsonl')])
    print(json.dumps({m: {k: v for k, v in d.items() if k != 'per_task'} for m, d in res['models'].items()}, indent=1))
