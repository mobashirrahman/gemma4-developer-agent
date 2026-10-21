#!/usr/bin/env python3
"""Teacher (task, sample) pair bookkeeping for the sharded paced driver.
  teacher_pairs.py list [--shard i/N]    remaining pairs (result missing or throttled), one per line: "<kind> <sample> <iid>"
  teacher_pairs.py status FILE           counts for the pairs in FILE: done / remaining / throttled
kinds: r1 (data/teacher_envs/r1_tasks.json, samples 0,1 -> data/teacher_runs/r1_s<k>), synth (data/synth/tasks.jsonl, sample 0
-> data/teacher_runs/synth_s0). Held-out tasks are never listed."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAG = 'deepseek-v4.1-flash-free'


def all_pairs():
    ho = set(json.load(open(ROOT / 'research/analysis/validated_panel.json'))['split']['heldout_eval'])
    r1 = [r['instance_id'] for r in json.load(open(ROOT / 'data/teacher_envs/r1_tasks.json')) if r.get('valid')]
    syn = [json.loads(l)['instance_id'] for l in open(ROOT / 'data/synth/tasks.jsonl') if l.strip()]
    out = [('r1', 0, i) for i in r1] + [('synth', 0, i) for i in syn] + [('r1', 1, i) for i in r1]
    assert not any(p[2] in ho for p in out), 'held-out id in pair list'
    return out


def result_path(kind, s, iid):
    return ROOT / f'data/teacher_runs/{kind}_s{s}/{TAG}/{iid}/result.json'


def state(kind, s, iid):
    try:
        r = json.load(open(result_path(kind, s, iid)))
    except Exception:
        return 'missing'
    return 'throttled' if r.get('failure_cause') == 'throttled' else 'done'


def main():
    cmd = sys.argv[1]
    if cmd == 'list':
        ps = [p for p in all_pairs() if state(*p) != 'done']
        if '--shard' in sys.argv:
            i, n = map(int, sys.argv[sys.argv.index('--shard') + 1].split('/'))
            ps = ps[i::n]
        for k, s, iid in ps:
            print(k, s, iid)
    elif cmd == 'status':
        c = {'done': 0, 'missing': 0, 'throttled': 0}
        for l in open(sys.argv[2]):
            if l.strip():
                k, s, iid = l.split()
                c[state(k, int(s), iid)] += 1
        print(f"total={sum(c.values())} done={c['done']} remaining={c['missing'] + c['throttled']} throttled={c['throttled']}")


main()
