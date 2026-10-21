#!/usr/bin/env python3
"""Screen mined tasks in the teacher envs: gold patch must pass the FAIL_TO_PASS candidates, empty must fail.

  python teacher/validate_tasks.py --per-repo 8 --jobs 4 --out data/teacher_envs/validated.json
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from teacher import common as c  # noqa: E402


def screen(task):
    iid = task['instance_id']
    res = {'instance_id': iid, 'repo': c.repo_short(task)}
    try:
        g = c.verify_patch(task, task['patch'], c.WORK / 'validate' / (iid + '.gold'))
        e = c.verify_patch(task, '', c.WORK / 'validate' / (iid + '.empty'))
        f2p = c.f2p_from_controls(g, e)
        res.update(gold_exit=g.get('exit_code'), empty_exit=e.get('exit_code'), f2p=f2p,
                   gold_tail=g.get('output', '')[-300:], empty_tail=e.get('output', '')[-300:])
        # valid: collected tests flip from not-passing to passing; empty must fail on behaviour, not setup
        res['valid'] = bool(f2p) and e.get('exit_code') == 1
    except Exception as ex:  # noqa: BLE001
        res.update(valid=False, error=repr(ex))
    print(iid, res['valid'], res.get('gold_exit'), res.get('empty_exit'), flush=True)
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--per-repo', type=int, default=8)
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--newest', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--dev', action='store_true', help='screen the 53 DEV competition tasks of validated_panel.json (never held-out)')
    ap.add_argument('--out', default='data/teacher_envs/validated.json')
    a = ap.parse_args()
    by = defaultdict(list)
    pool = c.load_tasks().values() if not a.dev else c.load_dev_tasks().values()
    for t in pool:
        by[c.repo_short(t)].append(t)
    rnd = random.Random(a.seed)
    if a.newest:   # modern commits match the modern wheelhouse best
        pick = [t for r in sorted(by) for t in sorted(by[r], key=lambda t: -int(t['pr_number']))[:a.per_repo]]
    else:
        pick = [t for r in sorted(by) for t in rnd.sample(by[r], min(a.per_repo, len(by[r])))]
    with ThreadPoolExecutor(a.jobs) as ex:
        out = list(ex.map(screen, pick))
    Path(a.out).write_text(json.dumps(out, indent=1))
    print({r: sum(x['valid'] for x in out if x['repo'] == r) for r in by})
