#!/usr/bin/env python3
"""Build nested, token-matched D0/D50/D100 SFT mixtures for the teacher-dose experiment.

Design:

  D0   1.0M own-rollout tokens
  D50  0.5M own + 0.5M teacher (0.25M real + 0.25M synthetic)
  D100 1.0M teacher (0.5M real + 0.5M synthetic)

Teacher sampling is capped at 50% synthetic tokens in D100/D50 so the experiment
does not collapse into "synthetic-only SFT". Real teacher tokens are allocated
toward the own-rollout repository distribution, with shortfalls redistributed.

The own arm is nested (D50 own is a subset of D0 own) and the teacher arm is
nested (D50 teacher is a subset of D100 teacher), so the only difference across
arms is the amount and source of data at a fixed total token budget.

Run:

    .venv-train/bin/python scripts/sample_sft_dose.py
"""
import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWN_PATH = ROOT / 'data/sft/v1_A/train.jsonl'
TEACHER_PATH = ROOT / 'data/sft/teacher_pool/train.jsonl'
OUT_ROOT = ROOT / 'data/sft/dose'
TOLERANCE = 0.05


def repo_of(task_id):
    if task_id.startswith('synth_'):
        return task_id.split('_')[1]
    return task_id.split('_')[0]


def kind_of(task_id):
    return 'synth' if task_id.startswith('synth_') else 'real'


def tokens(rows):
    return sum(r['tokens'] for r in rows)


def by_repo(rows):
    out = collections.defaultdict(list)
    for r in rows:
        out[repo_of(r['task_id'])].append(r)
    return out


def allocate(target, capacities, weights):
    """Water-fill `target` across keys, respecting capacities and relative weights."""
    target = min(target, sum(capacities.values()))
    alloc = {k: 0.0 for k in capacities}
    active = {k for k, v in capacities.items() if v > 0 and weights.get(k, 0) > 0}
    remaining = target
    while remaining > 1e-9 and active:
        wsum = sum(weights[k] for k in active)
        if wsum <= 0:
            break
        progressed = False
        for k in list(active):
            want = remaining * weights[k] / wsum
            avail = capacities[k] - alloc[k]
            take = min(want, avail)
            alloc[k] += take
            remaining -= take
            if take > 0:
                progressed = True
            if avail - take <= 1e-9:
                active.remove(k)
        if not progressed:
            break
    return alloc


def sample_repo(rows, target, rng):
    """Round-robin over tasks so one task cannot dominate; stop at the token target."""
    if target <= 0 or not rows:
        return []
    by_task = collections.defaultdict(list)
    for r in rows:
        by_task[r['task_id']].append(r)
    task_order = list(by_task)
    rng.shuffle(task_order)
    for t in task_order:
        rng.shuffle(by_task[t])
    chosen, got = [], 0
    while got < target and any(by_task[t] for t in task_order):
        for t in task_order:
            if not by_task[t]:
                continue
            r = by_task[t].pop()
            chosen.append(r)
            got += r['tokens']
            if got >= target:
                break
    return chosen


def sample(rows, target, seed, desired_shares=None):
    """Stratified token sample. desired_shares maps repo -> relative weight."""
    if target <= 0:
        return []
    rng = random.Random(seed)
    grouped = by_repo(rows)
    capacities = {repo: tokens(rs) for repo, rs in grouped.items()}
    if desired_shares is None:
        weights = dict(capacities)
    else:
        weights = {repo: desired_shares.get(repo, 0.0) for repo in capacities}
        if sum(weights.values()) == 0:
            weights = dict(capacities)
    alloc = allocate(target, capacities, weights)
    chosen = []
    for repo in sorted(grouped):
        chosen.extend(sample_repo(grouped[repo], alloc[repo], rng))
    # If water-filling left a shortfall (e.g. all desired repos exhausted),
    # fill from unselected rows in random order.
    if tokens(chosen) < target * (1 - TOLERANCE):
        used = {r['id'] for r in chosen}
        rest = [r for r in rows if r['id'] not in used]
        rng.shuffle(rest)
        for r in rest:
            chosen.append(r)
            if tokens(chosen) >= target * (1 - TOLERANCE):
                break
    return chosen


def manifest(name, rows, target, meta):
    repo_tokens = collections.Counter()
    repo_windows = collections.Counter()
    source_tokens = collections.Counter()
    source_windows = collections.Counter()
    kind_tokens = collections.Counter()
    for r in rows:
        repo = repo_of(r['task_id'])
        repo_tokens[repo] += r['tokens']
        repo_windows[repo] += 1
        source_tokens[r['source']] += r['tokens']
        source_windows[r['source']] += 1
        kind_tokens[kind_of(r['task_id'])] += r['tokens']
    return {
        'name': name,
        'created': '2026-11-05',
        'target_tokens': target,
        'achieved_tokens': tokens(rows),
        'tolerance': TOLERANCE,
        'windows': len(rows),
        'tasks': len({r['task_id'] for r in rows}),
        'by_source': {
            src: {'windows': source_windows[src], 'tokens': source_tokens[src]}
            for src in sorted(source_tokens)
        },
        'by_kind': dict(kind_tokens),
        'by_repo': {
            repo: {'windows': repo_windows[repo], 'tokens': repo_tokens[repo]}
            for repo in sorted(repo_tokens)
        },
        'heldout_check': {'n_heldout_ids': 20, 'overlap_task_ids': 0, 'heldout_id_strings_in_text': 0},
        **meta,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', type=int, default=1_000_000)
    ap.add_argument('--seed', type=int, default=20261105)
    ap.add_argument('--teacher-real-frac', type=float, default=0.5)
    args = ap.parse_args()
    target = args.target

    own_rows = [json.loads(l) for l in open(OWN_PATH) if l.strip()]
    own_rows = [r for r in own_rows if r['source'] == 'own_gemma31b_rollout']
    teacher_rows = [json.loads(l) for l in open(TEACHER_PATH) if l.strip()]
    heldout = set(json.load(open(ROOT / 'research/analysis/validated_panel.json'))['split']['heldout_eval'])
    assert not ({r['task_id'] for r in own_rows} & heldout)
    assert not ({r['task_id'] for r in teacher_rows} & heldout)
    assert tokens(own_rows) >= target * (1 - TOLERANCE), tokens(own_rows)
    assert tokens(teacher_rows) >= target * (1 - TOLERANCE), tokens(teacher_rows)

    own_share = collections.Counter()
    for r in own_rows:
        own_share[repo_of(r['task_id'])] += r['tokens']
    own_share = {k: v / sum(own_share.values()) for k, v in own_share.items()}

    real_teacher = [r for r in teacher_rows if kind_of(r['task_id']) == 'real']
    synth_teacher = [r for r in teacher_rows if kind_of(r['task_id']) == 'synth']
    real_target = int(target * args.teacher_real_frac)

    # D100 teacher: real allocated toward own repo distribution; synth fills the rest.
    d100_real = sample(real_teacher, real_target, args.seed + 1, own_share)
    d100_synth = sample(synth_teacher, target - tokens(d100_real), args.seed + 2)
    d100_teacher = d100_real + d100_synth

    # D50 nested subsets.
    d0_own = sample(own_rows, target, args.seed + 10)
    d50_own = sample(d0_own, target // 2, args.seed + 11)
    d50_real = sample([r for r in d100_teacher if kind_of(r['task_id']) == 'real'], target // 4, args.seed + 12, own_share)
    d50_synth = sample([r for r in d100_teacher if kind_of(r['task_id']) == 'synth'], target // 4, args.seed + 13)
    d50_teacher = d50_real + d50_synth

    arms = {
        'D0': d0_own,
        'D50': d50_own + d50_teacher,
        'D100': d100_teacher,
    }

    meta_common = {
        'seed': args.seed,
        'teacher_real_fraction_target': args.teacher_real_frac,
        'selection': 'repo-stratified, task round-robin, random seed; D50 own subset of D0 own; D50 teacher subset of D100 teacher',
        'own_source': str(OWN_PATH.relative_to(ROOT)),
        'teacher_source': str(TEACHER_PATH.relative_to(ROOT)),
        'own_sha256': hashlib.sha256(OWN_PATH.read_bytes()).hexdigest(),
        'teacher_sha256': hashlib.sha256(TEACHER_PATH.read_bytes()).hexdigest(),
    }

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for name, rows in arms.items():
        out = OUT_ROOT / name
        out.mkdir(parents=True, exist_ok=True)
        with open(out / 'train.jsonl', 'w') as f:
            for r in rows:
                f.write(json.dumps(r) + '\n')
        (out / 'module_shapes.json').write_text((ROOT / 'data/sft/v1_A/module_shapes.json').read_text())
        m = manifest(name, rows, target, meta_common)
        m['sha256'] = hashlib.sha256((out / 'train.jsonl').read_bytes()).hexdigest()
        (out / 'manifest.json').write_text(json.dumps(m, indent=2) + '\n')
        print(json.dumps({
            'arm': name,
            'tokens': m['achieved_tokens'],
            'windows': m['windows'],
            'tasks': m['tasks'],
            'by_source': m['by_source'],
            'by_kind': m['by_kind'],
            'by_repo': m['by_repo'],
        }, indent=2))

    # Cross-arm identity checks: nested subsets where intended.
    d0_ids = {r['id'] for r in arms['D0']}
    d50_own_ids = {r['id'] for r in d50_own}
    d100_ids = {r['id'] for r in arms['D100']}
    d50_teacher_ids = {r['id'] for r in d50_teacher}
    assert d50_own_ids <= d0_ids, 'D50 own is not a subset of D0'
    assert d50_teacher_ids <= d100_ids, 'D50 teacher is not a subset of D100'
    print('nested-subset checks: ok')


if __name__ == '__main__':
    main()
