"""Summarise run_arms records (records.jsonl) or legacy notebook records.json files.

  python scripts/e4b/report.py outputs/e4b/runs/<id>/records.jsonl [--base base] [--valid outputs/e4b/valid_tasks.json]
"""
from __future__ import annotations

import argparse, json, statistics
from collections import defaultdict
from math import comb
from pathlib import Path


def load(paths):
    recs = []
    for p in paths:
        p = Path(p)
        txt = p.read_text()
        rows = json.loads(txt) if p.suffix == '.json' else [json.loads(l) for l in txt.splitlines() if l.strip()]
        for r in rows:
            r.setdefault('draw', 0)
            r.setdefault('source', str(p))
            recs.append(r)
    return recs


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('records', nargs='+')
    ap.add_argument('--base', default='base')
    ap.add_argument('--valid', type=Path)
    a = ap.parse_args()
    recs = [r for r in load(a.records) if r.get('kind') == 'inference']
    valid = set(json.loads(a.valid.read_text())) if a.valid else None
    if valid is not None:
        recs = [r for r in recs if r['task_id'] in valid]
    infra = [r for r in recs if r.get('infrastructure_error')]
    recs = [r for r in recs if not r.get('infrastructure_error')]
    # last record wins per key
    key = {}
    for r in recs:
        key[(r['arm'], r['draw'], r['task_id'])] = r
    by_arm = defaultdict(list)
    for (arm, _, _), r in key.items():
        by_arm[arm].append(r)

    print(f'{len(key)} records, {len(infra)} infrastructure errors excluded\n')
    print(f"{'arm':22} {'n':>4} {'solved':>6} {'per draw':18} {'zero%':>6} {'med s':>6} {'max s':>6} {'med calls':>9} {'editfail':>8}")
    for arm in sorted(by_arm):
        rs = by_arm[arm]
        draws = defaultdict(lambda: [0, 0])
        for r in rs:
            draws[r['draw']][0] += bool(r.get('resolved')); draws[r['draw']][1] += 1
        per = ' '.join(f'{s}/{n}' for _, (s, n) in sorted(draws.items()))
        dur = [r['duration_seconds'] for r in rs if r.get('duration_seconds') is not None]
        calls = [r['tool_calls'] for r in rs if r.get('tool_calls') is not None]
        ef = [r['edit_failures'] for r in rs if r.get('edit_failures') is not None]
        zero = sum((r.get('patch_chars') or 0) == 0 for r in rs) / len(rs) * 100
        print(f"{arm:22} {len(rs):4} {sum(bool(r.get('resolved')) for r in rs):6} {per:18} {zero:6.0f} "
              f"{statistics.median(dur) if dur else 0:6.0f} {max(dur) if dur else 0:6.0f} "
              f"{statistics.median(calls) if calls else 0:9.0f} {sum(ef) if ef else '-':>8}")

    if a.base in by_arm and len(by_arm) > 1:
        base = {(r['draw'], r['task_id']): bool(r.get('resolved')) for r in by_arm[a.base]}
        print(f'\nPaired vs {a.base} (same draw, same task):')
        for arm in sorted(by_arm):
            if arm == a.base:
                continue
            other = {(r['draw'], r['task_id']): bool(r.get('resolved')) for r in by_arm[arm]}
            common = base.keys() & other.keys()
            b = sum(other[k] and not base[k] for k in common)
            c = sum(base[k] and not other[k] for k in common)
            repos = defaultdict(int)
            for k in common:
                if other[k] and not base[k]:
                    repos[k[1].rsplit('_', 1)[0]] += 1
            print(f'  {arm:20} pairs={len(common):4} wins={b:3} losses={c:3} net={b - c:+d} '
                  f'McNemar p={mcnemar_exact(b, c):.3f} win repos={dict(repos)}')

    print('\nPer repository (solved/n):')
    repos = sorted({r['task_id'].rsplit('_', 1)[0] for r in key.values()})
    for arm in sorted(by_arm):
        cells = []
        for rp in repos:
            rs = [r for r in by_arm[arm] if r['task_id'].rsplit('_', 1)[0] == rp]
            cells.append(f"{rp}={sum(bool(r.get('resolved')) for r in rs)}/{len(rs)}")
        print(f'  {arm:20} ' + '  '.join(cells))


if __name__ == '__main__':
    main()
