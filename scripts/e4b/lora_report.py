"""Gate report for the E4B LoRA eval (docs/e4b_lora_plan_20261128.md s5).

  .venv/bin/python scripts/e4b/lora_report.py [outputs/e4b/runs/lora1/records.jsonl]
Pairs lora_fA (fastapi/httpx) and lora_fB (rich) with ctl on the same (draw, task); pooled "lora" = both folds.
E1 kill (draw 0): lora >= 2 solves behind, zero-patch > ctl + 5 pts, median duration > 1.3x, > 10% cap hits.
Submit gate (3 draws pooled): >= +6, McNemar p <= 0.10, not behind in either fold, p95 <= ctl p95 + 10 s, zero-patch <= ctl.
"""
from __future__ import annotations

import json, statistics, sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def stats(rs):
    d = sorted(r['duration_seconds'] for r in rs if r.get('duration_seconds') is not None)
    return {'n': len(rs), 'solved': sum(bool(r.get('resolved')) for r in rs),
            'zero%': round(100 * sum(not r.get('patch_chars') for r in rs) / max(1, len(rs)), 1),
            'cap%': round(100 * sum(r.get('end') == 'cap' for r in rs) / max(1, len(rs)), 1),
            'med_s': round(statistics.median(d)) if d else None,
            'p95_s': round(d[int(0.95 * (len(d) - 1))]) if d else None}


def compare(R, draws, label):
    pairs = []
    for arm in ('lora_fA', 'lora_fB'):
        for (a, d, t), r in R.items():
            if a == arm and d in draws and ('ctl', d, t) in R:
                pairs.append((arm, r, R[('ctl', d, t)]))
    out = {'label': label}
    for name, ps in [('pooled', pairs), ('fA', [p for p in pairs if p[0] == 'lora_fA']),
                     ('fB', [p for p in pairs if p[0] == 'lora_fB'])]:
        w = sum(bool(l.get('resolved')) and not c.get('resolved') for _, l, c in ps)
        lo = sum(bool(c.get('resolved')) and not l.get('resolved') for _, l, c in ps)
        out[name] = {'pairs': len(ps), 'lora': stats([l for _, l, _ in ps]), 'ctl': stats([c for _, _, c in ps]),
                     'wins': w, 'losses': lo, 'net': w - lo, 'p': round(mcnemar(w, lo), 3)}
    return out


def main(path):
    R = {}
    for line in open(path):
        r = json.loads(line)
        if r.get('kind') == 'inference' and not r.get('infrastructure_error'):
            R[(r['arm'], r['draw'], r['task_id'])] = r
    draws = sorted({d for (_, d, _) in R})
    for d in draws:
        c = compare(R, {d}, f'draw {d}')
        p, l, ct = c['pooled'], c['pooled']['lora'], c['pooled']['ctl']
        kill = []
        if p['net'] <= -2: kill.append('>=2 behind')
        if l['zero%'] > ct['zero%'] + 5: kill.append('zero-patch')
        if l['med_s'] and ct['med_s'] and l['med_s'] > 1.3 * ct['med_s']: kill.append('slow')
        if l['cap%'] > 10: kill.append('cap hits')
        print(json.dumps(c))
        print(f'  draw {d}: lora {l["solved"]}/{l["n"]} vs ctl {ct["solved"]}/{ct["n"]} (+{p["wins"]}/-{p["losses"]}), '
              f'zero {l["zero%"]} vs {ct["zero%"]}, med {l["med_s"]} vs {ct["med_s"]} s, cap {l["cap%"]}% '
              f'-> {"KILL: " + ", ".join(kill) if kill else "continue"}')
    c = compare(R, set(draws), 'all draws')
    p, l, ct = c['pooled'], c['pooled']['lora'], c['pooled']['ctl']
    gate = {'net>=6': p['net'] >= 6, 'p<=0.10': p['p'] <= 0.10,
            'not behind in a fold': c['fA']['net'] >= 0 and c['fB']['net'] >= 0,
            # amended 29 Nov: absolute p95<300 fails ctl too (316 s, harness overhead past the 5-min cap)
            'p95<=ctl+10': (l['p95_s'] or 999) <= (ct['p95_s'] or 0) + 10, 'zero<=ctl': l['zero%'] <= ct['zero%']}
    print(json.dumps(c))
    print(f'POOLED {draws}: lora {l["solved"]}/{l["n"]} vs ctl {ct["solved"]}/{ct["n"]} (+{p["wins"]}/-{p["losses"]}, '
          f'p={p["p"]}); fA net {c["fA"]["net"]}, fB net {c["fB"]["net"]}; GATE {"PASS" if all(gate.values()) else "FAIL"} {gate}')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / 'outputs/e4b/runs/lora1/records.jsonl')
