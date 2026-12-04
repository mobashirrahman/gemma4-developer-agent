"""Apply the pre-registered rich-panel decision rule to collected runs.

Usage:
  .venv/bin/python scripts/opus_ws/decide_rich.py \
      outputs/opus_ws/kaggle_31b_rich_c_run/opus_ws \
      outputs/opus_ws/kaggle_31b_rich_d_run/opus_ws
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(root: Path) -> tuple[dict, list[dict]]:
    summary = json.loads((root / 'summary.json').read_text())
    records = json.loads((root / 'records.json').read_text())
    return summary, [r for r in records if r.get('kind') == 'inference']


def stats(records: list[dict], arm: str) -> dict:
    rows = [r for r in records if r.get('arm') == arm]
    resolved = [r['task_id'] for r in rows if r.get('resolved')]
    zero = [r['task_id'] for r in rows if not r.get('patch_chars')]
    errors = [r['task_id'] for r in rows if r.get('infrastructure_error')]
    durations = [r.get('duration_seconds') for r in rows if r.get('duration_seconds') is not None]
    durations.sort()
    return {'n': len(rows), 'resolved': len(resolved),
            'resolved_tasks': resolved, 'zero_patch': zero, 'errors': errors,
            'median_s': durations[len(durations)//2] if durations else None,
            'max_s': durations[-1] if durations else None,
            'over_420s': sum(d >= 420 for d in durations),
            'over_450s': sum(d >= 450 for d in durations)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('roots', nargs='+', type=Path)
    args = ap.parse_args()
    for root in args.roots:
        summary, records = load(root)
        arms = list(summary.get('arms', {}))
        if not arms:
            print(f'{root}: no arms in summary')
            continue
        table = {a: stats(records, a) for a in arms}
        base = table.get('baseline')
        print(f'\n{root}  stage={summary.get("stage")}  hours={summary.get("seconds", 0)/3600:.2f}')
        for arm in arms:
            d = table[arm]
            delta = '' if base is None or arm == 'baseline' else f'  delta={d["resolved"] - base["resolved"]:+d}'
            print(f'  {arm:16s} {d["resolved"]:>3}/{d["n"]:<3} zero={len(d["zero_patch"]):>2} errors={len(d["errors"]):>2} '
                  f'median={d["median_s"] or 0:.0f}s max={d["max_s"] or 0:.0f}s >450s={d["over_450s"]:>2}{delta}')
            print(f'    resolved: {d["resolved_tasks"]}')
        # Pre-registered rule: >= 7/12 and >= baseline + 3.
        candidates = []
        for arm in arms:
            if arm == 'baseline':
                continue
            d = table[arm]
            if d['n'] >= 10 and d['resolved'] >= 7 and base is not None and d['resolved'] >= base['resolved'] + 3:
                candidates.append((arm, d['resolved']))
        if candidates:
            candidates.sort(key=lambda x: (-x[1], x[0]))
            print(f'  DECISION: promote {candidates[0][0]} ({candidates[0][1]} resolved)')
        elif 'headroom16k' in table and base is not None:
            d = table['headroom16k']
            if d['resolved'] >= base['resolved']:
                print('  DECISION: no prompt winner; headroom16k is neutral-or-better, keep as safe tweak')
            else:
                print('  DECISION: no prompt winner; keep the banker / baseline')
        else:
            print('  DECISION: no arm clears the >=7/12 and +3 bar; keep the banker / baseline')
        if 'patchsmith60_16k' in table and 'patchsmith60_8k' in table:
            a, b = table['patchsmith60_16k'], table['patchsmith60_8k']
            print(f'  Patchsmith 16k vs 8k: {a["resolved"]} vs {b["resolved"]} resolved')
        print()


if __name__ == '__main__':
    main()
