"""Read current experiment status, retrieve completed artifacts, summarize pairs."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFS = ['mdmobashirrahman/gemma-4-paired-edit-recovery', 'mdmobashirrahman/gemma-4-task-controls',
                'mdmobashirrahman/gemma-4-panel-controls']


def summarize(folder):
    p = next(folder.rglob('records.json'), None)
    if p is None:
        return None
    records = json.loads(p.read_text())
    inference = [r for r in records if r['kind'] == 'inference']
    arms = sorted({r['arm'] for r in inference})
    summary = {'scope': 'Small diagnostic panel; not an accuracy estimate or leaderboard score.',
               'records': len(records), 'inference_runs': len(inference), 'arms': {}, 'pairs': []}
    for arm in arms:
        rows = [r for r in inference if r['arm'] == arm]
        summary['arms'][arm] = {'n': len(rows), 'resolved': sum(bool(r.get('resolved')) for r in rows),
            'errors': sum(bool(r.get('error')) for r in rows),
            'mean_seconds': sum(float(r.get('duration_seconds') or 0) for r in rows) / max(1, len(rows))}
    if len(arms) == 2:
        lookup = {(r['arm'], r['task_id']): r for r in inference}
        ao = bo = 0
        for iid in sorted({r['task_id'] for r in inference}):
            a, b = [lookup.get((arm, iid)) for arm in arms]
            if a is None or b is None:
                continue
            ar, br = bool(a.get('resolved')), bool(b.get('resolved'))
            ao += ar and not br
            bo += br and not ar
            summary['pairs'].append({'task_id': iid, arms[0]: ar, arms[1]: br})
        n = ao + bo
        summary['paired'] = {'a': arms[0], 'b': arms[1], 'a_only': ao, 'b_only': bo,
            'exact_sign_p': min(1., 2 * sum(math.comb(n, i) for i in range(min(ao, bo) + 1)) / 2**n) if n else 1.}
    (folder / 'analysis.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('refs', nargs='*', default=DEFAULT_REFS)
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--interval-seconds', type=int, default=60)
    parser.add_argument('--max-wait-seconds', type=int, default=10800)
    args = parser.parse_args()
    if args.watch:
        import subprocess
        import sys
        deadline = time.monotonic() + args.max_wait_seconds
        targets = args.refs
        pending = list(targets)
        while True:
            result = subprocess.run([sys.executable, str(Path(__file__)), *pending])
            p = ROOT / 'research/analysis/experiment_status.json'
            states = json.loads(p.read_text()) if p.exists() and result.returncode == 0 else []
            terminal = {row['ref'] for row in states if any(s in row['status'].upper() for s in ['COMPLETE', 'ERROR', 'CANCEL'])}
            pending = [ref for ref in targets if ref not in terminal]
            if not pending:
                break
            if time.monotonic() >= deadline:
                print('Collector deadline reached; experiments remain available on Kaggle.', flush=True)
                break
            time.sleep(max(10, min(60, args.interval_seconds)))
        return
    api = KaggleApi()
    api.authenticate()
    statuses = []
    for ref in args.refs:
        response = api.kernels_status(ref)
        state = str(response.status)
        row = {'ref': ref, 'status': state, 'checked_at': datetime.now(timezone.utc).isoformat()}
        print(ref, state, flush=True)
        if any(s in state.upper() for s in ['COMPLETE', 'ERROR', 'CANCEL']):
            dest = ROOT / 'outputs/experiments' / ref.split('/')[-1]
            dest.mkdir(parents=True, exist_ok=True)
            api.kernels_output(ref, path=str(dest), force=True, quiet=True, page_size=100)
            row['analysis'] = summarize(dest)
            if row['analysis']:
                print(json.dumps(row['analysis'], indent=2), flush=True)
            else:
                for log in dest.glob('*.log'):
                    try:
                        entries = json.loads(log.read_text())
                        print(''.join(e.get('data', '') for e in entries)[-5000:], flush=True)
                    except (ValueError, TypeError):
                        pass
        statuses.append(row)
    out = ROOT / 'research/analysis/experiment_status.json'
    previous = {r['ref']: r for r in json.loads(out.read_text())} if out.exists() else {}
    previous.update({r['ref']: r for r in statuses})
    out.write_text(json.dumps(list(previous.values()), indent=2) + '\n')


if __name__ == '__main__':
    main()
