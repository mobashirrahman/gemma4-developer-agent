"""Generalization probe: run agent_tools/localize.py on public SWE-bench-Lite instances.

Fetches instance metadata from the Hugging Face datasets server, shallow-clones each repo at
its base commit, runs the deployed read-only ranker with the issue text (full and degraded
query variants), and measures file recall against the gold patch paths. CPU-only; no model
inference. Localization metric on unseen repositories, not a resolution estimate.

Dataset: princeton-nlp/SWE-bench_Lite (dataset artifacts MIT; repositories keep their own
licenses; checkouts stay under the scratch temp directory).
"""
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import re
import subprocess
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
WORK = Path('/scratch/mdra00001/tmp/opencode/swebench_probe')
PREFERRED_REPOS = ['astropy', 'django', 'flask', 'matplotlib', 'pylint', 'pytest',
                   'requests', 'scikit-learn', 'seaborn', 'sphinx', 'sympy', 'xarray']
VARIANTS = {
    'full': lambda s: s,
    'first200': lambda s: s[:200],
    'title_only': lambda s: s.strip().split('\n')[0],
}


def fetch_rows(offset, length=100):
    url = ('https://datasets-server.huggingface.co/rows?dataset=princeton-nlp%2FSWE-bench_Lite'
           f'&config=default&split=test&offset={offset}&length={length}')
    with urllib.request.urlopen(url, timeout=120) as response:
        return json.loads(response.read().decode())


def select_instances(per_repo, max_instances):
    rows, offset = [], 0
    while offset < 300:
        page = fetch_rows(offset)
        rows.extend(row['row'] for row in page.get('rows', []))
        if len(page.get('rows', [])) < 100:
            break
        offset += 100
    selected, counts = [], {}
    for repo in PREFERRED_REPOS:
        for row in rows:
            if row.get('repo', '').split('/')[-1] == repo and counts.get(repo, 0) < per_repo:
                selected.append(row)
                counts[repo] = counts.get(repo, 0) + 1
    return selected[:max_instances]


def ensure_checkout(instance):
    directory = WORK / instance['instance_id']
    if (directory / '.git').exists():
        return directory
    directory.mkdir(parents=True, exist_ok=True)
    steps = [
        ['git', 'init', '-q'],
        ['git', 'remote', 'add', 'origin', f"https://github.com/{instance['repo']}.git"],
        ['git', 'fetch', '--depth', '1', '-q', 'origin', instance['base_commit']],
        ['git', 'checkout', '-q', 'FETCH_HEAD'],
    ]
    for step in steps:
        subprocess.run(step, cwd=directory, check=True, capture_output=True, timeout=900)
    return directory


def evaluate(instance, variants):
    directory = ensure_checkout(instance)
    gold = {g for g in re.findall(r'^\+\+\+ b/(.+)$', instance.get('patch', ''), re.M)
            if not g.startswith(('tests/', 'test/'))}
    record = {'instance_id': instance['instance_id'], 'repo': instance['repo'],
              'checkout': str(directory), 'gold_files': sorted(gold), 'variants': {}}
    for name in variants:
        query = VARIANTS[name](instance['problem_statement'])
        proc = subprocess.run([str(ROOT / '.venv/bin/python'), str(ROOT / 'agent_tools/localize.py'), '--top', '10'],
                              cwd=directory, input=query, text=True, capture_output=True, timeout=600)
        if proc.returncode != 0:
            record['variants'][name] = {'error': proc.stderr[-200:]}
            continue
        candidates = json.loads(proc.stdout)['candidates']
        entry = {'top10': candidates}
        for k in (1, 5, 10):
            entry[f'hit@{k}'] = bool(gold & set(candidates[:k]))
        entry['coverage@10'] = len(gold & set(candidates[:10])) / max(1, len(gold))
        entry['all_gold@10'] = bool(gold) and gold <= set(candidates[:10])
        record['variants'][name] = entry
    return record


def summarize(records, variants):
    ok = [r for r in records if 'error' not in r and r.get('gold_files')]
    summary = {'instances_attempted': len(records), 'instances_evaluated': len(ok),
               'errors': [r['instance_id'] for r in records if 'error' in r],
               'repos': sorted({r['repo'] for r in ok}), 'by_variant': {}}
    for name in variants:
        rows = [r for r in ok if name in r.get('variants', {}) and 'error' not in r['variants'][name]]
        n = max(1, len(rows))
        summary['by_variant'][name] = {
            'n': len(rows),
            'hit@1': round(sum(r['variants'][name]['hit@1'] for r in rows) / n, 3),
            'hit@5': round(sum(r['variants'][name]['hit@5'] for r in rows) / n, 3),
            'hit@10': round(sum(r['variants'][name]['hit@10'] for r in rows) / n, 3),
            'all_gold@10': round(sum(r['variants'][name]['all_gold@10'] for r in rows) / n, 3),
            'mean_coverage@10': round(sum(r['variants'][name]['coverage@10'] for r in rows) / n, 3),
        }
        summary['by_variant'][name]['by_repo'] = {}
        for repo in sorted({r['repo'] for r in rows}):
            repo_rows = [r for r in rows if r['repo'] == repo]
            summary['by_variant'][name]['by_repo'][repo] = {
                'n': len(repo_rows),
                'hit@5': round(sum(r['variants'][name]['hit@5'] for r in repo_rows) / len(repo_rows), 3),
            }
    summary['method'] = ('agent_tools/localize.py (deployed v2) with SWE-bench-Lite issue text; gold from patch paths; '
                         'labels after ranking. Generalization probe on unseen repositories; not a resolution estimate.')
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--per-repo', type=int, default=2)
    parser.add_argument('--max-instances', type=int, default=16)
    parser.add_argument('--variants', nargs='+', default=['full', 'title_only'])
    parser.add_argument('--out', default='research/analysis/swebench_localization_probe.json')
    args = parser.parse_args()
    assert all(v in VARIANTS for v in args.variants), args.variants
    instances = select_instances(args.per_repo, args.max_instances)
    print(f'selected {len(instances)} instances across {len({i["repo"] for i in instances})} repos', flush=True)
    out = ROOT / args.out
    records = []
    for i, instance in enumerate(instances, 1):
        started = time.monotonic()
        try:
            record = evaluate(instance, args.variants)
        except Exception as exc:  # noqa: BLE001 - record every failure and continue
            record = {'instance_id': instance['instance_id'], 'repo': instance['repo'],
                      'error': f'{type(exc).__name__}: {exc}'}
        record['seconds'] = round(time.monotonic() - started, 1)
        records.append(record)
        full = record.get('variants', {}).get('full', {})
        print(f"[{i}/{len(instances)}] {instance['instance_id']} {record.get('seconds')}s "
              f"full hit@5={full.get('hit@5')}", flush=True)
        out.write_text(json.dumps({'created_at': datetime.now(timezone.utc).isoformat(),
                                   'records': records}, indent=2) + '\n')
    summary = summarize(records, args.variants)
    result = {'created_at': datetime.now(timezone.utc).isoformat(), 'records': records, 'summary': summary}
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
