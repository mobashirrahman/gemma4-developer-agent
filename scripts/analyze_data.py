"""Produce dataset statistics and repository-separated evaluation panels on CPU."""
from collections import Counter
from pathlib import Path
import csv
import json
import re

ROOT = Path(__file__).resolve().parents[1]
tasks = [json.loads(line) for line in (ROOT / 'data/competition/tasks.jsonl').read_text().splitlines() if line.strip()]
assert len({t['instance_id'] for t in tasks}) == len(tasks)
rows = []
for t in tasks:
    patch = t.get('patch') or ''
    paths = sorted(set(re.findall(r'^\+\+\+ b/(.+)$', patch, re.M) + re.findall(r'^--- a/(.+)$', patch, re.M)))
    statement = t.get('problem_statement') or ''
    rows.append({'instance_id': t['instance_id'], 'repo': t['repo'], 'base_commit': t['base_commit'],
                 'problem_chars': len(statement), 'hints_chars': len(t.get('hints_text') or ''),
                 'patch_files': len(paths),
                 'patch_added_lines': sum(l.startswith('+') and not l.startswith('+++') for l in patch.splitlines()),
                 'patch_removed_lines': sum(l.startswith('-') and not l.startswith('---') for l in patch.splitlines()),
                 'test_patch_chars': len(t.get('test_patch') or ''),
                 'has_url': bool(re.search(r'https?://', statement)),
                 'short_problem': len(statement) < 160,
                 'changed_source_paths': '|'.join(paths)})
out = ROOT / 'research/analysis'
out.mkdir(parents=True, exist_ok=True)
with (out / 'tasks.csv').open('w') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
by_repo = Counter(t['repo'] for t in tasks)
summary = {'tasks': len(tasks), 'repositories': dict(by_repo),
           'unique_repo_commits': len({(t['repo'], t['base_commit']) for t in tasks}),
           'short_problem_count_under_160_chars': sum(r['short_problem'] for r in rows),
           'problem_contains_url': sum(r['has_url'] for r in rows),
           'hints_present': sum(r['hints_chars'] > 0 for r in rows),
           'multiple_patch_files': sum(r['patch_files'] > 1 for r in rows)}
(out / 'dataset_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
# Leave one whole repository out to avoid near-identical commits or repo conventions leaking.
folds = {}
for repo in sorted(by_repo):
    folds[repo] = {'train': [t['instance_id'] for t in tasks if t['repo'] != repo],
                   'validation': [t['instance_id'] for t in tasks if t['repo'] == repo]}
(out / 'repository_folds.json').write_text(json.dumps(folds, indent=2) + '\n')
# A small diagnostic panel, explicitly not an unbiased accuracy sample.
panel = []
for repo in sorted(by_repo):
    candidates = sorted((r for r in rows if r['repo'] == repo), key=lambda r: (r['patch_added_lines'] + r['patch_removed_lines'], r['instance_id']))
    for i in sorted({0, len(candidates)//2, len(candidates)-1}):
        panel.append(candidates[i]['instance_id'])
(out / 'pilot_task_ids.json').write_text(json.dumps(panel, indent=2) + '\n')
# This is the only projection intended for agent prompts; labels stay in the evaluator.
inputs = ROOT / 'data/development/agent_inputs.jsonl'
inputs.parent.mkdir(parents=True, exist_ok=True)
with inputs.open('w') as f:
    for t in tasks:
        f.write(json.dumps({k: t.get(k, '') for k in ['instance_id', 'repo', 'base_commit', 'problem_statement', 'hints_text']}) + '\n')
print(json.dumps(summary, indent=2))
print('Diagnostic panel:', ', '.join(panel))
