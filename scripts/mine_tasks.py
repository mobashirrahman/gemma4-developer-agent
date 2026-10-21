"""Mine SWE-style training tasks from merged PRs of the four competition repos.

Output: data/mined/tasks_candidates.jsonl (competition task format + extra
`pr_number`, `issue_number`, `FAIL_TO_PASS_candidates`, `validated`=False)
and research/analysis/mining_report.json.
"""
from collections import Counter
from pathlib import Path
import argparse
import json
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
CLONES = ROOT / 'data' / 'mined' / 'repos'
OUT = ROOT / 'data' / 'mined' / 'tasks_candidates.jsonl'
REPORT = ROOT / 'research' / 'analysis' / 'mining_report.json'
DEV = ROOT / 'data' / 'competition' / 'tasks.jsonl'

REPOS = {
    'fastapi/fastapi': ('fastapi', 'MIT'),
    'Textualize/rich': ('rich', 'MIT'),
    'psf/requests': ('requests', 'Apache-2.0'),
    'encode/httpx': ('httpx', 'BSD-3-Clause'),
}
SRC_PREFIXES = {'fastapi/fastapi': ('fastapi/',), 'Textualize/rich': ('rich/',),
                'psf/requests': ('src/requests/', 'requests/'),
                'encode/httpx': ('httpx/',)}

QUERY = '''query($o:String!,$n:String!,$after:String){repository(owner:$o,name:$n){
pullRequests(states:MERGED,first:50,after:$after,orderBy:{field:CREATED_AT,direction:ASC}){
pageInfo{hasNextPage endCursor}
nodes{number createdAt mergedAt mergeCommit{oid}
closingIssuesReferences(first:3){nodes{number title body createdAt repository{nameWithOwner}}}}}}}'''


def sh(*a, cwd=None, check=True):
    r = subprocess.run(a, cwd=cwd, capture_output=True, text=True, errors='replace')
    if check and r.returncode:
        raise RuntimeError(f'{a}: {r.stderr[:300]}')
    return r.stdout


def fetch_prs(repo, cache):
    if cache.exists():
        return json.loads(cache.read_text())
    o, n = repo.split('/')
    prs, after = [], None
    while True:
        args = ['gh', 'api', 'graphql', '-f', f'query={QUERY}', '-F', f'o={o}', '-F', f'n={n}']
        if after:
            args += ['-F', f'after={after}']
        d = json.loads(sh(*args))['data']['repository']['pullRequests']
        prs += [p for p in d['nodes'] if p['closingIssuesReferences']['nodes']]
        if not d['pageInfo']['hasNextPage']:
            break
        after = d['pageInfo']['endCursor']
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(prs))
    return prs


def is_test(path):
    p = path.lower()
    name = p.rsplit('/', 1)[-1]
    return (p.startswith(('tests/', 'test/')) or '/tests/' in p or '/test/' in p
            or name.startswith('test_') or name.endswith('_test.py') or name == 'conftest.py')


def clean_diff(text):
    """Strip git headers to match competition patch style (---/+++ then hunks)."""
    out, cur_new = [], None
    for ln in text.split('\n'):
        if ln.startswith(('diff --git', 'index ', 'new file mode', 'deleted file mode',
                          'similarity index', 'rename from', 'rename to', 'old mode', 'new mode')):
            continue
        out.append(ln)
    return '\n'.join(out)


def split_files(diff):
    """Return {path: diff_chunk} from a full git diff."""
    chunks, cur, path = {}, [], None
    for ln in diff.split('\n'):
        if ln.startswith('diff --git'):
            if path:
                chunks[path] = '\n'.join(cur)
            cur = [ln]
            path = ln.split(' b/', 1)[-1]
        else:
            cur.append(ln)
    if path:
        chunks[path] = '\n'.join(cur)
    return chunks


def f2p_candidates(test_chunks):
    c = []
    for path, ch in test_chunks.items():
        if not path.endswith('.py'):
            continue
        for ln in ch.split('\n'):
            m = re.match(r'^\+\s*(?:async\s+)?def\s+(test_\w+)', ln)
            if m:
                c.append(f'{path}::{m.group(1)}')
            elif ln.startswith('@@'):  # modified existing test: hunk context
                m = re.search(r'def\s+(test_\w+)', ln)
                if m:
                    c.append(f'{path}::{m.group(1)}')
    return sorted(set(c))


def toks(s):
    return set(re.findall(r'\w+', s.lower()[:3000]))


def jacc(a, b):
    return len(a & b) / max(1, len(a | b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--since', default='2020-01-01')
    ap.add_argument('--max-per-repo', type=int, default=150)
    ap.add_argument('--sim', type=float, default=0.6)
    args = ap.parse_args()

    dev = [json.loads(l) for l in DEV.open()]
    dev_pr = {(d['repo'], int(d['instance_id'].rsplit('_', 1)[1])) for d in dev}
    dev_base = {d['base_commit'] for d in dev}
    dev_tok = [toks(d['problem_statement']) for d in dev]
    dev_title = {d['problem_statement'].split('\n', 1)[0].strip().lower() for d in dev}

    excl, kept, per_repo = Counter(), [], Counter()
    for repo, (short, lic) in REPOS.items():
        clone = CLONES / short
        if not clone.exists():
            sh('git', 'clone', '--quiet', f'https://github.com/{repo}.git', str(clone))
        prs = fetch_prs(repo, ROOT / 'data' / 'mined' / f'prs_{short}.json')
        for pr in reversed(prs):  # newest first so --max-per-repo keeps recent
            if per_repo[repo] >= args.max_per_repo:
                break
            if pr['createdAt'] < args.since:
                excl['before_since'] += 1; continue
            iss = next((i for i in pr['closingIssuesReferences']['nodes']
                        if i['repository']['nameWithOwner'] == repo), None)
            if not iss:
                excl['issue_other_repo'] += 1; continue
            if (repo, pr['number']) in dev_pr:
                excl['dev_pr_number'] += 1; continue
            oid = (pr.get('mergeCommit') or {}).get('oid')
            if not oid:
                excl['no_merge_commit'] += 1; continue
            parents = sh('git', 'rev-list', '--parents', '-n', '1', oid, cwd=clone, check=False).split()
            if len(parents) < 2:
                excl['merge_commit_missing'] += 1; continue
            base = parents[1]
            if base in dev_base:
                excl['dev_base_commit'] += 1; continue
            diff = sh('git', 'diff', '--no-color', '--no-ext-diff', '--no-renames', base, oid, cwd=clone, check=False)
            files = split_files(diff)
            tests = {p: c for p, c in files.items() if is_test(p)}
            src = {p: c for p, c in files.items() if not is_test(p)}
            if not tests:
                excl['no_test_files'] += 1; continue
            if not any(p.endswith('.py') and p.startswith(SRC_PREFIXES[repo]) for p in src):
                excl['no_source_py (docs/other only)'] += 1; continue
            if any('GIT binary patch' in c or 'Binary files' in c for c in files.values()):
                excl['binary_diff'] += 1; continue
            ps = f"{iss['title']}\n\n{iss['body'] or ''}".strip()
            if iss['title'].strip().lower() in dev_title:
                excl['dev_title_dup'] += 1; continue
            t = toks(ps)
            if any(jacc(t, d) >= args.sim for d in dev_tok):
                excl['dev_near_dup_problem'] += 1; continue
            f2p = f2p_candidates(tests)
            if not f2p:
                excl['no_static_f2p'] += 1; continue
            if len(ps) < 40:
                excl['problem_too_short'] += 1; continue
            kept.append({
                'instance_id': f'{short}_{pr["number"]}', 'repo': repo, 'base_commit': base,
                'patch': clean_diff('\n'.join(src.values())).strip('\n') + '\n',
                'test_patch': clean_diff('\n'.join(tests.values())).strip('\n') + '\n',
                'problem_statement': ps, 'hints_text': '',
                'created_at': pr['createdAt'],
                'pr_number': pr['number'], 'issue_number': iss['number'],
                'FAIL_TO_PASS_candidates': f2p, 'validated': False, 'license': lic,
            })
            per_repo[repo] += 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open('w') as f:
        for k in kept:
            f.write(json.dumps(k) + '\n')
    dates = sorted(k['created_at'] for k in kept)
    REPORT.write_text(json.dumps({
        'total': len(kept), 'per_repo': dict(per_repo), 'exclusions': dict(excl),
        'date_range': [dates[0], dates[-1]] if dates else None,
        'since': args.since, 'sim_threshold': args.sim,
        'licenses': {r: v[1] for r, v in REPOS.items()},
        'notes': 'FAIL_TO_PASS_candidates are static (added/modified tests); unvalidated. '
                 'base_commit = first parent of merge commit.',
    }, indent=2))
    print(json.dumps({'total': len(kept), 'per_repo': dict(per_repo), 'excl': dict(excl)}, indent=1))


if __name__ == '__main__':
    main()
