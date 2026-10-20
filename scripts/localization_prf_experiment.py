"""Query-expansion experiment: pseudo-relevance feedback for terse localization queries.

Motivated by the SWE-bench probe: title-only queries score 68.4% top-5 versus 77.2% for
full statements. This tests whether expanding a short query with distinctive terms from
the top-retrieved files (classic PRF) recovers that gap — on both the competition
development snapshots and the cached SWE-bench-Lite checkouts.

Corpora:
- dev: 129 competition snapshots (tarfile read, same filtering as the ablations);
- swebench: 57 cached SWE-bench-Lite checkouts with gold paths from the probe results.
Query regimes: full statement, title-only, and title-only + PRF (top-k files, m terms).
Ranks are computed before any gold labels are consulted.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import glob
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from localization_ablation import STOP, clean_statement, identifier_terms, source_path, tokens  # noqa: E402


def rank(docs, statement, expansion=(), penalty=True):
    paths = sorted(docs)
    df = Counter()
    for bag, _ in docs.values():
        df.update(bag.keys())
    avg_len = sum(sum(bag.values()) for bag, _ in docs.values()) / max(1, len(paths))
    q = set(tokens(statement)) | set(expansion)
    identifiers = identifier_terms(statement)
    bm25, exact = {}, {}
    for p in paths:
        bag, raw = docs[p]
        length = sum(bag.values())
        score = 0.0
        for word in q:
            tf = bag.get(word, 0)
            if tf:
                idf = math.log(1 + (len(paths) - df[word] + .5) / (df[word] + .5))
                score += idf * tf * 2.5 / (tf + 1.5 * (.25 + .75 * length / max(1, avg_len)))
        bm25[p] = score
        exact[p] = sum(min(raw.get(term, 0), 3) for term in identifiers)
    rank_bm25 = sorted((p for p in paths if bm25[p] > 0), key=lambda p: (-bm25[p], p))
    rank_ident = sorted((p for p in paths if exact[p] > 0), key=lambda p: (-exact[p], p))
    fusion = Counter()
    for ranking in [rank_bm25, rank_ident]:
        for i, p in enumerate(ranking, start=1):
            fusion[p] += 1 / (60 + i)
    def fsort(p):
        return -fusion[p] * (0.5 if penalty and p.startswith(('docs_src/', 'examples/', 'scripts/')) else 1.0)
    return sorted(fusion, key=lambda p: (fsort(p), p)), len(paths)


def expansion_terms(docs, base_ranking, k, max_terms, exclude):
    counts = Counter()
    for index, path in enumerate(base_ranking[:k]):
        bag, _ = docs[path]
        for term, count in bag.items():
            if term in STOP or len(term) < 4 or term in exclude:
                continue
            counts[term] += count / (index + 1)
    n = len(docs)
    df = Counter()
    for bag, _ in docs.values():
        df.update(bag.keys())
    scored = {t: c * math.log(1 + n / (1 + df.get(t, 0))) for t, c in counts.items()}
    return [t for t, _ in sorted(scored.items(), key=lambda kv: -kv[1])[:max_terms]]


def evaluate_dev(task):
    docs = {}
    with tarfile.open(ROOT / 'data/competition/snapshots' / (task['instance_id'] + '.tgz'), 'r|gz') as tf:
        for member in tf:
            rel = member.name.removeprefix('./')
            if member.isfile() and source_path(rel) and member.size < 2_000_000:
                text = tf.extractfile(member).read().decode('utf-8', errors='replace')
                docs[rel] = (Counter(tokens(rel + '\n' + text)),
                             Counter(re.findall(r'[A-Za-z_][A-Za-z_0-9]*', text)))
    gold = set(re.findall(r'^\+\+\+ b/(.+)$', task.get('patch', ''), re.M)) & set(docs)
    full = clean_statement(task['problem_statement'], 2)
    title = task['problem_statement'].strip().split('\n')[0]
    out = {'task_id': task['instance_id'], 'eligible': bool(gold), 'gold': sorted(gold)}
    base_title, _ = rank(docs, title)
    out['title'] = base_title
    for k, m in [(3, 20), (5, 20)]:
        terms = expansion_terms(docs, base_title, k, m, exclude=set(tokens(title)))
        expanded, _ = rank(docs, title, expansion=terms)
        out[f'title_prf_k{k}'] = expanded
    out['full'] = rank(docs, full)[0]
    for key in ['title', 'title_prf_k3', 'title_prf_k5', 'full']:
        out[f'{key}_hit@5'] = bool(gold & set(out[key][:5]))
        out[f'{key}_hit@1'] = bool(gold & set(out[key][:1]))
    return out


def swebench_docs(checkout):
    files = subprocess.run(['git', 'ls-files', '-z'], cwd=checkout, capture_output=True, check=True).stdout
    docs = {}
    for raw in files.split(b'\0'):
        rel = raw.decode('utf-8', errors='replace')
        if not rel or not source_path(rel):
            continue
        path = Path(checkout) / rel
        if path.is_symlink() or not path.is_file() or path.stat().st_size >= 2_000_000:
            continue
        text = path.read_text(errors='replace')
        docs[rel] = (Counter(tokens(rel + '\n' + text)),
                     Counter(re.findall(r'[A-Za-z_][A-Za-z_0-9]*', text)))
    return docs


def fetch_titles():
    titles = {}
    for offset in (0, 100, 200):
        url = ('https://datasets-server.huggingface.co/rows?dataset=princeton-nlp%2FSWE-bench_Lite'
               f'&config=default&split=test&offset={offset}&length=100')
        with urllib.request.urlopen(url, timeout=120) as response:
            page = json.loads(response.read().decode())
        for row in page.get('rows', []):
            statement = row['row']['problem_statement']
            titles[row['row']['instance_id']] = statement.strip().split('\n')[0]
    return titles


def evaluate_swebench(record, title):
    checkout = Path(record['checkout'])
    if not checkout.exists():
        return {'instance_id': record['instance_id'], 'error': 'missing checkout'}
    docs = swebench_docs(checkout)
    gold = set(record['gold_files']) & set(docs)
    out = {'instance_id': record['instance_id'], 'eligible': bool(gold), 'gold': sorted(gold)}
    base_title, _ = rank(docs, title)
    out['title'] = base_title[:10]
    for k, m in [(3, 20), (5, 20)]:
        terms = expansion_terms(docs, base_title, k, m, exclude=set(tokens(title)))
        expanded, _ = rank(docs, title, expansion=terms)
        out[f'title_prf_k{k}'] = expanded[:10]
    for key in ['title', 'title_prf_k3', 'title_prf_k5']:
        out[f'{key}_hit@5'] = bool(gold & set(out[key][:5]))
        out[f'{key}_hit@1'] = bool(gold & set(out[key][:1]))
    return out


def metrics(rows, keys):
    ok = [r for r in rows if r.get('eligible')]
    summary = {}
    for key in keys:
        n = max(1, len(ok))
        summary[key] = {'hit@1': round(sum(r[f'{key}_hit@1'] for r in ok) / n, 3),
                        'hit@5': round(sum(r[f'{key}_hit@5'] for r in ok) / n, 3)}
    return {'n': len(ok), **summary}


def main():
    started = time.monotonic()
    tasks = [json.loads(l) for l in (ROOT / 'data/competition/tasks.jsonl').read_text().splitlines() if l.strip()]
    dev_rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for f in as_completed([pool.submit(evaluate_dev, t) for t in tasks]):
            dev_rows.append(f.result())
    print(f'dev done: {round(time.monotonic() - started)}s', flush=True)
    probe = json.loads((ROOT / 'research/analysis/swebench_localization_probe.json').read_text())
    titles = fetch_titles()
    sb_rows = []
    for record in probe['records']:
        if 'error' in record:
            continue
        sb_rows.append(evaluate_swebench(record, titles.get(record['instance_id'], '')))
    print(f'swebench done: {round(time.monotonic() - started)}s', flush=True)
    summary = {'created_at': datetime.now(timezone.utc).isoformat(),
               'dev': metrics(dev_rows, ['title', 'title_prf_k3', 'title_prf_k5', 'full']),
               'swebench': metrics(sb_rows, ['title', 'title_prf_k3', 'title_prf_k5']),
               'note': ('PRF = top-k files from the title-only ranking, expansion terms weighted by '
                        'frequency rank and global IDF; labels after ranking. Query-regime experiment, '
                        'not a resolution estimate.'),
               'seconds': round(time.monotonic() - started, 1)}
    (ROOT / 'research/analysis/localization_prf_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (ROOT / 'research/analysis/localization_prf_results.json').write_text(json.dumps(
        {'dev': dev_rows, 'swebench': sb_rows}, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
