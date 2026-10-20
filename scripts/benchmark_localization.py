"""CPU-only lexical localization audit. Labels are used only after ranking files."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
STOP = set('a an and are as at be been but by can code could def do does error file files fix for from function get has have i if import in into is it issue may method more new no not of on or our please pr python return should so support test tests than that the their then there these this to type use used using value was we when which will with would you your'.split())


def tokens(text):
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    return [t for t in re.findall(r'[a-zA-Z][a-zA-Z0-9_]*', text.lower()) if len(t) > 1 and t not in STOP]


def source_path(name):
    p = PurePosixPath(name)
    return (p.suffix == '.py' and not set(p.parts) & {'.git', '.venv', 'venv', 'tests', 'test', 'testing', '__pycache__'}
            and not p.name.startswith('test_') and not p.name.endswith('_test.py') and p.name != 'conftest.py')


def identifier_terms(statement):
    marked = re.findall(r'`([^`\n]+)`', statement)
    marked += re.findall(r'\b(?:[A-Za-z]+_[A-Za-z_0-9]+|[A-Z][a-z]+[A-Z][A-Za-z0-9]*)\b', statement)
    out = []
    for item in marked:
        for t in re.findall(r'[A-Za-z_][A-Za-z_0-9]*', item):
            if len(t) > 2 and t.lower() not in STOP and t not in out:
                out.append(t)
    return out[:24]


def evaluate(task):
    cache = ROOT / 'research/analysis/localization_cache' / (task['instance_id'] + '.json')
    if cache.exists():
        return json.loads(cache.read_text())
    started = time.monotonic()
    docs = {}
    # Read members without extracting or executing repository code.
    with tarfile.open(ROOT / 'data/competition/snapshots' / (task['instance_id'] + '.tgz'), 'r|gz') as tf:
        for m in tf:
            rel = m.name.removeprefix('./')
            if m.isfile() and source_path(rel) and m.size < 2_000_000:
                f = tf.extractfile(m)
                text = f.read().decode('utf-8', errors='replace')
                docs[rel] = (Counter(tokens(rel + '\n' + text)),
                             Counter(re.findall(r'[A-Za-z_][A-Za-z_0-9]*', text)))
    paths = sorted(docs)
    df = Counter()
    for bag, _ in docs.values():
        df.update(bag.keys())
    avg_len = sum(sum(bag.values()) for bag, _ in docs.values()) / max(1, len(paths))
    # Rank only from the issue and pre-fix source. Gold paths are read below, after ranks are frozen.
    statement = re.sub(r'https?://\S+', ' ', task['problem_statement'])
    statement = re.sub(r'## (?:Checklist|Type of changes).*', ' ', statement, flags=re.S)
    q = set(tokens(statement))
    identifiers = identifier_terms(statement)
    n = len(paths)
    bm25, exact = {}, {}
    for p in paths:
        bag, raw = docs[p]
        dl = sum(bag.values())
        score = 0.0
        for word in q:
            tf = bag.get(word, 0)
            if tf:
                idf = math.log(1 + (n - df[word] + .5) / (df[word] + .5))
                score += idf * tf * 2.5 / (tf + 1.5 * (.25 + .75 * dl / max(1, avg_len)))
        bm25[p] = score
        exact[p] = sum(min(raw.get(term, 0), 3) for term in identifiers)
    rank_bm25 = sorted((p for p in paths if bm25[p] > 0), key=lambda p: (-bm25[p], p))
    rank_exact = sorted((p for p in paths if exact[p] > 0), key=lambda p: (-exact[p], p))
    fusion = Counter()
    for ranking in [rank_bm25, rank_exact]:
        for i, p in enumerate(ranking, start=1):
            fusion[p] += 1 / (60 + i)
    rank_fusion = sorted(fusion, key=lambda p: (-fusion[p], p))
    first_identifier = identifiers[0] if identifiers else None
    rank_first = [p for p in paths if first_identifier and docs[p][1].get(first_identifier, 0)]
    gold = set(re.findall(r'^\+\+\+ b/(.+)$', task.get('patch', ''), re.M))
    existing_gold = gold & set(paths)
    rec = {'task_id': task['instance_id'], 'repo': task['repo'], 'source_files': n,
           'gold_existing_source_files': sorted(existing_gold), 'eligible': bool(existing_gold),
           'identifier_count': len(identifiers), 'identifiers': identifiers,
           'seconds': time.monotonic() - started, 'rankings': {}}
    for name, ranking in [('first_identifier', rank_first), ('identifier_counts', rank_exact),
                          ('bm25', rank_bm25), ('fusion', rank_fusion)]:
        rec['rankings'][name] = {'top10': ranking[:10], **{
            f'hit@{k}': bool(existing_gold & set(ranking[:k])) for k in [1, 5, 10]}}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(rec, indent=2) + '\n')
    return rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    tasks = [json.loads(l) for l in (ROOT / 'data/competition/tasks.jsonl').read_text().splitlines() if l.strip()]
    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(evaluate, t): t['instance_id'] for t in tasks}
        for f in as_completed(pending):
            rec = f.result()
            records.append(rec)
            print(f"[{len(records)}/{len(tasks)}] {rec['task_id']} {rec['source_files']} source files, {rec['seconds']:.1f}s", flush=True)
    valid = [r for r in records if r['eligible']]
    def stats(rows):
        return {arm: {f'hit@{k}': sum(r['rankings'][arm][f'hit@{k}'] for r in rows) / max(1, len(rows))
                      for k in [1, 5, 10]} for arm in ['first_identifier', 'identifier_counts', 'bm25', 'fusion']}
    summary = {'created_at': datetime.now(timezone.utc).isoformat(), 'tasks': len(records),
               'eligible_tasks': len(valid), 'no_extracted_identifiers': sum(not r['identifier_count'] for r in valid),
               'overall': stats(valid), 'by_repo': {repo: {'tasks': sum(r['repo'] == repo for r in valid),
                   'metrics': stats([r for r in valid if r['repo'] == repo])} for repo in sorted({r['repo'] for r in valid})},
               'method': 'Pre-fix Python source (excluding tests), issue-only identifiers, BM25 k1=1.5 b=.75, reciprocal rank fusion k=60. No labels in retrieval.',
               'limits': 'File recall against gold patch is a localization proxy; it is not agent resolution. This independent implementation differs from community benchmarks. No parameter tuning or model inference.',
               'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    out = ROOT / 'research/analysis'
    (out / 'localization_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (out / 'localization_results.json').write_text(json.dumps(sorted(records, key=lambda r: r['task_id']), indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
