"""Localization ablation grid (CPU-only, issue-only queries).

Extends benchmark_localization.py with query-cleaning levels, token modes, fusion
parameters, identifier caps, path-token ablations and an optional graph-neighbor
enrichment pass. Labels (reference-patch paths) are consulted only after rankings
are frozen, exactly as in the baseline benchmark.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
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


def identifier_terms(statement, cap=24):
    marked = re.findall(r'`([^`\n]+)`', statement)
    marked += re.findall(r'\b(?:[A-Za-z]+_[A-Za-z_0-9]+|[A-Z][a-z]+[A-Z][A-Za-z0-9]*)\b', statement)
    out = []
    for item in marked:
        for t in re.findall(r'[A-Za-z_][A-Za-z_0-9]*', item):
            if len(t) > 2 and t.lower() not in STOP and t not in out:
                out.append(t)
    return out[:cap]


def clean_statement(statement, level):
    s = re.sub(r'https?://\S+', ' ', statement)
    if level >= 1:
        s = re.sub(r'<!--.*?-->', ' ', s, flags=re.S)
        s = re.sub(r'<details>.*?</details>', ' ', s, flags=re.S)
        s = re.sub(r'^Discussion:.*$', ' ', s, flags=re.M)
    if level == 0:
        s = re.sub(r'## (?:Checklist|Type of changes).*', ' ', s, flags=re.S)
    else:
        s = re.sub(r'^##+ (?:Pull Request)\s*$', ' ', s, flags=re.M)
        s = re.sub(r'^##+ (?:Checklist|Type of changes|AI Disclaimer)\b.*?(?=\n#+ |\Z)', ' ', s, flags=re.S)
    return s


def rank_configs(docs, statement, identifiers, caps=(24, 48, 12)):
    paths = sorted(docs)
    df = Counter()
    for bag, _ in docs.values():
        df.update(bag.keys())
    avg_len = sum(sum(bag.values()) for bag, _ in docs.values()) / max(1, len(paths))
    q = set(tokens(statement))
    bm25, exact, exact_pathless = {}, {}, {}
    for p in paths:
        bag, raw = docs[p]
        dl = sum(bag.values())
        score = 0.0
        for word in q:
            tf = bag.get(word, 0)
            if tf:
                idf = math.log(1 + (len(paths) - df[word] + .5) / (df[word] + .5))
                score += idf * tf * 2.5 / (tf + 1.5 * (.25 + .75 * dl / max(1, avg_len)))
        bm25[p] = score
        exact[p] = sum(min(raw.get(term, 0), 3) for term in identifiers)
    rank_bm25 = sorted((p for p in paths if bm25[p] > 0), key=lambda p: (-bm25[p], p))
    rank_ident = sorted((p for p in paths if exact[p] > 0), key=lambda p: (-exact[p], p))

    def rrf(weight_bm25=1.0, weight_ident=1.0, k=60):
        fusion = Counter()
        for ranking, weight in [(rank_bm25, weight_bm25), (rank_ident, weight_ident)]:
            for i, p in enumerate(ranking, start=1):
                fusion[p] += weight / (k + i)
        return sorted(fusion, key=lambda p: (-fusion[p], p))

    # BM25 with path tokens removed from the document bag. bag == tokens(path) + tokens(text),
    # so the subtraction is exact.
    pathless = {}
    for p in paths:
        bag, _ = docs[p]
        reduced = Counter(bag)
        reduced.subtract(Counter(tokens(p)))
        pathless[p] = +reduced
    df2 = Counter()
    for bag in pathless.values():
        df2.update(bag.keys())
    avg_len2 = sum(sum(bag.values()) for bag in pathless.values()) / max(1, len(paths))
    bm25_pathless = {}
    for p in paths:
        bag = pathless[p]
        dl = sum(bag.values())
        score = 0.0
        for word in q:
            tf = bag.get(word, 0)
            if tf:
                idf = math.log(1 + (len(paths) - df2[word] + .5) / (df2[word] + .5))
                score += idf * tf * 2.5 / (tf + 1.5 * (.25 + .75 * dl / max(1, avg_len2)))
        bm25_pathless[p] = score
    rank_bm25_pathless = sorted((p for p in paths if bm25_pathless[p] > 0), key=lambda p: (-bm25_pathless[p], p))
    fusion_nopath = Counter()
    for ranking in [rank_bm25_pathless, rank_ident]:
        for i, p in enumerate(ranking, start=1):
            fusion_nopath[p] += 1 / (60 + i)
    rank_fusion_nopath = sorted(fusion_nopath, key=lambda p: (-fusion_nopath[p], p))

    out = {
        'bm25': rank_bm25,
        'ident': rank_ident,
        'fusion60': rrf(),
        'fusion_k10': rrf(k=10),
        'fusion_k100': rrf(k=100),
        'fusion_w_id1.5': rrf(weight_ident=1.5),
        'fusion_nopath': rank_fusion_nopath,
    }
    # Path-class penalty applied to the fusion score of auxiliary trees (docs_src, examples, scripts).
    def penalty(p):
        return 0.5 if p.startswith(('docs_src/', 'examples/', 'scripts/')) else 1.0
    fusion_base = Counter()
    for ranking in [rank_bm25, rank_ident]:
        for i, p in enumerate(ranking, start=1):
            fusion_base[p] += 1 / (60 + i)
    out['fusion60_pen'] = sorted(fusion_base, key=lambda p: (-fusion_base[p] * penalty(p), p))
    for cap in caps:
        ids = identifier_terms(statement, cap=cap)
        scores = {p: sum(min(docs[p][1].get(t, 0), 3) for t in ids) for p in paths}
        ranking = sorted((p for p in paths if scores[p] > 0), key=lambda p: (-scores[p], p))
        fusion = Counter()
        for r in [rank_bm25, ranking]:
            for i, p in enumerate(r, start=1):
                fusion[p] += 1 / (60 + i)
        out[f'fusion_idcap{cap}'] = sorted(fusion, key=lambda p: (-fusion[p], p))
    return out


def graph_enrich(task, fusion_ranking, eligible):
    gpath = ROOT / 'data/competition/graphs' / f"{task['instance_id'].split('_')[0]}_{task['base_commit']}.json"
    if not gpath.exists():
        return None
    graph = json.loads(gpath.read_text())
    node_file = {}
    for node in graph.get('nodes', []):
        parts = str(node.get('name', '')).split('.')
        for i in range(len(parts), 0, -1):
            cand = '/'.join(parts[:i]) + '.py'
            if cand in eligible:
                node_file[node.get('name')] = cand
                break
    adjacency = {}
    for edge in graph.get('edges', []):
        s, t = edge.get('source'), edge.get('target')
        if s in node_file and t in node_file and node_file[s] != node_file[t]:
            adjacency.setdefault(node_file[s], Counter())[node_file[t]] += 1
            adjacency.setdefault(node_file[t], Counter())[node_file[s]] += 1
    seeds = fusion_ranking[:5]
    neighbours = Counter()
    for f in seeds:
        for nf, w in adjacency.get(f, {}).items():
            neighbours[nf] += w
    ordered = [f for f, _ in neighbours.most_common() if f not in seeds]
    return {'seeds': seeds, 'neighbour_files': ordered}


def evaluate(task):
    started = time.monotonic()
    docs = {}
    with tarfile.open(ROOT / 'data/competition/snapshots' / (task['instance_id'] + '.tgz'), 'r|gz') as tf:
        for m in tf:
            rel = m.name.removeprefix('./')
            if m.isfile() and source_path(rel) and m.size < 2_000_000:
                f = tf.extractfile(m)
                text = f.read().decode('utf-8', errors='replace')
                docs[rel] = (Counter(tokens(rel + '\n' + text)), Counter(re.findall(r'[A-Za-z_][A-Za-z_0-9]*', text)))
    eligible = set(docs)
    gold = set(re.findall(r'^\+\+\+ b/(.+)$', task.get('patch', ''), re.M))
    existing_gold = gold & eligible
    rec = {'task_id': task['instance_id'], 'repo': task['repo'], 'eligible': bool(existing_gold),
           'gold_existing_source_files': sorted(existing_gold), 'variants': {}}
    for level in (0, 1, 2):
        statement = clean_statement(task['problem_statement'], level)
        identifiers = identifier_terms(statement)
        for name, ranking in rank_configs(docs, statement, identifiers).items():
            key = f'L{level}/{name}'
            rec['variants'][key] = {'top10': ranking[:10], **{f'hit@{k}': bool(existing_gold & set(ranking[:k])) for k in (1, 3, 5, 10)}}
    # Graph enrichment on the incumbent configuration.
    primary = rec['variants']['L2/fusion60']['top10'] or rec['variants']['L0/fusion60']['top10']
    graph = graph_enrich(task, primary, eligible)
    if graph is not None:
        e10 = graph['seeds'] + [f for f in graph['neighbour_files'] if f not in graph['seeds']][:5]
        e15 = graph['seeds'] + [f for f in graph['neighbour_files'] if f not in graph['seeds']][:10]
        rec['graph'] = {'seeds': graph['seeds'], 'neighbour_files': graph['neighbour_files'][:15],
                        'enriched10_hit10': bool(existing_gold & set(e10)), 'enriched10_size': len(e10),
                        'enriched15_hit15': bool(existing_gold & set(e15)), 'enriched15_size': len(e15)}
    rec['seconds'] = time.monotonic() - started
    return rec


def main():
    tasks = [json.loads(l) for l in (ROOT / 'data/competition/tasks.jsonl').read_text().splitlines() if l.strip()]
    records = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = {pool.submit(evaluate, t): t['instance_id'] for t in tasks}
        for f in as_completed(pending):
            rec = f.result()
            records.append(rec)
            print(f"[{len(records)}/{len(tasks)}] {rec['task_id']} {rec['seconds']:.1f}s", flush=True)
    eligible = [r for r in records if r['eligible']]
    keys = sorted({k for r in eligible for k in r['variants']})
    def hit(rows, key, k):
        return sum(r['variants'][key][f'hit@{k}'] for r in rows) / max(1, len(rows))
    overall = {key: {f'hit@{k}': hit(eligible, key, k) for k in (1, 3, 5, 10)} for key in keys}
    by_repo = {repo: {key: {f'hit@{k}': hit([r for r in eligible if r['repo'] == repo], key, k) for k in (1, 3, 5, 10)}
                      for key in keys} for repo in sorted({r['repo'] for r in eligible})}
    baseline_key = 'L0/fusion60'
    enriched = [r for r in eligible if 'graph' in r]
    baseline_top15 = []
    for r in enriched:
        top = r['variants'][baseline_key]['top10']
        baseline_top15.append(bool(set(r['gold_existing_source_files']) & set(top[:15])))
    graph_summary = {
        'tasks_with_graph': len(enriched),
        'baseline_top5_hit5': hit(enriched, baseline_key, 5),
        'baseline_top10_hit10': hit(enriched, baseline_key, 10),
        'enriched10_hit10': sum(r['graph']['enriched10_hit10'] for r in enriched) / max(1, len(enriched)),
        'enriched15_hit15': sum(r['graph']['enriched15_hit15'] for r in enriched) / max(1, len(enriched)),
        'mean_enriched10_size': sum(r['graph']['enriched10_size'] for r in enriched) / max(1, len(enriched)),
    }
    summary = {'created_at': datetime.now(timezone.utc).isoformat(), 'tasks': len(records),
               'eligible_tasks': len(eligible), 'variants': len(keys),
               'overall': overall, 'by_repo': by_repo, 'graph': graph_summary,
               'method': 'Issue-only queries; pre-fix source; labels consulted after ranking. Ablation grid, no model inference.',
               'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    out = ROOT / 'research/analysis'
    (out / 'localization_ablation_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (out / 'localization_ablation_results.json').write_text(json.dumps(records, indent=2) + '\n')
    show = {k: overall[k] for k in sorted(overall)}
    print(json.dumps({'eligible': len(eligible), 'overall': show, 'graph': graph_summary}, indent=2))


if __name__ == '__main__':
    main()
