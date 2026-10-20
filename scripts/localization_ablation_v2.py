"""Localization v2: import-graph enrichment and multi-file coverage metrics (CPU-only).

Builds on localization_ablation.py (same cleaning, fusion and penalty configuration).
Adds, per task:
- coverage metrics: all-gold-in-top-K and mean fraction of gold files captured;
- AST-parsed import relations among eligible source files (stdlib only, no graph files);
- enrichment of the top-5 lexical candidates with import neighbors (importers,
  imports, or both) and the resulting coverage at a 10-slot budget.

Labels are consulted only after rankings are frozen.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import ast
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from localization_ablation import clean_statement, identifier_terms, rank_configs, source_path, tokens  # noqa: E402


def file_to_module_parts(rel):
    parts = rel.split('/')
    if parts[-1] == '__init__.py':
        return parts[:-1]
    return parts[:-1] + [parts[-1][:-3]]


def module_parts_to_files(parts, eligible):
    return [c for c in ('/'.join(parts) + '.py', '/'.join(parts) + '/__init__.py') if c in eligible]


def parse_imports(rel, text, eligible):
    out = set()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return out
    pkg = file_to_module_parts(rel)[:-1]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                out.update(module_parts_to_files(alias.name.split('.'), eligible))
        elif isinstance(node, ast.ImportFrom):
            base = node.module.split('.') if node.module else []
            if node.level:
                cut = node.level - 1
                if cut >= len(pkg) + 1:
                    base = []
                else:
                    base = pkg[:len(pkg) - cut] + base
            out.update(module_parts_to_files(base, eligible))
            for alias in node.names:
                out.update(module_parts_to_files(base + [alias.name], eligible))
    out.discard(rel)
    return out


def coverage(listing, gold, k):
    top = set(listing[:k])
    captured = len(gold & top)
    return captured / max(1, len(gold)), bool(gold) and gold <= top


def evaluate(task):
    started = time.monotonic()
    docs, texts = {}, {}
    with tarfile.open(ROOT / 'data/competition/snapshots' / (task['instance_id'] + '.tgz'), 'r|gz') as tf:
        for m in tf:
            rel = m.name.removeprefix('./')
            if m.isfile() and source_path(rel) and m.size < 2_000_000:
                text = tf.extractfile(m).read().decode('utf-8', errors='replace')
                texts[rel] = text
                docs[rel] = (Counter(tokens(rel + '\n' + text)),
                             Counter(re.findall(r'[A-Za-z_][A-Za-z_0-9]*', text)))
    eligible = set(docs)
    imports = {rel: parse_imports(rel, text, eligible) for rel, text in texts.items()}
    importers = {rel: set() for rel in eligible}
    for rel, targets in imports.items():
        for t in targets or ():
            importers[t].add(rel)
    statement = clean_statement(task['problem_statement'], 2)
    identifiers = identifier_terms(statement)
    base = rank_configs(docs, statement, identifiers)['fusion60_pen']
    gold = set(re.findall(r'^\+\+\+ b/(.+)$', task.get('patch', ''), re.M)) & eligible
    rec = {'task_id': task['instance_id'], 'repo': task['repo'], 'eligible': bool(gold),
           'gold_existing_source_files': sorted(gold), 'base_top5': base[:5],
           'base_top10': base[:10],
           'base_cov5': coverage(base, gold, 5), 'base_cov10': coverage(base, gold, 10)}
    seeds = base[:5]
    for direction, neighbours in [('importers', importers), ('imports', imports)]:
        counts = Counter()
        for s in seeds:
            if direction == 'importers':
                for f in importers.get(s, ()):
                    counts[f] += 1
            else:
                for f in imports.get(s) or ():
                    counts[f] += 1
        ordered = [f for f, _ in counts.most_common() if f not in seeds]
        enriched = seeds + ordered[:5]
        rec[f'enriched_{direction}_10'] = {'list': enriched, 'cov10': coverage(enriched, gold, 10),
                                           'size': len(enriched)}
    both = Counter()
    for s in seeds:
        for f in importers.get(s, ()):
            both[f] += 1
        for f in imports.get(s) or ():
            both[f] += 1
    ordered = [f for f, _ in both.most_common() if f not in seeds]
    enriched = seeds + ordered[:5]
    rec['enriched_both_10'] = {'list': enriched, 'cov10': coverage(enriched, gold, 10), 'size': len(enriched)}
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
    n = len(eligible)
    def mean(rows, key, index=0):
        return sum(r[key][index] for r in rows) / max(1, len(rows))
    summary = {
        'created_at': datetime.now(timezone.utc).isoformat(), 'tasks': len(records), 'eligible_tasks': n,
        'base': {'any_gold@5': sum(r['base_cov5'][0] > 0 for r in eligible) / n,
                 'any_gold@10': sum(r['base_cov10'][0] > 0 for r in eligible) / n,
                 'all_gold@5': sum(r['base_cov5'][1] for r in eligible) / n,
                 'all_gold@10': sum(r['base_cov10'][1] for r in eligible) / n,
                 'mean_coverage@5': mean(eligible, 'base_cov5'),
                 'mean_coverage@10': mean(eligible, 'base_cov10')},
        'by_repo': {}, 'method': 'AST import graph over eligible files; base ranking L2/fusion60_pen; labels after ranking.',
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    for direction in ['importers', 'imports', 'both']:
        key = f'enriched_{direction}_10'
        rows = [r for r in eligible if r[key]['size'] > 5]
        summary[f'enriched_{direction}'] = {
            'tasks_with_neighbours': len(rows),
            'any_gold@10': sum(r[key]['cov10'][0] > 0 for r in rows) / max(1, len(rows)),
            'all_gold@10': sum(r[key]['cov10'][1] for r in rows) / max(1, len(rows)),
            'mean_coverage@10': sum(r[key]['cov10'][0] for r in rows) / max(1, len(rows)),
            'mean_list_size': sum(r[key]['size'] for r in rows) / max(1, len(rows)),
        }
    repos = sorted({r['repo'] for r in eligible})
    for repo in repos:
        rows = [r for r in eligible if r['repo'] == repo]
        summary['by_repo'][repo] = {
            'tasks': len(rows),
            'any_gold@5': sum(r['base_cov5'][0] > 0 for r in rows) / len(rows),
            'any_gold@10': sum(r['base_cov10'][0] > 0 for r in rows) / len(rows),
            'all_gold@10': sum(r['base_cov10'][1] for r in rows) / len(rows),
            'mean_coverage@10': sum(r['base_cov10'][0] for r in rows) / len(rows),
        }
    out = ROOT / 'research/analysis'
    (out / 'localization_v2_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (out / 'localization_v2_results.json').write_text(json.dumps(records, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
