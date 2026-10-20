"""Read-only issue-to-file candidate ranking; Python standard library only.

Ranking: BM25 over issue text plus identifier-occurrence counts, combined by
reciprocal rank fusion. October 2026 ablation (research/analysis/localization_ablation_summary.json):

- query cleaning: strip URLs, HTML comments, <details> blocks, "Discussion:" lines,
  the "## Pull Request" heading and Checklist / Type-of-changes / AI Disclaimer
  sections (section-scoped, not to end of text);
- fusion k=60, identifier cap 24;
- auxiliary trees (docs_src/, examples/, scripts/) receive a 0.5 score penalty,
  which fixed docs-heavy FastAPI rankings (top-5 68.8% -> 72.7%, top-10 82.0% -> 85.9%
  on 128 eligible tasks; small development-set effects, not an agent-resolution estimate).
Graph-neighbor enrichment was tested twice (provided calls graph and AST import graph) and underperformed raw fusion both times; it is not used here.
"""
from collections import Counter
import argparse
import json
import math
from pathlib import Path, PurePosixPath
import re
import subprocess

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


def rank_documents(docs, statement):
    """Rank a mapping path -> (token counts, literal identifier counts). No labels."""
    paths = sorted(docs)
    df = Counter()
    for bag, _ in docs.values():
        df.update(bag.keys())
    avg_len = sum(sum(bag.values()) for bag, _ in docs.values()) / max(1, len(paths))
    statement = re.sub(r'https?://\S+', ' ', statement)
    statement = re.sub(r'<!--.*?-->', ' ', statement, flags=re.S)
    statement = re.sub(r'<details>.*?</details>', ' ', statement, flags=re.S)
    statement = re.sub(r'^Discussion:.*$', ' ', statement, flags=re.M)
    statement = re.sub(r'^##+ (?:Pull Request)\s*$', ' ', statement, flags=re.M)
    statement = re.sub(r'^##+ (?:Checklist|Type of changes|AI Disclaimer)\b.*?(?=\n#+ |\Z)', ' ', statement, flags=re.S)
    # Full source inspection remains necessary after shortlisting.
    q = set(tokens(statement))
    identifiers = identifier_terms(statement)
    bm25, exact = {}, {}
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
    rb = sorted((p for p in paths if bm25[p] > 0), key=lambda p: (-bm25[p], p))
    re_ = sorted((p for p in paths if exact[p] > 0), key=lambda p: (-exact[p], p))
    fusion = Counter()
    for ranking in [rb, re_]:
        for i, p in enumerate(ranking, start=1):
            fusion[p] += 1 / (60 + i)
    rf = sorted(fusion, key=lambda p: (-fusion[p] * (0.5 if p.startswith(('docs_src/', 'examples/', 'scripts/')) else 1.0), p))
    first = identifiers[0] if identifiers else None
    return {'first_identifier': [p for p in paths if first and docs[p][1].get(first, 0)],
            'identifier_counts': re_, 'bm25': rb, 'fusion': rf}, identifiers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--top', type=int, default=10)
    args = parser.parse_args()
    import sys
    statement = sys.stdin.read(40_000)
    root = Path.cwd().resolve()
    result = subprocess.run(['git', 'ls-files', '-z'], cwd=root, capture_output=True, check=True)
    docs = {}
    for raw_path in result.stdout.split(b'\0'):
        rel = raw_path.decode('utf-8', errors='replace')
        if not rel or not source_path(rel):
            continue
        p = root / rel
        if p.is_symlink() or not p.is_file() or p.stat().st_size >= 2_000_000:
            continue
        text = p.read_text(errors='replace')
        docs[rel] = (Counter(tokens(rel + '\n' + text)), Counter(re.findall(r'[A-Za-z_][A-Za-z_0-9]*', text)))
    rankings, terms = rank_documents(docs, statement)
    print(json.dumps({'source_files': len(docs), 'identifiers': terms,
                      'candidates': rankings['fusion'][:max(1, min(args.top, 20))],
                      'note': 'Candidate ranking only. Read source and follow imports before editing.'}, indent=2))


if __name__ == '__main__':
    main()
