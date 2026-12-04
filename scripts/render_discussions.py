"""Render a human-readable index of the archived competition forum.

The raw archive is written by ``scripts/refresh_discussions.py``.  This script
turns the current archive into a dated Markdown snapshot and keeps the previous
snapshot untouched.  It is deliberately read-only with respect to the archive.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'research' / 'raw'
DISC = RAW / 'discussions'

# Threads selected for the digest.  The IDs are stable discussion IDs.
DIGEST = [
    (759154, 'Offline harness on all 129 tasks; 5.5 min/task gave no clear gain'),
    (758969, '22 submissions: zip carrying a second agent, LB noise, E4B gives up early'),
    (758968, 'LoRA habit adapters changed behaviour but not live score'),
    (758854, 'Harness pitfalls: async functions absent from graph; bad skill name = 0.00'),
    (758821, 'Open E4B configs, weight-editing library and held-out sets'),
    (758817, 'Open toolkit for measuring run-to-run noise'),
    (758547, 'Skill-only bundle scores 0.00 live but works in Docker locally'),
    (758218, 'Agentless 31B run: 47/129 local; public vs hidden transfer'),
    (757893, 'Five scorer conventions block 24% of correct patches; audited task list'),
    (757626, 'Probing the public/private split; Yurnero: 17 / 14 / 13 solved-task bands'),
    (757588, 'A public 0.24 bundle rerun unchanged scored 0.17'),
    (755677, 'LoRA submissions scored 0.00; another team got 0.17 with rank-32'),
    (755291, '76% of a 300 s budget is decode; read_file truncates at 150 lines'),
    (754295, 'Private LB is one run; Yurnero: stability is part of the challenge'),
    (753973, 'Tool parser can loop forever on an array argument'),
    (753793, 'LoRA experience: no adapter beat base over repeated runs'),
    (753524, 'Public score is k/58; noise simulation and 1-task = 0.017'),
    (752220, 'Two final submissions: the better private score is used'),
    (752017, 'Current scorer contract: 12 h, compaction, repository split'),
    (751596, 'SFT / distillation LoRAs: loss falls, solve rate does not move'),
    (751487, 'Scorer-like local sandbox: 127/129 gold patches pass'),
    (751104, 'Small Model Development bonus ($10,000); deadline 2 December'),
]


def load_topics() -> list[dict]:
    return json.loads((RAW / 'topics.json').read_text())


def topic_record(topic: dict) -> dict:
    tid = topic['id']
    path = DISC / f'{tid}.json'
    if not path.exists():
        return {**topic, 'comments_archived': 0}
    saved = json.loads(path.read_text())
    comments = saved.get('comments', [])
    replies = sum(len(c.get('replies', [])) for c in comments)
    return {**topic, 'comments_archived': len(comments) + replies}


def esc(text: str) -> str:
    return (text or '').replace('|', '\\|').replace('\n', ' ').strip()


def row(t: dict) -> str:
    title = esc(t.get('title'))
    url = t.get('url') or f"/competitions/gemma-4-developer-agent/discussion/{t['id']}"
    link = f'[{title}](https://www.kaggle.com{url})'
    date = (t.get('postDate') or '')[:10]
    votes = t.get('votes')
    votes = '' if votes is None else str(votes)
    comments = t.get('comments_archived') or t.get('commentCount') or 0
    return f'| {link} | {esc(t.get("authorName"))} | {date} | {votes} | {comments} |'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--date', default=dt.date.today().isoformat())
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    topics = [topic_record(t) for t in load_topics()]
    topics.sort(key=lambda t: (t.get('postDate') or ''), reverse=True)
    dated = args.out or ROOT / 'research' / f'DISCUSSIONS_{args.date.replace("-", "")}.md'

    cutoff = '2026-10-20'
    new = [t for t in topics if (t.get('postDate') or '') >= cutoff]
    digest = {tid: note for tid, note in DIGEST}
    by_id = {t['id']: t for t in topics}

    lines = [
        '# Archived competition discussions',
        '',
        f'Snapshot: {args.date}. All {len(topics)} threads and their archived comments/replies.',
        'Raw JSON: `research/raw/discussions/` (dated copy: '
        f'`research/raw/discussions_{args.date.replace("-", "")}/`).',
        '',
        '## Digest: threads that change a decision',
        '',
        '| Thread | Why it matters |',
        '|---|---|',
    ]
    for tid, note in DIGEST:
        t = by_id.get(tid)
        if not t:
            continue
        url = t.get('url') or f"/competitions/gemma-4-developer-agent/discussion/{tid}"
        lines.append(f'| [{esc(t.get("title"))}](https://www.kaggle.com{url}) | {esc(note)} |')

    lines += [
        '',
        f'## New since {cutoff}',
        '',
        '| Thread | Author | Posted | Votes | Comments |',
        '|---|---|---|---:|---:|',
    ]
    lines += [row(t) for t in new]
    lines += [
        '',
        '## All archived threads',
        '',
        '| Thread | Author | Posted | Votes | Comments |',
        '|---|---|---|---:|---:|',
    ]
    lines += [row(t) for t in topics]
    lines.append('')
    dated.write_text('\n'.join(lines))
    print(f'wrote {dated} ({len(topics)} threads, {len(new)} since {cutoff})')


if __name__ == '__main__':
    main()
