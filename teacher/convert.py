#!/usr/bin/env python3
"""OpenCode teacher events -> Gemma-chat-format training records.

Follows scripts/build_trajectories.py / convert_swe_smith.py conventions: neutral message list, system prompt
dropped (inject the deployed prompt at training time), assistant entries carry `message` and `tool_calls`
[{name, arguments}], tool results are separate role=tool turns. Reasoning goes to a `thinking` field on the
assistant turn (the thinking channel at render time). `swegemma_` prefixes are stripped so names match the harness.

  python teacher/convert.py data/teacher_runs/pilot --out research/analysis/trajectories/teacher_pilot.jsonl
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

PREFIX = 'swegemma_'
HARNESS_TOOLS = {'run_command', 'read_file', 'edit_file', 'write_file', 'search_similar_code',
                 'get_code_subgraph', 'get_code_neighbors', 'get_status', 'submit_patch'}


# Memorization / contamination: reasoning that recalls the upstream fix instead of deriving it.
MEMO_PATTERNS = [r'\brecall(?:s|ed|ing)?\b[^.\n]{0,60}\b(?:fix|patch|PR|commit|upstream|implementation|change|resolution|solution)\b',
                 r'\bupstream\W+(?:\w+\W+){0,3}(?:fix|patch|PR|commit|implementation|change|solution|version)\b',
                 r'\b(?:fix|patch|PR|commit|implementation|change|solution)\W+(?:\w+\W+){0,3}upstream\b', r'\bactual (?:fix|patch|commit|pr|implementation)\b',
                 r'\bPR\s*#\s*\d+', r'\bpull request\s*#?\s*\d+', r'\bI (?:remember|memori[sz]ed)\b',
                 r'\b(?:the )?(?:real|original|official) (?:fix|patch|commit|implementation)\b',
                 r'\b(?:fixed|fix(?:es)?|resolved) (?:in|by) (?:commit|PR|pull)\b', r'\bcommit\b[^\n]{0,40}#\s*\d+',
                 r'\bI know (?:how|that) (?:this|the) (?:was|is) (?:fixed|implemented)']
MEMO_RE = re.compile('|'.join(MEMO_PATTERNS), re.I)


def memorization_flags(messages, instance_id: str):
    """Matched snippets from assistant thinking/text that suggest recalling the upstream fix. The task's own PR number
    (instance_id suffix) counts as a hit when mentioned as '#N' / 'PR N' / 'pull/N'."""
    pr = instance_id.rsplit('_', 1)[-1]
    pr_re = re.compile(rf'(?:#|\bPR\s*|pull/|\bcommit\b[^\n]{{0,40}}){pr}\b', re.I)
    hits = []
    for m in messages:
        if m['role'] != 'assistant':
            continue
        for txt in (m.get('thinking') or '', m.get('message') or ''):
            for rx in (MEMO_RE, pr_re):
                for mt in rx.finditer(txt):
                    a = max(0, mt.start() - 40)
                    hits.append(txt[a:mt.end() + 40].replace('\n', ' '))
    return hits[:5]


# Sentence-level scrub: also drops PR/issue/commit numbers and library version-history talk.
SCRUB_EXTRA = [r'(?:\bPR|\bpull request|\bissue|\bcommit|\bpull/)\s*#?\s*\d+', r'(?<![\w/])#\d{2,}\b', r'\b[0-9a-f]{7,40}\b(?=[^\n]{0,20}\bcommit\b)|\bcommit\s+[0-9a-f]{7,40}\b',
               r'\b(?:introduced|added|changed|fixed|removed|deprecated|released|regressed|backported)\s+in\s+(?:v(?:ersion)?\s*)?\d+\.\d+',
               r'\b(?:in|since|before|after|until)\s+(?:version\s+|v)\d+\.\d+(?:\.\d+)?\b', r'\bupstream\b', r'\b(?:let me|i (?:can|will|must|should)|trying to|try to) recall\b', r'\b(?:from|search|searching|my|in) memory\b', r'\bI (?:believe|think) (?:current|latest) \w+ (?:does|has|uses)\b', r'\b(?:changelog|release notes?|release history|version history)\b']
SCRUB_RE = re.compile('|'.join(SCRUB_EXTRA + MEMO_PATTERNS), re.I)
SENT_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z`"\'(])|\n+')
CODE_READ_RE = re.compile(r'\b(?:cat|sed|grep|head|tail|less|nl|awk)\b')


def scrub_text(txt: str):
    """Remove sentences matching SCRUB_RE; returns (clean, removed_chars). Fenced code blocks are left alone."""
    out, removed, drop_code = [], 0, False
    for blk in re.split(r'(```.*?```)', txt, flags=re.S):
        if blk.startswith('```'):
            if drop_code:   # code introduced by a removed recall sentence ("From memory:")
                removed += len(blk)
            else:
                out.append(blk)
            drop_code = False
            continue
        drop_code = False
        for para in blk.split('\n\n'):
            keep = []
            for sent in SENT_SPLIT.split(para):
                if SCRUB_RE.search(sent):
                    removed += len(sent)
                    drop_code = sent.rstrip().endswith(':')
                elif sent.strip():
                    drop_code = False
                    keep.append(sent.strip())
            out.append(' '.join(keep))
    clean = re.sub(r'\n{3,}', '\n\n', '\n\n'.join(p for p in out if p)).strip()
    return clean, removed


def scrub_messages(messages):
    """In-place scrub of assistant thinking/text. Returns stats incl. fraction of assistant turns with non-empty reasoning."""
    removed = total = turns = nonempty = 0
    for m in messages:
        if m['role'] != 'assistant':
            continue
        turns += 1
        for k in ('thinking', 'message'):
            if m.get(k):
                total += len(m[k])
                m[k], r = scrub_text(m[k])
                removed += r
        if (m.get('thinking') or '').strip():
            nonempty += 1
    return {'scrubbed_chars': removed, 'scrub_ratio': round(removed / total, 4) if total else 0.0,
            'reasoning_turn_frac': round(nonempty / turns, 3) if turns else 0.0}


def grounding_ok(messages) -> bool:
    """Every file edited via edit_file/write_file was read earlier (read_file, or run_command cat/sed/grep naming it)."""
    seen = set()
    for m in messages:
        for c in m.get('tool_calls') or []:
            a = c['arguments'] or {}
            path = a.get('path') or a.get('file_path') or a.get('filename') or ''
            if c['name'] == 'read_file' and path:
                seen.add(path.lstrip('./'))
            elif c['name'] == 'run_command' and CODE_READ_RE.search(a.get('command') or ''):
                seen.update(t.lstrip('./') for t in re.split(r'[\s\'"|;&<>]+', a.get('command') or '') if '.' in t or '/' in t)
            elif c['name'] in ('edit_file', 'write_file') and path:
                p = path.lstrip('./')
                if not any(p == s or p.endswith('/' + s) or s.endswith('/' + p) for s in seen):
                    return False
    return True


def events_to_messages(events_path: Path, prompt: str):
    turns, order = {}, []
    for line in open(events_path):
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        part = ev.get('part') or {}
        mid = part.get('messageID')
        if ev.get('type') not in ('reasoning', 'text', 'tool_use') or not mid:
            continue
        if mid not in turns:
            turns[mid] = {'thinking': [], 'text': [], 'tools': []}
            order.append(mid)
        t = turns[mid]
        if ev['type'] == 'reasoning':
            t['thinking'].append(part.get('text') or '')
        elif ev['type'] == 'text':
            t['text'].append(part.get('text') or '')
        else:
            t['tools'].append(part)
    messages = [{'role': 'user', 'message': prompt}]
    problems = Counter()
    for mid in order:
        t = turns[mid]
        entry = {'role': 'assistant', 'message': '\n'.join(t['text'])}
        if t['thinking']:
            entry['thinking'] = '\n'.join(t['thinking'])
        outs = []
        calls = []
        for part in t['tools']:
            name = part.get('tool', '')
            if not name.startswith(PREFIX) or name[len(PREFIX):] not in HARNESS_TOOLS:
                problems['non_harness_tool'] += 1
                continue
            st = part.get('state') or {}
            calls.append({'name': name[len(PREFIX):], 'arguments': st.get('input') or {}})
            out = st.get('output')
            if out is None:
                out = json.dumps({'status': 'error', 'error_type': 'ToolError', 'error_message': str(st.get('error', ''))})
                problems['tool_without_output'] += 1
            outs.append(out if isinstance(out, str) else json.dumps(out))
        if calls:
            entry['tool_calls'] = calls
        messages.append(entry)
        messages.extend({'role': 'tool', 'content': o} for o in outs)
    return messages, problems


def normalize_paths(obj, iid):
    """Real OpenCode task paths (shown to the teacher by OpenCode) -> /workspace and /tmp, as in the real harness."""
    pat = re.compile(r'(?:/[\w.-]+)*/gemma4_teacher_work/runs/[^/\s]+/' + re.escape(iid) + r'(\.tmp)?(?![\w-])')
    if isinstance(obj, str):
        return pat.sub(lambda m: '/tmp' if m.group(1) else '/workspace', obj)
    if isinstance(obj, list):
        return [normalize_paths(x, iid) for x in obj]
    if isinstance(obj, dict):
        return {k: normalize_paths(v, iid) for k, v in obj.items()}
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', help='run dir containing <model>/<instance>/result.json')
    ap.add_argument('--out', required=True)
    ap.add_argument('--include-unresolved', action='store_true')
    ap.add_argument('--include-flagged', action='store_true', help='keep memorization-flagged trajectories in the export')
    ap.add_argument('--scrub', action=argparse.BooleanOptionalAction, default=True,
                    help='sentence-level removal of upstream-recall text; keep only records still well-grounded (default on); '
                         'with scrub, memorization flags are checked after scrubbing')
    ap.add_argument('--max-calls', type=int, default=None)
    a = ap.parse_args()
    recs, drops = [], Counter()
    for rp in sorted(Path(a.runs).glob('*/*/result.json')):
        r = json.loads(rp.read_text())
        if not (r['resolved'] or a.include_unresolved):
            drops['unresolved'] += 1
            continue
        if r.get('builtin_tools_used'):
            drops['used_builtin_tool'] += 1
            continue
        if a.max_calls and r['tool_calls'] > a.max_calls:
            drops['too_many_calls'] += 1
            continue
        n = r['attempt']
        msgs, problems = events_to_messages(rp.parent / f'events{n}.jsonl', (rp.parent / 'prompt.txt').read_text())
        if problems:
            drops['has_' + '+'.join(sorted(problems))] += 1
            continue
        msgs = normalize_paths(msgs, r['instance_id'])
        if 'workspace.tmp' in json.dumps(msgs) or 'gemma4_teacher_work' in json.dumps(msgs):
            drops['path_artifact'] += 1  # teacher saw a path the real harness never shows
            continue
        stats = {}
        if a.scrub:
            stats = scrub_messages(msgs)
            stats['grounding_ok'] = grounding_ok(msgs)
            if stats['reasoning_turn_frac'] < 0.7:
                drops['scrub_reasoning_too_sparse'] += 1
                continue
            if not stats['grounding_ok']:
                drops['ungrounded_edit'] += 1
                continue
        flags = memorization_flags(msgs, r['instance_id'])
        if flags:
            drops['memorization_flagged'] += 1
            if not a.include_flagged:
                continue
        recs.append({**stats, 'memorization_flags': flags, 'instance_id': r['instance_id'], 'source_model': r['model'], 'resolved': r['resolved'],
                     'tool_calls': r['tool_calls'], 'reasoning_chars': r['reasoning_chars'], 'messages': msgs})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(json.dumps(x) for x in recs) + ('\n' if recs else ''))
    print(json.dumps({'written': len(recs), 'dropped': dict(drops)}))


if __name__ == '__main__':
    main()
