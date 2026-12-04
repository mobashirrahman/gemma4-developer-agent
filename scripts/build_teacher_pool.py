#!/usr/bin/env python3
"""Build a clean DeepSeek teacher SFT pool from raw teacher results.

The current `round1_teacher_*.jsonl` export contains host-path artifacts from
the teacher sandbox (`/workspace.tmp/gemma4_teacher_work/...`,
`/tmp/gemma4_teacher_work/...`) in assistant thinking and tool arguments.
Those are learned tokens, so they must not enter SFT.

This script:

  * scans every DeepSeek result under data/teacher_runs/
  * converts events to neutral messages
  * removes/replaces teacher host paths in assistant text and tool arguments
  * applies the existing memorization scrub
  * rejects trajectories that still contain learned host paths
  * checks grounding and memorization
  * deduplicates by (instance_id, sample) and content
  * windows the survivors with the deployed system prompt and 8K window
  * writes data/sft/teacher_pool/{train.jsonl,manifest.json,module_shapes.json}

Run with the training environment:

    .venv-train/bin/python scripts/build_teacher_pool.py
"""
import collections
import glob
import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from teacher.convert import (  # noqa: E402
    events_to_messages, grounding_ok, memorization_flags, scrub_messages,
)
import build_sft_v1 as b  # noqa: E402

MODEL = 'opencode/deepseek-v4.1-flash-free'
KIND_SAMPLE = re.compile(r'(r1|synth)_s(\d+)')
HOST_PATH = re.compile(r'(?:/workspace\.tmp|/tmp/gemma4_teacher_work)/[^\s\'"`;|&<>()]*')
LEARNED_PATH = re.compile(r'/workspace\.tmp|/tmp/gemma4_teacher_work|No such file or directory')
BAD_SENTENCE = re.compile(r'/workspace\.tmp|/tmp/gemma4_teacher_work|working directory is /tmp', re.I)


def infer_target(path):
    """Return (kind, sample) from a result path, or (None, None) for pilot/smoke."""
    for part in Path(path).parts:
        m = KIND_SAMPLE.fullmatch(part)
        if m:
            return m.group(1), int(m.group(2))
    return None, None


def scrub_text(text):
    if not text:
        return text
    kept = []
    for sentence in re.split(r'(?<=[.!?])\s+|\n+', text):
        if BAD_SENTENCE.search(sentence):
            continue
        sentence = HOST_PATH.sub('/workspace', sentence)
        if sentence.strip():
            kept.append(sentence.strip())
    return ' '.join(kept)


def scrub_obj(obj):
    if isinstance(obj, str):
        return HOST_PATH.sub('/workspace', obj)
    if isinstance(obj, list):
        return [scrub_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: scrub_obj(v) for k, v in obj.items()}
    return obj


def sanitize_messages(messages):
    """Remove teacher-host paths from tokens the model would be trained on."""
    for m in messages:
        if m.get('role') != 'assistant':
            continue
        if m.get('thinking'):
            m['thinking'] = scrub_text(m['thinking'])
        if m.get('message'):
            m['message'] = scrub_text(m['message'])
        if m.get('tool_calls'):
            m['tool_calls'] = scrub_obj(m['tool_calls'])
    return messages


def learned_artifacts(messages):
    """True if assistant text or tool arguments still contain a teacher host path."""
    parts = []
    for m in messages:
        if m.get('role') != 'assistant':
            continue
        parts.append(m.get('thinking') or '')
        parts.append(m.get('message') or '')
        parts.append(json.dumps(m.get('tool_calls') or []))
    return bool(LEARNED_PATH.search('\n'.join(parts)))


def main():
    tok = b.load_tokenizer()
    cands, _ = b.own_candidates(tok)
    kept_own, _ = b.dedup(cands)
    own_prompt = kept_own[0]['msgs'][1]['content']
    system_prompt = kept_own[0]['msgs'][0]['content']

    heldout = set(json.load(open(ROOT / 'research/analysis/validated_panel.json'))['split']['heldout_eval'])
    stats = collections.Counter()
    groups = collections.Counter()
    raw_clean = []  # (sort_key, instance_id, sample, messages, source_group, path)

    for path in sorted(glob.glob(str(ROOT / 'data/teacher_runs/**/result.json'), recursive=True)):
        try:
            rec = json.load(open(path))
        except Exception:
            stats['unreadable_result'] += 1
            continue
        if rec.get('model') != MODEL:
            continue
        kind, sample = infer_target(path)
        if kind is None:
            continue  # pilot / smoke / other model
        stats['results'] += 1
        source_group = Path(path).relative_to(ROOT / 'data/teacher_runs').parts[0]
        groups[source_group] += 1

        if not rec.get('resolved'):
            stats['unresolved'] += 1
            continue
        iid = rec.get('instance_id')
        if iid in heldout:
            stats['heldout_leak'] += 1
            continue
        events = Path(path).parent / f"events{rec.get('attempt', 0)}.jsonl"
        if not events.exists():
            stats['no_events'] += 1
            continue
        try:
            messages, _ = events_to_messages(events, '')
        except Exception:
            stats['convert_error'] += 1
            continue

        stats['raw_learned_path'] += learned_artifacts(messages)
        messages = sanitize_messages(messages)
        scrub_messages(messages)  # existing memorization/release-history scrub
        if learned_artifacts(messages):
            stats['post_path_artifacts'] += 1
            continue
        if not grounding_ok(messages):
            stats['grounding_fail'] += 1
            continue
        if memorization_flags(messages, iid):
            stats['memorization'] += 1
            continue

        # One clean trajectory per (task, sample). Prefer the richest trajectory
        # (most tool calls), tie-break by fewer serialized bytes.
        calls = sum(len(m.get('tool_calls') or []) for m in messages if m.get('role') == 'assistant')
        raw_clean.append(((-calls, len(json.dumps(messages)), path), iid, sample, messages, source_group, path))

    # Deduplicate exact copies and cap each (instance_id, sample) at one clean trajectory.
    raw_clean.sort(key=lambda x: x[0])
    chosen, seen = [], set()
    for _, iid, sample, messages, source_group, path in raw_clean:
        key = (iid, sample)
        content = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()
        if (key, content) in seen:
            stats['duplicate_content'] += 1
            continue
        if key in {k for k, _ in seen}:
            stats['duplicate_task_sample'] += 1
            continue
        seen.add((key, content))
        chosen.append((iid, sample, messages, source_group, path))

    rows = []
    token_by_repo = collections.Counter()
    windows_by_repo = collections.Counter()
    tasks = set()
    for iid, sample, messages, source_group, path in chosen:
        converted = b.teacher_messages({'messages': messages, 'instance_id': iid}, own_prompt)
        if converted is None:
            stats['bad_structure'] += 1
            continue
        messages2, masked = converted
        windows, over = b.window_trajectory(
            tok, [{'role': 'system', 'content': system_prompt}] + messages2,
            {g + 1 for g in masked}, 8192,
        )
        if over or not windows:
            stats['unit_over_window'] += 1
            continue
        stats['clean_trajectories'] += 1
        tasks.add(iid)
        repo = 'synth' if iid.startswith('synth_') else iid.split('_')[0]
        for wi, window in enumerate(windows):
            n, tt = b.trainable_token_count(tok, window['text'], window['train_spans'])
            rows.append({
                'id': f'deepseek_teacher:{iid}:s{sample}:w{wi}',
                'source': 'deepseek_teacher',
                'task_id': iid,
                'sample': sample,
                'source_group': source_group,
                'window_index': wi,
                'tokens': n,
                'trainable_tokens': tt,
                'text': window['text'],
                'train_spans': window['train_spans'],
                'messages': window['messages'],
            })
            token_by_repo[repo] += n
            windows_by_repo[repo] += 1

    # Held-out safety on IDs, task IDs and rendered text.
    for row in rows:
        for h in heldout:
            assert h not in row['id'] and h not in row['task_id'] and h not in row['text'], h

    out = ROOT / 'data/sft/teacher_pool'
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'train.jsonl', 'w') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    shapes = ROOT / 'data/sft/v1_A/module_shapes.json'
    (out / 'module_shapes.json').write_text(shapes.read_text())

    manifest = {
        'name': 'teacher_pool',
        'model': MODEL,
        'source': 'data/teacher_runs/**/result.json, converted from raw events',
        'window_size': 8192,
        'chat_template': 'Gemma-4 jinja, enable_thinking=True, deployed 9-tool declarations',
        'sanitization': {
            'removed_path_patterns': [
                '/workspace.tmp/gemma4_teacher_work/...',
                '/tmp/gemma4_teacher_work/...',
            ],
            'replacement': '/workspace',
            'dropped_sentences': 'assistant sentences that mention teacher host paths or "working directory is /tmp"',
            'note': 'Tool responses are masked by the SFT mask; assistant text and tool arguments are sanitized.',
        },
        'counts': {
            'raw_results': stats['results'],
            'unresolved': stats['unresolved'],
            'raw_learned_path': stats['raw_learned_path'],
            'post_path_artifacts': stats['post_path_artifacts'],
            'grounding_fail': stats['grounding_fail'],
            'memorization': stats['memorization'],
            'duplicate_content': stats['duplicate_content'],
            'duplicate_task_sample': stats['duplicate_task_sample'],
            'bad_structure': stats['bad_structure'],
            'unit_over_window': stats['unit_over_window'],
            'clean_trajectories': stats['clean_trajectories'],
            'unique_tasks': len(tasks),
            'windows': len(rows),
            'tokens': sum(r['tokens'] for r in rows),
            'trainable_tokens': sum(r['trainable_tokens'] for r in rows),
        },
        'by_repo': {
            repo: {'windows': windows_by_repo[repo], 'tokens': token_by_repo[repo]}
            for repo in sorted(token_by_repo)
        },
        'source_groups': dict(groups),
        'heldout_check': {'n_heldout_ids': len(heldout), 'overlap_task_ids': 0, 'heldout_id_strings_in_text': 0},
        'sha256': hashlib.sha256((out / 'train.jsonl').read_bytes()).hexdigest(),
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
