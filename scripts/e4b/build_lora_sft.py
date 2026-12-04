"""Self-distillation SFT data for the E4B LoRA track (docs/e4b_lora_plan_20261128.md, section 3).

Sources: E4B's own resolved runs in outputs/e4b/runs/{base3,wp3r1} (ATIF traces), each rendered with its own system
prompt and its arm's tools (Gemma 4 template, enable_thinking=True). Loss on model turns only; failed heredoc edits,
rejected calls and exact repeats of the previous call are masked.

Cross-fit by repository so local eval stays out-of-repo:
  fA  = requests + rich      (eval on fastapi + httpx)
  fB  = requests + fastapi   (eval on rich)
  all = everything           (the shipped adapter)
  fA_mix = fA + teacher windows (DeepSeek pool, no fastapi, no valid-set task)

  .venv/bin/python scripts/e4b/build_lora_sft.py --out data/sft/e4b_self [--probe 8]
"""
from __future__ import annotations

import argparse, collections, hashlib, json, random, re, statistics, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_sft_v1 as b  # noqa: E402
from gemma_tools import deployed_declarations  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

RUNS = ['base3', 'wp3r1']
TOKENIZER = ROOT / 'models/opus_ws/e4b_qat_v2'
SHELL = {'testloop_shell', 'shell_edit', 'tls_lines', 'tls_diag'}
DROP_ARMS = {'review_pass'}  # two agents
EDIT_FAIL = ('AssertionError', 'NOT EDITED')
DECL = {t['function']['name']: t for t in deployed_declarations()}


def arm_dir(arm: str) -> Path:
    return ROOT / ('agents/budget_fit_e4b' if arm == 'base' else f'agents/e4b_{arm}')


def arm_tools(arm: str) -> list[dict]:
    y = (arm_dir(arm) / 'agent.yaml').read_text()
    names = re.findall(r'^\s*-\s*(\w+)\s*$', y.split('tools:', 1)[1].split('\n\n')[0], re.M)
    assert names and all(n in DECL for n in names), (arm, names)
    return [DECL[n] for n in names]


def repo_of(task_id: str) -> str:
    return task_id.rsplit('_', 1)[0]


def extra_masks(msgs: list[dict]) -> set[int]:
    """Failed heredoc/python edits and exact repeats of the previous call."""
    out, prev = set(), None
    for i, m in enumerate(msgs):
        if m['role'] != 'assistant' or not m.get('tool_calls'):
            continue
        f = m['tool_calls'][0]['function']
        key = (f['name'], json.dumps(f['arguments'], sort_keys=True))
        res = msgs[i + 1]['content'] if i + 1 < len(msgs) and msgs[i + 1]['role'] == 'tool' else ''
        cmd = f['arguments'].get('command', '') if isinstance(f['arguments'], dict) else ''
        is_edit = f['name'] == 'run_command' and ('write_text' in cmd or 'PYEOF' in cmd)
        if is_edit and any(e in res for e in EDIT_FAIL):
            out.add(i)
        if key == prev:
            out.add(i)
        prev = key
    return out


def roundtrip(tok, steps, msgs, tools, encode_twice=False):
    """(first-step absolute error, [per-step delta errors]) between rendered prompts and logged prompt_tokens."""
    logged = [s['metrics']['prompt_tokens'] for s in steps
              if s['source'] == 'agent' and 'metrics' in s and s.get('tool_calls')]
    ms = [dict(m, content=json.dumps(m['content'])) if encode_twice and m['role'] == 'tool' else m for m in msgs]
    rend = []
    for i, m in enumerate(ms):
        if m['role'] == 'assistant' and m.get('tool_calls'):
            text = tok.apply_chat_template(ms[:i], tools=tools, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=True)
            rend.append(b.tokens_in(tok, text))
    n = min(len(logged), len(rend))
    if n < 2:
        return None, []
    errs = [(logged[k] - logged[k - 1]) - (rend[k] - rend[k - 1]) for k in range(1, n) if logged[k] > logged[k - 1]]
    return logged[0] - rend[0], errs


def candidates(tok, probe=0):
    out, drops = [], collections.Counter()
    rt_abs, rt_err, rt_err2 = [], [], []
    for run in RUNS:
        for line in open(ROOT / f'outputs/e4b/runs/{run}/records.jsonl'):
            r = json.loads(line)
            if r.get('kind') != 'inference' or not r.get('resolved'):
                continue
            if r['arm'] in DROP_ARMS:
                drops['drop_arm'] += 1; continue
            if r.get('end') != 'submit' or not r.get('patch_chars') or (r.get('duration_seconds') or 999) > 300:
                drops['end/patch/duration'] += 1; continue
            base = ROOT / f"outputs/e4b/runs/{run}/inference/{r['arm']}/d{r['draw']}/{r['task_id']}"
            tp = base.with_suffix('.trace.json')
            if not tp.exists():
                drops['no_trace'] += 1; continue
            d = json.loads(tp.read_text())
            if not isinstance(d, dict) or not d.get('steps') or d['steps'][0]['source'] != 'system':
                drops['bad_trace'] += 1; continue
            try:
                msgs, rej, n_calls, n_rej = b.parse_trace(tp)
            except Exception as e:  # noqa: BLE001
                drops[f'parse:{type(e).__name__}'] += 1; continue
            if any(m['role'] == 'user' for m in msgs[2:]):
                drops['continuation_nudge'] += 1; continue
            if msgs[-1]['role'] == 'assistant' and not msgs[-1].get('tool_calls') and not msgs[-1]['content'].strip():
                msgs = msgs[:-1]  # trailing thought-only turn: the template does not render it
            if any(m['role'] == 'assistant' and not m.get('tool_calls') for m in msgs[:-1]):
                drops['mid_text_turn'] += 1; continue  # template renders these inconsistently
            tools = arm_tools(r['arm'])
            mask = set(rej) | extra_masks(msgs)
            a0, errs = roundtrip(tok, d['steps'], msgs, tools)
            if probe and len(rt_err2) < probe * 20:
                rt_err2 += roundtrip(tok, d['steps'], msgs, tools, encode_twice=True)[1]
            if a0 is None:
                drops['too_short'] += 1; continue
            ok = sum(abs(e) <= 3 for e in errs) / max(1, len(errs))
            rt_abs.append(a0); rt_err += errs
            if ok < 0.9:
                drops['roundtrip<90%'] += 1; continue
            pp = base.with_suffix('.patch')
            patch = pp.read_text() if pp.exists() else str(r['patch_chars'])
            out.append({'run': run, 'arm': r['arm'], 'draw': r['draw'], 'task_id': r['task_id'],
                        'repo': repo_of(r['task_id']), 'msgs': msgs, 'mask': mask, 'tools': tools,
                        'n_calls': n_calls, 'n_masked': len(mask), 'edit_failures': r.get('edit_failures') or 0,
                        'patch': hashlib.sha1(re.sub(r'\s+', '', patch).encode()).hexdigest()})
            if probe and len(out) >= probe:
                break
    within = sum(abs(e) <= 3 for e in rt_err) / max(1, len(rt_err))
    rt = {'steps': len(rt_err), 'delta_within_3': round(within, 4),
          'delta_mean_abs': round(sum(map(abs, rt_err)) / max(1, len(rt_err)), 2),
          'first_step_abs_err_median': statistics.median(rt_abs) if rt_abs else None,
          'first_step_abs_err_range': [min(rt_abs), max(rt_abs)] if rt_abs else None}
    if rt_err2:
        rt['double_encoded_delta_within_3'] = round(sum(abs(e) <= 3 for e in rt_err2) / len(rt_err2), 4)
    return out, drops, rt


def select(cands, per_task):
    by = collections.defaultdict(list)
    for c in cands:
        by[c['task_id']].append(c)
    kept = []
    for t, cs in by.items():
        cs.sort(key=lambda c: (c['arm'] not in SHELL, c['n_masked'] > 0, c['n_calls'], c['run'], c['arm'], c['draw']))
        seen_patch, n = collections.Counter(), 0
        for c in cs:  # distinct patches first, then allow repeats up to the cap
            if seen_patch[c['patch']] == 0 and n < per_task:
                kept.append(c); seen_patch[c['patch']] += 1; n += 1
        for c in cs:
            if n >= per_task:
                break
            if c not in kept:
                kept.append(c); n += 1
    return kept


def windows_for(tok, c, window):
    b.TOOLS = c['tools']  # build_sft_v1.render reads this module global
    wins, over = b.window_trajectory(tok, c['msgs'], c['mask'], window)
    rows = []
    for wi, w in enumerate(wins):
        n, tt = b.trainable_token_count(tok, w['text'], w['train_spans'])
        if tt == 0:
            continue
        rows.append({'id': f"e4b_self:{c['run']}:{c['arm']}:d{c['draw']}:{c['task_id']}:w{wi}", 'source': 'e4b_self',
                     'task_id': c['task_id'], 'repo': c['repo'], 'arm': c['arm'], 'window_index': wi,
                     'tokens': n, 'trainable_tokens': tt, 'text': w['text'], 'train_spans': w['train_spans']})
    return rows, over


def val_tasks(tasks, k=2):
    return set(sorted(tasks, key=lambda t: hashlib.sha1(t.encode()).hexdigest())[:k])


def write(out: Path, name, rows, forbid_repos=()):
    for r in rows:
        assert r['repo'] not in forbid_repos, (name, r['id'])
        for fr in forbid_repos:
            assert f'{fr}_' not in r['task_id'], (name, r['id'])
    if 'fastapi' in forbid_repos:
        hits = [r['id'] for r in rows if 'fastapi/fastapi' in r['text']]
        assert not hits, (name, hits[:3])
    if 'rich' in forbid_repos:
        hits = [r['id'] for r in rows if 'Textualize/rich' in r['text']]
        assert not hits, (name, hits[:3])
    rows = sorted(rows, key=lambda r: r['id'])
    random.Random(1).shuffle(rows)
    p = out / f'{name}.jsonl'
    p.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    tr = [r for r in rows if r['split'] == 'train']
    return {'windows': len(rows), 'train_windows': len(tr), 'validation_windows': len(rows) - len(tr),
            'tokens': sum(r['tokens'] for r in rows), 'trainable_tokens': sum(r['trainable_tokens'] for r in tr),
            'tasks': len({r['task_id'] for r in rows}),
            'validation_tasks': sorted({r['task_id'] for r in rows if r['split'] == 'validation'}),
            'per_repo': dict(collections.Counter(r['repo'] for r in rows)),
            'per_source': dict(collections.Counter(r['source'] for r in rows)),
            'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data/sft/e4b_self')
    ap.add_argument('--window', type=int, default=8192)
    ap.add_argument('--per-task', type=int, default=6)
    ap.add_argument('--teacher-windows', type=int, default=120)
    ap.add_argument('--probe', type=int, default=0, help='only check round-trip on N traces, write nothing')
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    assert tok.chat_template and '<|channel>' in tok.chat_template
    cands, drops, rt = candidates(tok, a.probe)
    print('roundtrip', json.dumps(rt), '\ncandidates', len(cands), 'drops', dict(drops), flush=True)
    if a.probe:
        return
    assert rt['delta_within_3'] >= 0.95, rt
    kept = select(cands, a.per_task)
    rows, over = [], 0
    for c in kept:
        rs, o = windows_for(tok, c, a.window)
        rows += rs; over += int(o)
    valid = set(json.loads((ROOT / 'outputs/e4b/valid_tasks.json').read_text()))
    folds = {'fA': {'fastapi', 'httpx'}, 'fB': {'rich'}, 'all': set()}
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    man = {'created_utc': __import__('datetime').datetime.utcnow().isoformat(timespec='seconds'),
           'tokenizer': str(TOKENIZER.relative_to(ROOT)), 'window': a.window, 'per_task_cap': a.per_task,
           'roundtrip': rt, 'drops': dict(drops), 'candidates': len(cands), 'kept_traces': len(kept),
           'traces_with_unit_over_window': over,
           'kept_per_arm': dict(collections.Counter(c['arm'] for c in kept)),
           'kept_per_repo': dict(collections.Counter(c['repo'] for c in kept)),
           'masked_calls': sum(c['n_masked'] for c in kept), 'files': {}}
    fold_rows = {}
    for name, forbid in folds.items():
        rs = [dict(r) for r in rows if r['repo'] not in forbid]
        vt = val_tasks({r['task_id'] for r in rs})
        for r in rs:
            r['split'] = 'validation' if r['task_id'] in vt else 'train'
        fold_rows[name] = rs
        man['files'][name] = write(out, name, rs, tuple(forbid))
    # teacher mix: fA + DeepSeek windows, no fastapi and no local valid-set task
    teach = [json.loads(l) for l in open(ROOT / 'data/sft/teacher_pool/train.jsonl')]
    teach = [t for t in teach if repo_of(t['task_id']) not in ('fastapi', 'httpx') and t['task_id'] not in valid
             and 'fastapi' not in t['task_id'] and 'httpx' not in t['task_id'] and 'fastapi/fastapi' not in t['text']]
    teach.sort(key=lambda t: (repo_of(t['task_id']) == 'rich', hashlib.sha1(t['id'].encode()).hexdigest()))
    mix = [dict(r) for r in fold_rows['fA']]
    for t in teach[:a.teacher_windows]:
        spans = t['train_spans'] if isinstance(t['train_spans'], list) else json.loads(t['train_spans'])
        mix.append({'id': t['id'], 'source': 'deepseek_teacher', 'task_id': t['task_id'], 'repo': repo_of(t['task_id']),
                    'arm': 'teacher', 'window_index': t.get('window_index', 0), 'tokens': t['tokens'],
                    'trainable_tokens': t['trainable_tokens'], 'text': t['text'], 'train_spans': spans, 'split': 'train'})
    man['files']['fA_mix'] = write(out, 'fA_mix', mix, ('fastapi', 'httpx'))
    (out / 'manifest.json').write_text(json.dumps(man, indent=1) + '\n')
    print(json.dumps({k: v for k, v in man.items() if k != 'files'}, indent=1))
    for k, v in man['files'].items():
        print(k, {x: y for x, y in v.items() if x != 'validation_tasks'})


if __name__ == '__main__':
    main()
