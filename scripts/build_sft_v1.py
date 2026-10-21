"""Build SFT dataset v1: own resolved Gemma 31B rollouts (thinking + tool calls as served) + SWE-smith (~40% tokens).

Output: data/sft/v1/{train.jsonl, manifest.json}. One JSONL row per <=8K-token window:
  text            rendered chat-template text (Gemma-4 template, enable_thinking=True, deployed tool declarations)
  train_spans     [[char_start, char_end), ...] character ranges that carry loss (everything else masked)
  messages        the window's messages (reasoning_content / tool_calls as rendered)
Training re-tokenises `text` with the 31B tokenizer using offset mappings, so no token ids are baked in here.

Mask policy: model turns only; tool responses masked; the model-turn header and the `<|channel>thought\n` opener of
continuation units (supplied by the generation prompt at serving time) masked; the `<|tool_response>` opener token after
a tool call is trained (it is the stop token the model must emit). Units whose tool call was rejected/malformed are masked.
"""
import argparse
import collections
import glob
import hashlib
import json
import random
import re
import sys
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from gemma_tools import deployed_declarations  # noqa: E402

TOOLS = deployed_declarations()
SCHEMA = {t['function']['name']: t['function']['parameters'] for t in TOOLS}
ROLL = ROOT / 'outputs/experiments/gemma-4-rollouts-dev-r1/rollouts_dev_r1'
TOOL_RESPONSE = re.compile(r'<\|tool_response>.*?<tool_response\|>', re.S)
MODEL_TURN = re.compile(r'<\|turn>model\n(.*?)(<turn\|>\n?|\Z)', re.S)
HEADER = '<|turn>model\n'
THOUGHT_OPEN = '<|channel>thought\n'


def load_tokenizer():
    snap = glob.glob('/scratch/mdra00001/cache/huggingface/hub/models--unsloth--gemma-4-E2B-it/snapshots/*')[0]
    return AutoTokenizer.from_pretrained(snap)


# ---------------------------------------------------------------- rendering + masks
def render(tok, messages):
    return tok.apply_chat_template(messages, tools=TOOLS, tokenize=False, enable_thinking=True)


def units_of(messages):
    """[(first_idx, end_idx)] groups: assistant + following tool msgs; others singleton."""
    out, i = [], 0
    while i < len(messages):
        j = i + 1
        if messages[i]['role'] == 'assistant':
            while j < len(messages) and messages[j]['role'] == 'tool':
                j += 1
        out.append((i, j))
        i = j
    return out


def train_spans(text, messages, masked_units):
    """Character spans with loss. `masked_units`: set of assistant-message indices (into `messages`) to mask."""
    assistants = [i for i, m in enumerate(messages) if m['role'] == 'assistant']
    # expected response-block count for each tool-calling assistant message
    spans, a_ptr, first_in_turn = [], 0, True
    for turn in MODEL_TURN.finditer(text):
        body0, body1 = turn.start(1), turn.end(1)
        turn_end = turn.end()
        pos, first_in_turn = body0, True
        body = text[body0:body1]
        blocks = [(body0 + m.start(), body0 + m.end()) for m in TOOL_RESPONSE.finditer(body)]
        # consume assistant messages of this turn in order
        b_ptr = 0
        while True:
            if a_ptr >= len(assistants):
                break
            idx = assistants[a_ptr]
            msg = messages[idx]
            n_resp = 0
            k = idx + 1
            while k < len(messages) and messages[k]['role'] == 'tool':
                n_resp += 1
                k += 1
            a_ptr += 1
            if msg.get('tool_calls'):
                assert b_ptr + n_resp <= len(blocks), 'response block count mismatch'
                first_blk = blocks[b_ptr]
                last_blk = blocks[b_ptr + n_resp - 1]
                seg_start, seg_end = pos, first_blk[0]
                keep_opener = (first_blk[0], first_blk[0] + len('<|tool_response>'))
                next_pos = last_blk[1]
                b_ptr += n_resp
            else:
                seg_start, seg_end = pos, turn_end
                keep_opener = None
                next_pos = turn_end
            if idx not in masked_units:
                s = seg_start
                if text.startswith(THOUGHT_OPEN, s) and not first_in_turn:
                    s += len(THOUGHT_OPEN)  # supplied by generation prompt after a tool response
                if s < seg_end:
                    spans.append([s, seg_end])
                if keep_opener:
                    spans.append(list(keep_opener))
            first_in_turn = False
            pos = next_pos
            if not msg.get('tool_calls') or pos >= body1:
                break
    assert a_ptr == len(assistants), (a_ptr, len(assistants))
    return spans


def tokens_in(tok, text):
    return len(tok(text, add_special_tokens=False)['input_ids'])


def window_trajectory(tok, messages, masked, window):
    """Pack exchange units into <=window-token renders. messages[0]=system, [1]=user task.
    Continuation windows carry system+task as masked context. Returns (windows, skipped_flag)."""
    units = units_of(messages)
    ctx = messages[:2]
    windows, start_u = [], 0
    while start_u < len(units):
        first = start_u == 0
        min_k = 3 if first else start_u + 1
        base = [] if first else ctx
        first_msg = units[start_u][0]
        best, k = None, min_k - 1
        while k < len(units):
            k += 1
            n = tokens_in(tok, render(tok, base + messages[first_msg:units[k - 1][1]]))
            if n > window:
                break
            best = k
        if best is None:
            return windows, True  # one exchange unit alone exceeds the window
        end_msg = units[best - 1][1]
        ms = base + messages[first_msg:end_msg]
        local = {g: len(base) + g - first_msg for g in range(first_msg, end_msg)}
        text = render(tok, ms)
        spans = train_spans(text, ms, {local[g] for g in masked if g in local})
        windows.append({'text': text, 'train_spans': spans, 'messages': ms, 'first_msg': first_msg, 'end_msg': end_msg})
        start_u = best
    return windows, False


def trainable_token_count(tok, text, spans):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    flags = span_flags(enc['offset_mapping'], spans, len(text))
    return len(enc['input_ids']), sum(flags)


def span_flags(offsets, spans, n_chars):
    mark = bytearray(n_chars)
    for s, e in spans:
        mark[s:e] = b'\x01' * (e - s)
    return [bool(a < b and all(mark[a:b])) for a, b in offsets]


# ---------------------------------------------------------------- own rollouts
def classify(obs_text):
    try:
        p = json.loads(obs_text)
    except Exception:
        return 'ok'
    if not isinstance(p, dict):
        return 'ok'
    if p.get('error'):
        text = str(p['error'])
    elif p.get('status') == 'error':
        text = str(p.get('error_message') or p.get('error_type') or '')
    else:
        return 'ok'
    if 'mandatory input parameters are not present' in text:
        return 'missing_argument'
    if 'No changes to apply' in text or 'old_string and new_string are identical' in text:
        return 'no_change'
    if 'FileEditError' in text:
        return 'edit_error'
    return 'tool_error_other'


def malformed(name, args):
    sch = SCHEMA.get(name)
    if sch is None:
        return True
    props, req = sch['properties'], sch.get('required', [])
    return any(k not in props for k in args) or any(r not in args for r in req)


def parse_trace(path):
    steps = json.loads(Path(path).read_text())['steps']
    msgs = [{'role': 'system', 'content': steps[0]['message']}, {'role': 'user', 'content': steps[1]['message']}]
    rejected_idx, n_calls, n_rej = set(), 0, 0
    pending_thought = None
    for s in steps[2:]:
        ev = s['extra'].get('event_type')
        if s['source'] == 'system' and ev == 'continuation_nudge':
            msgs.append({'role': 'user', 'content': s['message']})
            continue
        if s['source'] != 'agent':
            continue
        text = s.get('message') or ''
        calls = s.get('tool_calls') or []
        if calls:
            assert len(calls) == 1 and 'observation' in s
            c = calls[0]
            a = {'role': 'assistant', 'content': '', 'tool_calls': [
                {'type': 'function', 'function': {'name': c['function_name'], 'arguments': c['arguments']}}]}
            if text.strip():
                a['reasoning_content'] = text
            msgs.append(a)
            obs = s['observation']['content']
            msgs.append({'role': 'tool', 'content': obs if isinstance(obs, str) else json.dumps(obs)})
            n_calls += 1
            if classify(msgs[-1]['content']) in ('missing_argument', 'no_change', 'edit_error') or \
                    malformed(c['function_name'], c['arguments']):
                rejected_idx.add(len(msgs) - 2)
                n_rej += 1
        elif ev == 'thinking':
            pending_thought = text  # thought of the final answer step
        else:  # final / untyped
            a = {'role': 'assistant', 'content': text}
            if pending_thought and pending_thought.strip():
                a['reasoning_content'] = pending_thought
            pending_thought = None
            msgs.append(a)
    if pending_thought is not None:  # trace ended on a thought without answer
        msgs.append({'role': 'assistant', 'content': '', 'reasoning_content': pending_thought})
    return msgs, rejected_idx, n_calls, n_rej


def roundtrip_check(tok, trace_path, msgs):
    """Per-step prompt-token delta (logged by the live harness) vs rendered delta for the same prefix."""
    steps = json.loads(Path(trace_path).read_text())['steps']
    logged = [s['metrics']['prompt_tokens'] for s in steps if s['source'] == 'agent' and 'metrics' in s and s.get('tool_calls')]
    rend = []
    for i, m in enumerate(msgs):
        if m['role'] == 'assistant' and m.get('tool_calls'):
            ms = msgs[:i]
            text = tok.apply_chat_template(ms, tools=TOOLS, tokenize=False, add_generation_prompt=True, enable_thinking=True)
            rend.append(tokens_in(tok, text))
    n = min(len(logged), len(rend))
    if n < 3:
        return None
    # context compaction in the harness can reset prompt size; compare only non-negative consecutive deltas
    errs = []
    for k in range(1, n):
        dl, dr = logged[k] - logged[k - 1], rend[k] - rend[k - 1]
        if dl > 0:
            errs.append(dl - dr)
    return errs


def thought_verbatim_check(text, msgs):
    for m in msgs:
        r = m.get('reasoning_content')
        if r and r not in text:
            return False
        for c in m.get('tool_calls') or []:
            if '<|tool_call>call:' + c['function']['name'] + '{' not in text:
                return False
    return text.count('<|tool_call>') == sum(len(m.get('tool_calls') or []) for m in msgs)


def own_candidates(tok, max_rej=3):
    records = json.loads((ROLL / 'records.json').read_text())
    out, dropped = [], collections.Counter()
    for r in records:
        if r['infrastructure_error'] or not r['resolved']:
            dropped['unresolved_or_infra'] += 1
            continue
        d = ROLL / 'attempts' / f"{r['task_id']}__a{r['attempt']}"
        msgs, rej, n_calls, n_rej = parse_trace(d / 'trace_atif.json')
        if any(m['role'] == 'user' for m in msgs[2:]):
            dropped['mid_conversation_user_msg(continuation_nudge)'] += 1  # template drops earlier thoughts
            continue
        if n_rej > max_rej:
            dropped['rejected>3'] += 1
            continue
        patch = (d / 'patch.diff').read_text() if (d / 'patch.diff').exists() else ''
        out.append({'task_id': r['task_id'], 'attempt': r['attempt'], 'msgs': msgs, 'rej': rej, 'n_calls': n_calls,
                    'n_rej': n_rej, 'patch': hashlib.sha1(re.sub(r'\s+', '', patch).encode()).hexdigest(),
                    'dir': d})
    return out, dropped


def dedup(cands, per_task=2):
    by = collections.defaultdict(list)
    for c in cands:
        by[c['task_id']].append(c)
    kept, dropped = [], collections.Counter()
    for t, cs in by.items():
        cs.sort(key=lambda c: (c['n_rej'], c['n_calls'], sum(len(m.get('content', '') or '') for m in c['msgs'])))
        seen = set()
        n = 0
        for c in cs:
            if c['patch'] in seen:
                dropped['near_identical_patch'] += 1
                continue
            if n >= per_task:
                dropped['over_per_task_cap'] += 1
                continue
            seen.add(c['patch'])
            kept.append(c)
            n += 1
    return kept, dropped


# ---------------------------------------------------------------- SWE-smith
def swe_task_prompt(own_prompt, instance_id, text):
    m = re.search(r'<pr_description>\s*(.*?)\s*</pr_description>', text, re.S)
    statement = m.group(1) if m else text
    repo = instance_id.split('.')[0].replace('__', '/')
    head = own_prompt.split('Problem Statement:')[0].replace('fastapi/fastapi', repo)
    b0 = own_prompt.index('## Task Budget')
    b1 = own_prompt.index('## Workspace Layout')
    return f'{head}Problem Statement:\n{statement}\n\n{own_prompt[b0:b1].rstrip()}\n'


def norm_path(p):
    if not isinstance(p, str):
        return p
    return p.replace('/testbed/', '').replace('/workspace/', '').replace('/testbed', '.').replace('/workspace', '.')


def wrap_response(name, content, args):
    if name == 'run_command':
        return json.dumps({'status': 'ok', 'stdout': content, 'stderr': '', 'exit_code': 0})
    if name == 'read_file':
        return json.dumps({'status': 'ok', 'filepath': args.get('filepath'), 'content': content})
    if name == 'submit_patch':
        return json.dumps({'status': 'ok', 'patch_size': 0, 'files_changed': 1})
    return json.dumps({'status': 'ok', 'message': content})


BAD_EDIT = ('did not appear verbatim', 'No replacement was performed', 'Multiple occurrences', 'not found', 'Error', 'error:')


def swe_candidate(rec):
    ms = rec['messages']
    if ms[0]['role'] != 'user':
        return None
    roles = ''.join({'user': 'U', 'assistant': 'A', 'tool': 'T'}[m['role']] for m in ms)
    if not re.fullmatch(r'U(AT)+A?', roles):
        return None
    for m in ms:
        if m['role'] == 'assistant' and m is not ms[-1] and len(m.get('tool_calls') or []) != 1:
            return None
    last_call = [m for m in ms if m.get('tool_calls')][-1]['tool_calls'][0]['name']
    if last_call != 'submit_patch':
        return None
    bad = 0
    for i, m in enumerate(ms):
        if m['role'] == 'assistant' and m.get('tool_calls') and m['tool_calls'][0]['name'] in ('edit_file', 'write_file'):
            if any(b in ms[i + 1]['content'][:300] for b in BAD_EDIT):
                bad += 1
    if bad:
        return None
    return True


def swe_messages(rec, own_prompt):
    ms = rec['messages']
    out = [{'role': 'user', 'content': swe_task_prompt(own_prompt, rec['instance_id'], ms[0]['message'])}]
    last_args = None
    for m in ms[1:]:
        if m['role'] == 'assistant':
            a = {'role': 'assistant', 'content': ''}
            calls = m.get('tool_calls') or []
            if calls:
                c = calls[0]
                args = {k: (norm_path(v) if k in ('filepath', 'command') else v) for k, v in c['arguments'].items()}
                if c['name'] == 'run_command':
                    args['command'] = norm_path(args['command'])
                a['tool_calls'] = [{'type': 'function', 'function': {'name': c['name'], 'arguments': args}}]
                last = (c['name'], args)
                if (m.get('message') or '').strip():
                    a['reasoning_content'] = m['message']
            else:
                a['content'] = m.get('message') or ''
            out.append(a)
            last_args = last if calls else None
            if calls and m is ms[-1]:  # trajectory ends on submit_patch with no recorded response
                out.append({'role': 'tool', 'content': wrap_response(last[0], '', last[1])})
        else:
            out.append({'role': 'tool', 'content': wrap_response(last_args[0], m['content'], last_args[1])})
    return out


# ---------------------------------------------------------------- main
def teacher_messages(rec, own_prompt):
    """teacher/convert.py record -> chat messages + masked (rejected-call) indices. Parallel calls are serialised into
    single-call turns (as the deployed agent emits them); the turn's reasoning goes on its first call. The task
    budget block is replaced with the deployed one."""
    ms = rec['messages']
    user = ms[0]['message']
    b0, b1 = own_prompt.index('## Task Budget'), own_prompt.index('## Execution Environment Rules')
    t0, t1 = user.find('## Task Budget'), user.find('## Execution Environment Rules')
    if t0 >= 0 and t1 > t0:
        user = user[:t0] + own_prompt[b0:b1] + user[t1:]
    out, masked = [{'role': 'user', 'content': user}], set()
    i = 1
    while i < len(ms):
        m = ms[i]
        if m['role'] != 'assistant':
            return None, None  # orphan tool turn
        calls = m.get('tool_calls') or []
        results = []
        j = i + 1
        while j < len(ms) and ms[j]['role'] == 'tool':
            results.append(ms[j]['content'])
            j += 1
        if len(results) != len(calls):
            return None, None
        thought = (m.get('thinking') or '').strip()
        if not calls:
            a = {'role': 'assistant', 'content': m.get('message') or ''}
            if thought:
                a['reasoning_content'] = thought
            out.append(a)
        for k, (c, res) in enumerate(zip(calls, results)):
            a = {'role': 'assistant', 'content': '',
                 'tool_calls': [{'type': 'function', 'function': {'name': c['name'], 'arguments': c['arguments']}}]}
            if k == 0 and thought:
                a['reasoning_content'] = thought
            out.append(a)
            out.append({'role': 'tool', 'content': res})
            if classify(res) in ('missing_argument', 'no_change', 'edit_error') or malformed(c['name'], c['arguments']):
                masked.add(len(out) - 2)
        i = j
    return out, masked


def fill_teacher(tok, recs, system_prompt, own_prompt, window, max_tokens, max_masked=3):
    """Shortest first, one trajectory per task before any second sample, until max_tokens."""
    size = lambda r: len(json.dumps(r['messages']))  # noqa: E731
    first, seen = [], set()
    for r in sorted(recs, key=size):
        first.append((r['instance_id'] in seen, size(r), r))
        seen.add(r['instance_id'])
    rows, drops, toks = [], collections.Counter(), 0
    for _, _, r in sorted(first, key=lambda x: x[:2]):
        if toks >= max_tokens:
            drops['over_token_cap'] += 1
            continue
        msgs, masked = teacher_messages(r, own_prompt)
        if msgs is None:
            drops['bad_structure'] += 1
            continue
        if len(masked) > max_masked:
            drops['rejected>3'] += 1
            continue
        wins, over = window_trajectory(tok, [{'role': 'system', 'content': system_prompt}] + msgs,
                                       {g + 1 for g in masked}, window)
        if over or not wins:
            drops['unit_over_window'] += 1
            continue
        for wi, w in enumerate(wins):
            n, tt = trainable_token_count(tok, w['text'], w['train_spans'])
            rows.append({'id': f"deepseek_teacher:{r['instance_id']}:s{r.get('sample', 0)}:w{wi}", 'source': 'deepseek_teacher',
                         'task_id': r['instance_id'], 'window_index': wi, 'tokens': n, 'trainable_tokens': tt,
                         'text': w['text'], 'train_spans': w['train_spans'], 'messages': w['messages']})
            toks += n
    return rows, drops


def neutral_pool(path):
    """Load a neutral-format external trajectory file (SWE-smith / R2E-Gym style); [] if absent."""
    p = ROOT / path
    if not p.exists():
        return []
    rs = [json.loads(l) for l in open(p)]
    pool = [r for r in rs if swe_candidate(r)]
    pool.sort(key=lambda r: sum(len(m.get('message') or m.get('content') or '') for m in r['messages']))
    return pool


def fill_external(tok, pool, source, target, system_prompt, own_prompt, window):
    rows, toks, trn, used = [], 0, 0, 0
    seen = set()
    for r in pool:
        if toks >= target:
            break
        iid = r.get('instance_id') or r.get('traj_id')
        if iid in seen:
            continue
        msgs = [{'role': 'system', 'content': system_prompt}] + swe_messages(r, own_prompt)
        wins, over = window_trajectory(tok, msgs, set(), window)
        if over or not wins:
            continue
        seen.add(iid)
        used += 1
        for wi, w in enumerate(wins):
            n, tt = trainable_token_count(tok, w['text'], w['train_spans'])
            rows.append({'id': f"{source}:{r.get('traj_id', iid)}:w{wi}", 'source': source, 'task_id': iid,
                         'window_index': wi, 'tokens': n, 'trainable_tokens': tt, 'text': w['text'],
                         'train_spans': w['train_spans'], 'messages': w['messages']})
            toks += n
            trn += tt
    return rows, toks, trn, used


def write_set(name, rows, heldout, manifest_extra):
    for r in rows:  # hold-out safety on ids, task ids and text
        for h in heldout:
            assert h not in r['id'] and h != r['task_id'], h
    hits = [h for h in heldout if any(h in r['text'] for r in rows)]
    assert not hits, hits
    rows = list(rows)
    random.Random(1).shuffle(rows)
    out = ROOT / 'data/sft' / name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'train.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    shutil_copy = (ROOT / 'outputs/experiments/gemma-4-adapter-serving-check/adapter_serving_check/module_shapes.json')
    (out / 'module_shapes.json').write_text(shutil_copy.read_text())
    by = collections.defaultdict(lambda: {'windows': 0, 'tokens': 0, 'trainable_tokens': 0})
    for r in rows:
        b = by[r['source']]
        b['windows'] += 1
        b['tokens'] += r['tokens']
        b['trainable_tokens'] += r['trainable_tokens']
    tot = sum(b['tokens'] for b in by.values())
    sizes = sorted(r['tokens'] for r in rows)
    m = {'name': name, 'created': '2026-10-21', 'windows': len(rows), 'tokens_total': tot,
         'trainable_tokens_total': sum(b['trainable_tokens'] for b in by.values()),
         'per_source': {k: {**v, 'token_fraction': round(v['tokens'] / tot, 3)} for k, v in by.items()},
         'window_tokens': {'median': sizes[len(sizes) // 2], 'p90': sizes[int(len(sizes) * .9)], 'max': sizes[-1]},
         'heldout_check': {'n_heldout_ids': len(heldout), 'overlap_task_ids': 0, 'heldout_id_strings_in_text': 0},
         **manifest_extra}
    (out / 'manifest.json').write_text(json.dumps(m, indent=2) + '\n')
    print(json.dumps({k: m[k] for k in ('name', 'windows', 'tokens_total', 'per_source')}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--window', type=int, default=8192)
    ap.add_argument('--ext-frac', type=float, default=0.40, help='share of B tokens from SWE-smith + R2E-Gym combined')
    ap.add_argument('--roundtrip-n', type=int, default=12)
    ap.add_argument('--teacher-glob', default='research/analysis/trajectories/teacher_[!p]*.jsonl')
    ap.add_argument('--teacher-max-tokens', type=int, default=0, help='cap on teacher tokens in A (0 = own-rollout token count)')
    ap.add_argument('--r2e', default='data/sft/r2egym/filtered.jsonl')
    args = ap.parse_args()
    tok = load_tokenizer()
    panel = json.loads((ROOT / 'research/analysis/validated_panel.json').read_text())
    heldout = set(panel['split']['heldout_eval'])
    assert len(heldout) == 20

    cands, drop1 = own_candidates(tok)
    kept, drop2 = dedup(cands)
    assert not ({c['task_id'] for c in kept} & heldout), 'held-out task in own data'
    own_prompt = kept[0]['msgs'][1]['content']
    system_prompt = kept[0]['msgs'][0]['content']

    rt_errs, verbatim_fail = [], 0
    for c in kept[:args.roundtrip_n]:
        e = roundtrip_check(tok, c['dir'] / 'trace_atif.json', c['msgs'])
        if e:
            rt_errs += e
    for c in kept:
        if not thought_verbatim_check(render(tok, c['msgs']), c['msgs']):
            verbatim_fail += 1

    own_rows, skipped_over = [], 0
    for c in kept:
        wins, over = window_trajectory(tok, c['msgs'], c['rej'], args.window)
        skipped_over += int(over)
        for wi, w in enumerate(wins):
            n, tt = trainable_token_count(tok, w['text'], w['train_spans'])
            own_rows.append({'id': f"own:{c['task_id']}:a{c['attempt']}:w{wi}", 'source': 'own_gemma31b_rollout',
                             'task_id': c['task_id'], 'window_index': wi, 'tokens': n, 'trainable_tokens': tt,
                             'text': w['text'], 'train_spans': w['train_spans'], 'messages': w['messages']})

    # A: own + DeepSeek teacher (hook; none exported yet)
    teacher_files = sorted(glob.glob(str(ROOT / args.teacher_glob)))
    a_rows = list(own_rows)
    teacher_note = 'no teacher_*.jsonl exports found; A = own rollouts only (extend with --teacher-glob later)'
    if teacher_files:
        recs = []
        for f in teacher_files:
            sample = int(m.group(1)) if (m := re.search(r'_s(\d+)\.jsonl$', f)) else 0
            recs += [{**r, 'sample': sample} for r in (json.loads(l) for l in open(f)) if r.get('resolved')]
        assert not ({r['instance_id'] for r in recs} & heldout), 'held-out task in teacher data'
        own_tokens = sum(r['tokens'] for r in own_rows)
        cap = args.teacher_max_tokens or own_tokens  # default: teacher <= own tokens (keeps A trainable in one session)
        t_rows, t_drops = fill_teacher(tok, recs, system_prompt, own_prompt, args.window, cap)
        a_rows += t_rows
        teacher_note = (f'{len(t_rows)} teacher windows from {len({r["id"].rsplit(":", 1)[0] for r in t_rows})} '
                        f'trajectories ({len(teacher_files)} files); dropped {dict(t_drops)}')
    a_tokens = sum(r['tokens'] for r in a_rows)

    # B: A + SWE-smith + R2E-Gym at ext_frac of B tokens, split evenly (all to SWE-smith if R2E absent)
    ext_target = a_tokens * args.ext_frac / (1 - args.ext_frac)
    r2e_pool = neutral_pool(args.r2e)
    swe_pool = neutral_pool('data/sft/swe_smith/filtered.jsonl')
    swe_target = ext_target / 2 if r2e_pool else ext_target
    swe_rows, *_s = fill_external(tok, swe_pool, 'swe_smith', swe_target, system_prompt, own_prompt, args.window)
    r2e_rows, *_r = fill_external(tok, r2e_pool, 'r2egym', ext_target / 2, system_prompt, own_prompt, args.window) if r2e_pool else ([], 0, 0, 0)
    b_rows = a_rows + swe_rows + r2e_rows

    common = {
        'window_size': args.window,
        'tokenizer': 'unsloth/gemma-4-E2B-it (identical token count to the 31B tokenizer on all 253 windows, checked on Kaggle)',
        'chat_template': 'Gemma-4 jinja, enable_thinking=True, deployed 9-tool declarations (scripts/gemma_tools.py)',
        'own_trajectories_kept': len(kept), 'own_tasks': len({c['task_id'] for c in kept}),
        'dropped': {**dict(drop1), **dict(drop2), 'trajectories_with_unit_over_window': skipped_over},
        'masked_rejected_units': sum(len(c['rej']) for c in kept),
        'roundtrip': {'trajectories_checked': min(len(kept), args.roundtrip_n),
                      'prompt_token_delta_err_mean_abs': round(sum(abs(e) for e in rt_errs) / max(1, len(rt_errs)), 2),
                      'prompt_token_delta_err_max_abs': max([abs(e) for e in rt_errs] or [0]),
                      'thought_and_toolcall_verbatim_failures': verbatim_fail},
        'teacher': teacher_note,
        'r2egym': 'included' if r2e_pool else f'{args.r2e} not present yet: hook only; rerun to add (SWE-smith currently takes the full external share)',
        'swe_transforms': ['strict U(AT)+A shape, single call per turn, ends with submit_patch, no failed edit responses',
                           'assistant narration -> thought channel; /workspace,/testbed prefixes stripped; tool outputs wrapped in deployed JSON envelope',
                           'task prompt rebuilt in deployed format (workspace tree omitted); deployed system prompt injected'],
        'sources': {'own': 'outputs/experiments/gemma-4-rollouts-dev-r1 (resolved attempts only)',
                    'swe_smith': 'data/sft/swe_smith/filtered.jsonl (MIT)', 'r2egym': args.r2e,
                    'deepseek_teacher': args.teacher_glob},
        'assumptions': ['ATIF trace `message` on tool-calling steps is the served thought (include_thoughts=true), stored as reasoning_content.',
                        'Tool declarations reconstructed from harness docstrings; ~1.3% fewer prompt tokens than logged.'],
    }
    write_set('v1_A', a_rows, heldout, {**common, 'variant': 'A: no Claude-generated data (own + DeepSeek teacher when available)'})
    write_set('v1_B', b_rows, heldout, {**common, 'variant': 'B: A + SWE-smith + R2E-Gym (~40% of tokens)'})


if __name__ == '__main__':
    main()
