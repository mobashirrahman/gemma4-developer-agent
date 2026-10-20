"""Build windowed, masked SFT samples from converted trajectories (E2B tokenizer).

Takes a neutral-format trajectory JSONL (converter output or our own trace dataset),
packs it into token-budgeted windows and computes exact assistant-token masks.

Key template facts (verified empirically, not assumed):
- Windows must begin with a user message, otherwise the Gemma-4 template does not
  emit a proper `model` turn; continuation windows therefore repeat the most recent
  user message as masked context.
- Tool responses render INSIDE the preceding model turn as
  `<|tool_response>...<tool_response|>`; prefix rendering is not stable and native
  `{% generation %}` masks are unsupported. Masks are therefore computed from
  character spans (model-turn chunks minus nested tool-response spans) mapped to
  tokens via offset mappings; boundary-spanning tokens are masked conservatively.
- An assistant message and the tool responses that answer it are never split
  (exchange units).

Windows are message groups; assistant-and-response units are atomic, and windows
carry the last user message as context when they do not start with one. This is
dataset plumbing: no training happens here and no quality claim is made.
"""
import argparse
import glob
import json
from pathlib import Path
import re

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
TOOLS = [{'type': 'function', 'function': {'name': name, 'description': desc, 'parameters': params}}
         for name, desc, params in [
             ('run_command', 'Run a shell command in the workspace.', {'type': 'object', 'properties': {'command': {'type': 'string'}}, 'required': ['command']}),
             ('read_file', 'Read a bounded region of a file.', {'type': 'object', 'properties': {'filepath': {'type': 'string'}, 'start_line': {'type': 'integer'}, 'end_line': {'type': 'integer'}}, 'required': ['filepath']}),
             ('edit_file', 'Replace one unique text block in a file.', {'type': 'object', 'properties': {'filepath': {'type': 'string'}, 'old_string': {'type': 'string'}, 'new_string': {'type': 'string'}}, 'required': ['filepath', 'old_string', 'new_string']}),
             ('write_file', 'Create or overwrite a file.', {'type': 'object', 'properties': {'filepath': {'type': 'string'}, 'content': {'type': 'string'}}, 'required': ['filepath', 'content']}),
             ('get_status', 'Report remaining budget.', {'type': 'object', 'properties': {}}),
             ('submit_patch', 'Submit the current patch and end the session.', {'type': 'object', 'properties': {}}),
         ]]
MODEL_TURN = re.compile(r'<\|turn>model\n.*?(?:<turn\|>|\Z)', re.S)
TOOL_RESPONSE = re.compile(r'<\|tool_response>.*?<tool_response\|>', re.S)
ANY_TURN = re.compile(r'<\|turn>(?:user|model|system)\n.*?(?:<turn\|>|\Z)', re.S)


def hf_messages(record):
    out = []
    for m in record['messages']:
        role = m['role']
        if role == 'assistant':
            entry = {'role': 'assistant', 'content': m.get('message') or ''}
            if m.get('tool_calls'):
                entry['tool_calls'] = [{'type': 'function', 'function': {'name': c['name'],
                                                                        'arguments': json.dumps(c['arguments'])}}
                                       for c in m['tool_calls']]
            out.append(entry)
        elif role == 'tool':
            out.append({'role': 'tool', 'content': m.get('content', '')})
        elif role == 'system':
            out.append({'role': 'system', 'content': m.get('message', '')})
        else:
            out.append({'role': 'user', 'content': m.get('message', '')})
    return out


def unit_spans(messages):
    """Group each assistant message with the tool responses that answer it."""
    units, i = [], 0
    while i < len(messages):
        if messages[i]['role'] == 'assistant':
            j = i + 1
            while j < len(messages) and messages[j]['role'] == 'tool':
                j += 1
            units.append((i, j))
            i = j
        else:
            units.append((i, i + 1))
            i += 1
    return units


def mask_for_render(tokenizer, messages):
    """Return (tokens, trainable_flags, stats) for one rendered window."""
    rendered = tokenizer.apply_chat_template(messages, tools=TOOLS, tokenize=False)
    encoding = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoding['input_ids']
    offsets = encoding['offset_mapping']
    trainable_chars = bytearray(len(rendered))
    for chunk in MODEL_TURN.finditer(rendered):
        start, end = chunk.span()
        trainable_chars[start:end] = b'\x01' * (end - start)
    masked_chars = bytearray(len(rendered))
    for span in TOOL_RESPONSE.finditer(rendered):
        start, end = span.span()
        masked_chars[start:end] = b'\x01' * (end - start)
    flags = []
    for start, end in offsets:
        inside = end <= len(rendered) and start < end and all(trainable_chars[start:end]) and not any(masked_chars[start:end])
        flags.append(bool(inside))
    response_spans = [span.span() for span in TOOL_RESPONSE.finditer(rendered)]
    stats = {
        'model_turns': len(MODEL_TURN.findall(rendered)),
        'tool_responses': len(response_spans),
        'turns': len(ANY_TURN.findall(rendered)),
        'tokens': len(ids),
        'trainable_tokens': sum(flags),
        'tool_response_masked': sum(1 for (s, e), f in zip(offsets, flags)
                                    if not f and any(s >= rs and e <= re for rs, re in response_spans)),
    }
    return ids, flags, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='research/analysis/trajectories/swe_smith_converted_sample.jsonl')
    parser.add_argument('--limit', type=int, default=30)
    parser.add_argument('--window', type=int, default=8192)
    parser.add_argument('--out', default='research/analysis/trajectories/swe_smith_windows_sample.jsonl')
    parser.add_argument('--report', default='research/raw/sft_window_report.json')
    args = parser.parse_args()
    snapshot = glob.glob('/scratch/mdra00001/cache/huggingface/hub/models--unsloth--gemma-4-E2B-it/snapshots/*')[0]
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    records = [json.loads(line) for line in (ROOT / args.input).read_text().splitlines()][: args.limit]
    windows, report = [], {'windows': 0, 'trajectories': 0, 'tokens_total': 0, 'trainable_tokens_total': 0,
                           'window_sizes': [], 'mask_fractions': [], 'over_budget_windows': 0,
                           'tool_response_tokens_masked': 0, 'regex_mismatch_windows': 0,
                           'context_prepended_windows': 0, 'skipped': 0}
    for record in records:
        messages = hf_messages(record)
        if not messages:
            report['skipped'] += 1
            continue
        units = unit_spans(messages)
        start_u = 0
        window_index = 0
        while start_u < len(units):
            body_start = units[start_u][0]
            context = None
            if messages[body_start]['role'] != 'user':
                for k in range(body_start - 1, -1, -1):
                    if messages[k]['role'] == 'user':
                        context = messages[k]
                        break
            best_end, best_stats = None, None
            end_u = start_u + 1
            while end_u <= len(units):
                body_end = units[end_u - 1][1]
                render_msgs = ([context] if context else []) + messages[body_start:body_end]
                ids, flags, stats = mask_for_render(tokenizer, render_msgs)
                if stats['tokens'] <= args.window:
                    best_end, best_stats = end_u, stats
                    end_u += 1
                else:
                    break
            if best_end is None:
                body_end = units[start_u][1]
                render_msgs = ([context] if context else []) + messages[body_start:body_end]
                ids, flags, best_stats = mask_for_render(tokenizer, render_msgs)
                best_end = start_u + 1
            body_end = units[best_end - 1][1]
            stats = best_stats
            if stats['model_turns'] == 0:
                report['regex_mismatch_windows'] += 1
            if stats['tokens'] > args.window:
                report['over_budget_windows'] += 1
            if context:
                report['context_prepended_windows'] += 1
            if stats['trainable_tokens'] == 0:
                report['dropped_no_supervision'] = report.get('dropped_no_supervision', 0) + 1
                start_u = best_end
                continue
            window_messages = ([{'role': 'user', 'message': context['content'], 'context': True}]
                               if context else []) + record['messages'][body_start:body_end]
            windows.append({'record_id': record.get('instance_id') or record.get('task_id'),
                            'window_index': window_index,
                            'start_message': body_start, 'end_message': body_end,
                            'context_prepended': bool(context),
                            'tokens': stats['tokens'], 'trainable_tokens': stats['trainable_tokens'],
                            'messages': window_messages})
            report['window_sizes'].append(stats['tokens'])
            report['mask_fractions'].append(stats['trainable_tokens'] / max(1, stats['tokens']))
            report['tokens_total'] += stats['tokens']
            report['trainable_tokens_total'] += stats['trainable_tokens']
            report['tool_response_tokens_masked'] += stats['tool_response_masked']
            start_u = best_end
            window_index += 1
        report['trajectories'] += 1
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(json.dumps(w) for w in windows) + '\n')
    sizes = sorted(report['window_sizes'])
    report['windows'] = len(windows)
    report['window_size_median'] = sizes[len(sizes) // 2] if sizes else 0
    report['window_size_p90'] = sizes[min(len(sizes) - 1, int(len(sizes) * 0.9))] if sizes else 0
    report['mean_mask_fraction'] = round(sum(report['mask_fractions']) / max(1, len(report['mask_fractions'])), 3)
    del report['window_sizes'], report['mask_fractions']
    report['method'] = ('Exchange-unit packing with masked user context for continuation windows; '
                        'exact char-span masks (model turns minus nested tool responses) mapped via token offsets.')
    report['note'] = 'Sample windowing plumbing; no training.'
    (ROOT / args.report).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
