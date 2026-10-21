"""Convert R2E-Gym/R2EGym-SFT-Trajectories (split 'train') into our harness format, then filter.

Source: R2E-Gym/R2EGym-SFT-Trajectories, one 'train' split of 3,231 rows with a single column
`messages` (list of {role, content}). The HF card states no license, and the R2E-Gym paper
reportedly used Claude 3.5 Sonnet as the teacher (not on the card; unverified). Rows carry no
resolved flag, so the resolved check is not applied (records carry resolved=null).

Tool calls are inline text in assistant content:
    <function=NAME>\n  <parameter=KEY>VALUE</parameter>\n</function>
and each result comes back as the next user message, prefixed 'Execution output of [NAME]:'.

Mapping onto our agent's tool schema:
    execute_bash {cmd}                                -> run_command {command}
    file_editor view {path[, view_range]}             -> read_file {filepath[, start_line, end_line]}
    file_editor str_replace {path, old_str, new_str}  -> edit_file {filepath, old_string, new_string}
    file_editor create {path, file_text}              -> write_file {filepath, content}
    search {search_term[, path]}                      -> run_command {command: grep -rnF -- TERM PATH}
    finish {command: submit, result}                  -> submit_patch {}

Dropped with a recorded reason: file_editor insert/undo_edit, unparseable or unsupported calls,
calls with no result (truncated trajectories), and user turns that are not tool results (the
'You forgot to use a function call' nudges; the SWE-smith SFT builder would mis-place them).
Paths /testbed/x become repo-relative x; /testbed alone becomes '.'. Observations keep their
text but lose the 'Execution output of [...]:' header. Search observations keep the search tool's
own format, not grep output. A whole-file view with no view_range returns a condensed outline in the
teacher environment (not file text); those observations are kept and counted in the report
(fidelity_caveats_kept). The finish summary is not kept (submit_patch takes no arguments).
The system message is dropped (the deployed prompt is injected at training time).

Filter: the same rules as scripts/filter_swe_smith.py (allowed tools, edit_file old_string,
<= MAX_ASSISTANT_TURNS assistant turns), minus the resolved check.

Output: converted JSONL, filtered JSONL, and an aggregate-only conversion report. Sample pipeline
only: no training, and no claim that the converted data improves anything.
"""
from collections import Counter
from datetime import datetime, timezone
import argparse
import glob
import json
from pathlib import Path
import re
import shlex
import sys

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_swe_smith import text_of  # noqa: E402
from filter_swe_smith import ALLOWED_TOOLS, MAX_ASSISTANT_TURNS, edit_missing_old_string  # noqa: E402

DATASET = 'R2E-Gym/R2EGym-SFT-Trajectories'
LICENSE = {'spdx': None, 'stated_on_card': False,
           'source': f'https://huggingface.co/datasets/{DATASET} (README has no license field; '
                     'HF card_data.license is None). Treat as unlicensed until confirmed.'}
TEACHER_NOTE = 'Reportedly Claude 3.5 Sonnet per the R2E-Gym paper; not on the dataset card; unverified.'
NUDGE = 'You forgot to use a function call'
TESTBED = '/testbed'
CALL_RE = re.compile(r'<function=([^>\s]*)>(.*?)</function>', re.S)
PARAM_RE = re.compile(r'<parameter=([^>\s]+)>(.*?)</parameter>', re.S)
RESULT_RE = re.compile(r'Execution output of \[([A-Za-z_]+)\]:\n?')
CONDENSED_VIEW = 'Here is a condensed view'
TOOL_PARAMS = {'execute_bash': {'cmd'}, 'search': {'search_term', 'path'}, 'finish': {'command', 'result'}}
FILE_EDITOR_PARAMS = {
    'view': {'command', 'path', 'view_range', 'concise'},
    'str_replace': {'command', 'path', 'old_str', 'new_str'},
    'create': {'command', 'path', 'file_text'},
}


def repo_path(raw):
    path = raw.strip()
    if path in (TESTBED, TESTBED + '/'):
        return '.'
    return path.removeprefix(TESTBED + '/')


def rewrite_text(text):
    """Observations and conversation text: drop the /testbed/ prefix only."""
    return text.replace(TESTBED + '/', '')


def rewrite_command(command):
    """Shell commands run from the repo root: /testbed/x -> x, bare /testbed -> ."""
    return re.sub(r'/testbed\b', '.', re.sub(r'/testbed/(?=\S)', '', command))


def call(name, arguments, origin):
    return {'name': name, 'arguments': arguments, 'origin': origin}


def map_call(name, params):
    """Return (call, None) or (None, drop_reason) for one parsed R2E tool call."""
    if name in TOOL_PARAMS and set(params) - TOOL_PARAMS[name]:
        return None, f'{name}_unsupported_param'
    if name == 'execute_bash':
        command = params.get('cmd', '').strip()
        if not command:
            return None, 'execute_bash_without_cmd'
        return call('run_command', {'command': rewrite_command(command)}, name), None
    if name == 'search':
        term = params.get('search_term', '')
        if not term.strip():
            return None, 'search_without_term'
        target = repo_path(params.get('path') or '.')
        command = f'grep -rnF -- {shlex.quote(term)} {shlex.quote(target)}'
        return call('run_command', {'command': command}, name), None
    if name == 'finish':
        if params.get('command', '').strip() != 'submit':
            return None, 'finish_not_submit'
        return call('submit_patch', {}, name), None
    if name == 'file_editor':
        command = params.get('command', '').strip()
        if command in ('insert', 'undo_edit'):
            return None, f'file_editor_{command}'
        if command not in FILE_EDITOR_PARAMS:
            return None, 'file_editor_unknown_command'
        if set(params) - FILE_EDITOR_PARAMS[command]:
            return None, f'file_editor_{command}_unsupported_param'
        path = params.get('path', '').strip()
        if not path:
            return None, 'file_editor_without_path'
        filepath, origin = repo_path(path), f'file_editor:{command}'
        if command == 'view':
            if params.get('concise', 'False').strip() != 'False':
                return None, 'file_editor_view_concise'
            arguments = {'filepath': filepath}
            if 'view_range' in params:
                numbers = [int(x) for x in re.findall(r'-?\d+', params['view_range'])]
                if len(numbers) != 2:
                    return None, 'file_editor_bad_view_range'
                arguments['start_line'] = numbers[0]
                if numbers[1] != -1:  # -1 means "to end of file"; read_file has no such value
                    arguments['end_line'] = numbers[1]
            return call('read_file', arguments, origin), None
        if command == 'str_replace':
            if 'old_str' not in params or 'new_str' not in params:
                return None, 'file_editor_str_replace_missing_param'
            return call('edit_file', {'filepath': filepath, 'old_string': params['old_str'],
                                      'new_string': params['new_str']}, origin), None
        if 'file_text' not in params:
            return None, 'file_editor_create_missing_file_text'
        return call('write_file', {'filepath': filepath, 'content': params['file_text']}, origin), None
    return None, f'unknown_tool:{name or "<empty>"}'[:60]


def split_assistant(content):
    """Return (text_before_call, tool_name_or_None, params). Raises ValueError(reason) if unhandled."""
    matches = list(CALL_RE.finditer(content))
    if not matches:
        if '<function=' in content:
            raise ValueError('unparsed_call_block')
        return content.strip(), None, None
    if len(matches) > 1:
        raise ValueError('multiple_calls_per_turn')
    match = matches[0]
    if content[match.end():].strip():
        raise ValueError('text_after_call')
    params = dict(PARAM_RE.findall(match.group(2)))
    return content[:match.start()].strip(), match.group(1).strip(), params


def convert_row(index, messages):
    """Return (record, None) or (None, drop_reason)."""
    body = [m for m in messages if m.get('role') != 'system']
    events, pending = [], None  # pending: R2E tool name whose result is still expected
    for position, message in enumerate(body):
        role, content = message.get('role'), text_of(message.get('content'))
        is_last = position == len(body) - 1
        if role == 'user':
            if pending is None:
                if events:
                    return None, 'unexpected_user_turn'
                events.append({'role': 'user', 'message': rewrite_text(content)})
                continue
            match = RESULT_RE.match(content)
            if not match:
                return None, 'result_not_execution_output'
            if match.group(1) != pending:
                return None, 'result_tool_mismatch'
            events.append({'role': 'tool', 'content': rewrite_text(content[match.end():])})
            pending = None
        elif role == 'assistant':
            if pending is not None:
                return None, 'call_without_result'
            try:
                text, name, params = split_assistant(content)
            except ValueError as error:
                return None, str(error)
            if name is None:
                events.append({'role': 'assistant', 'message': rewrite_text(text)})
                continue
            if name == 'finish' and not is_last:
                return None, 'finish_not_last'
            mapped, reason = map_call(name, params)
            if mapped is None:
                return None, reason
            events.append({'role': 'assistant', 'message': rewrite_text(text), 'tool_calls': [mapped]})
            pending = None if name == 'finish' else name
        else:
            return None, 'unknown_role'
    if pending is not None:
        return None, 'trailing_call_without_result'
    return {'instance_id': f'r2egym-{index:05d}', 'traj_id': f'r2egym-{index:05d}',
            'resolved': None, 'source_model': None, 'messages': events}, None


def check(record):
    """Return (exclusive_reason_or_None, dict of per-check failure flags); same rules as filter_swe_smith."""
    calls = [c for m in record['messages'] for c in m.get('tool_calls', [])]
    turns = sum(1 for m in record['messages'] if m['role'] == 'assistant')
    failed = {
        'tool_outside_allowlist': any(c['name'] not in ALLOWED_TOOLS for c in calls),
        'edit_missing_old_string': edit_missing_old_string(calls),
        'too_many_assistant_turns': turns > MAX_ASSISTANT_TURNS,
    }
    for reason, bad in failed.items():
        if bad:
            return reason, failed
    return None, failed


def rel(path):
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--parquet', default='data/sft/r2egym/raw/data/train-*.parquet')
    parser.add_argument('--converted', default='data/sft/r2egym/converted.jsonl')
    parser.add_argument('--out', default='data/sft/r2egym/filtered.jsonl')
    parser.add_argument('--report', default='research/raw/r2egym_conversion_report.json')
    args = parser.parse_args()

    paths = sorted(glob.glob(str(ROOT / args.parquet)))
    if not paths:
        raise SystemExit(f'no parquet files match {args.parquet}')
    rows = []
    for path in paths:
        rows.extend(pq.read_table(path, columns=['messages']).to_pylist())

    converted, convert_reasons = [], Counter()
    tool_converted, origin_converted, diagnostics = Counter(), Counter(), Counter()
    for index, row in enumerate(rows):
        messages = row.get('messages') or []
        if any(NUDGE in text_of(m.get('content')) for m in messages if m.get('role') == 'user'):
            diagnostics['rows_with_nudge_user_turn'] += 1
        if not any('<function=finish>' in text_of(m.get('content')) for m in messages):
            diagnostics['rows_without_finish_call'] += 1
        record, reason = convert_row(index, messages)
        if record is None:
            convert_reasons[reason] += 1
            continue
        converted.append(record)
        for message in record['messages']:
            for c in message.get('tool_calls', []):
                tool_converted[c['name']] += 1
                origin_converted[c['origin']] += 1

    converted_path = ROOT / args.converted
    out = ROOT / args.out
    report_path = ROOT / args.report
    for path in (converted_path, out, report_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    converted_path.write_text('\n'.join(json.dumps(r) for r in converted) + '\n')

    kept, filter_reasons, check_failures = 0, Counter(), Counter()
    kept_tool, kept_origin, kept_turns = Counter(), Counter(), []
    fidelity = Counter()
    with out.open('w') as fout:
        for record in converted:
            reason, failed = check(record)
            for name, bad in failed.items():
                if bad:
                    check_failures[name] += 1
            if reason is not None:
                filter_reasons[reason] += 1
                continue
            kept += 1
            fout.write(json.dumps(record) + '\n')
            turns = 0
            condensed_row = False
            messages = record['messages']
            for position, message in enumerate(messages):
                if message['role'] == 'assistant':
                    turns += 1
                for c in message.get('tool_calls', []):
                    kept_tool[c['name']] += 1
                    kept_origin[c['origin']] += 1
                    result = messages[position + 1]['content'] if position + 1 < len(messages) else ''
                    if c['origin'] == 'file_editor:view' and result.startswith(CONDENSED_VIEW):
                        fidelity['read_file_condensed_outline_observations'] += 1
                        condensed_row = True
            fidelity['rows_with_condensed_outline'] += condensed_row
            kept_turns.append(turns)

    report = {
        'created_at': datetime.now(timezone.utc).isoformat(),
        'dataset': DATASET,
        'split': 'train',
        'source_files': [rel(Path(p)) for p in paths],
        'license': LICENSE,
        'teacher_note': TEACHER_NOTE,
        'rows_read': len(rows),
        'converted': len(converted),
        'kept': kept,
        'dropped': len(rows) - kept,
        'keep_rate': round(kept / max(1, len(rows)), 4),
        'drop_reasons': {'conversion': dict(convert_reasons), 'filter_exclusive': dict(filter_reasons)},
        'filter_failed_checks_overlapping': dict(check_failures),
        'criteria': {
            'allowed_tools': sorted(ALLOWED_TOOLS),
            'edit_file_old_string': 'must be a non-empty string',
            'max_assistant_turns': MAX_ASSISTANT_TURNS,
            'resolved': 'not applied: dataset has no resolved flag; rows assumed successful but unverified',
        },
        'tool_usage_converted': dict(tool_converted),
        'original_tool_usage_converted': dict(origin_converted),
        'tool_usage_kept': dict(kept_tool),
        'original_tool_usage_kept': dict(kept_origin),
        'kept_assistant_turns': {
            'min': min(kept_turns) if kept_turns else None,
            'max': max(kept_turns) if kept_turns else None,
            'mean': round(sum(kept_turns) / len(kept_turns), 1) if kept_turns else None,
        },
        'diagnostics': dict(diagnostics),
        'fidelity_caveats_kept': {
            **dict(fidelity),
            'search_calls_mapped_to_grep': kept_origin['search'],
            'note_search': 'observations keep the search tool format, not grep output',
            'note_condensed': 'whole-file view without view_range returns a condensed outline in the '
                              'teacher environment; read_file would return file text instead',
        },
        'note': 'Aggregate counts only; no trajectory content. Sample conversion pipeline; no training '
                'and no quality claim. Rows are assumed successful SFT data (no resolved flag). '
                'System message dropped; inject the deployed prompt at training time. Only /testbed/ '
                'path prefixes are stripped: bare /testbed in prose and observation headers remains. '
                'Search observations keep the search tool format although the call is grep -rnF.',
    }
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
