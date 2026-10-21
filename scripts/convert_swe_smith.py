"""Convert SWE-smith 'tool'-split trajectories into our harness format (sample pipeline).

Source: SWE-bench/SWE-smith-trajectories (split 'tool', MIT-licensed dataset). Their
records use OpenAI-style tool calls with tools `bash` and `str_replace_editor`; this
converter maps them onto our agent's tool schema:

    bash {command}                      -> run_command {command}
    str_replace_editor view {path}      -> read_file {filepath}
    str_replace_editor create {path, file_text} -> write_file {filepath, content}
    str_replace_editor str_replace {path, old_str, new_str} -> edit_file {filepath, old_string, new_string}

Unmappable calls (insert/undo_edit/unknown tools) drop the whole trajectory with a
recorded reason. Paths are rewritten /testbed -> /workspace. Observations keep their
text but lose the OBSERVATION marker. The system message is dropped (the training-time
system prompt is injected later).

Output: JSONL of converted trajectories + a conversion report. Sample pipeline only:
no training, and no claim that converted data improves anything.
"""
from collections import Counter
from datetime import datetime, timezone
import argparse
import glob
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DATASET = 'SWE-bench/SWE-smith-trajectories'


def fetch_rows(offset, length=100, split='tool'):
    url = (f'https://datasets-server.huggingface.co/rows?dataset={DATASET.replace("/", "%2F")}'
           f'&config=default&split={split}&offset={offset}&length={length}')
    with urllib.request.urlopen(url, timeout=120) as response:
        return json.loads(response.read().decode())


def read_parquet_rows(pattern, limit):
    """Yield up to `limit` rows from local parquet shards, shaped like datasets-server rows."""
    import pyarrow.parquet as pq
    paths = sorted(glob.glob(str(ROOT / pattern)))
    if not paths:
        raise SystemExit(f'no parquet files match {pattern}')
    columns = ['messages', 'instance_id', 'traj_id', 'resolved', 'model']
    seen = 0
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=columns):
            for row in batch.to_pylist():
                if seen >= limit:
                    return
                seen += 1
                yield row


def text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get('type') == 'text':
                parts.append(item.get('text', ''))
        return '\n'.join(parts)
    return ''


def rewrite(text):
    return text.replace('/testbed', '/workspace')


def map_call(name, raw_arguments):
    try:
        args = json.loads(raw_arguments) if isinstance(raw_arguments, str) else dict(raw_arguments)
    except ValueError:
        return None, 'bad_arguments_json'
    if name == 'bash':
        command = args.get('command')
        if not isinstance(command, str):
            return None, 'bash_without_command'
        return {'name': 'run_command', 'arguments': {'command': command}}, None
    if name == 'str_replace_editor':
        editor = args.get('command')
        path = rewrite(str(args.get('path', '')))
        if editor == 'view':
            return {'name': 'read_file', 'arguments': {'filepath': path}}, None
        if editor == 'create':
            return {'name': 'write_file', 'arguments': {'filepath': path, 'content': args.get('file_text', '')}}, None
        if editor == 'str_replace':
            return {'name': 'edit_file', 'arguments': {'filepath': path,
                                                       'old_string': args.get('old_str', ''),
                                                       'new_string': args.get('new_str', '')}}, None
        return None, f'editor_command:{editor}'
    if name == 'submit':
        return {'name': 'submit_patch', 'arguments': {}}, None
    return None, f'tool:{name}'


def convert_row(row):
    try:
        messages = json.loads(row['messages'])
    except ValueError:
        return None, 'messages_not_json'
    events, responses = [], {}
    total_calls = 0
    call_names = {}
    for message in messages:
        role = message.get('role')
        if role == 'system':
            continue
        if role == 'user':
            events.append({'role': 'user', 'message': rewrite(text_of(message.get('content')))})
        elif role == 'assistant':
            calls, call_ids = [], []
            for call in message.get('tool_calls') or []:
                function = call.get('function', {})
                mapped, reason = map_call(function.get('name'), function.get('arguments', '{}'))
                if mapped is None:
                    return None, reason
                calls.append(mapped)
                call_ids.append(call.get('id'))
                call_names[call.get('id')] = mapped['name']
                total_calls += 1
            event = {'role': 'assistant', 'message': message.get('content') or ''}
            if calls:
                event['tool_calls'] = calls
                event['_call_ids'] = call_ids
            events.append(event)
        elif role == 'tool':
            text = rewrite(text_of(message.get('content'))).removeprefix('OBSERVATION:\n')
            for call_id in message.get('tool_call_ids') or []:
                responses[call_id] = text
    output = []
    for event in events:
        event = dict(event)
        call_ids = event.pop('_call_ids', [])
        output.append(event)
        for call_id in call_ids:
            if call_id in responses:
                output.append({'role': 'tool', 'content': responses[call_id]})
            elif call_names.get(call_id) != 'submit_patch':
                return None, 'missing_tool_response'
    return {'instance_id': row.get('instance_id'), 'traj_id': row.get('traj_id'),
            'resolved': row.get('resolved'), 'source_model': row.get('model'),
            'messages': output}, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rows', type=int, default=50)
    parser.add_argument('--resolved-only', action='store_true')
    parser.add_argument('--parquet', default=None,
                        help='Read rows from local parquet instead of datasets-server. Path or glob, '
                             'relative to repo root, e.g. data/sft/swe_smith/raw/data/tool-*.parquet')
    parser.add_argument('--out', default='research/analysis/trajectories/swe_smith_converted_sample.jsonl')
    parser.add_argument('--report', default='research/raw/swe_smith_conversion_report.json')
    args = parser.parse_args()
    if args.parquet:
        rows = list(read_parquet_rows(args.parquet, args.rows))
    else:
        rows, offset = [], 0
        while len(rows) < args.rows:
            page = fetch_rows(offset, min(100, args.rows - len(rows)))
            batch = [x['row'] for x in page.get('rows', [])]
            rows.extend(batch)
            if len(batch) < 100:
                break
            offset += 100
    if args.resolved_only:
        rows = [r for r in rows if r.get('resolved')]
    converted, reasons = [], Counter()
    tool_usage = Counter()
    for row in rows:
        record, reason = convert_row(row)
        if record is None:
            reasons[reason] += 1
            continue
        for message in record['messages']:
            for call in message.get('tool_calls', []):
                tool_usage[call['name']] += 1
        converted.append(record)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(json.dumps(r) for r in converted) + '\n')
    report = {
        'created_at': datetime.now(timezone.utc).isoformat(),
        'dataset': DATASET, 'split': 'tool', 'source': args.parquet or 'datasets-server',
        'rows_fetched': len(rows),
        'converted': len(converted), 'dropped': sum(reasons.values()), 'drop_reasons': dict(reasons),
        'tool_usage': dict(tool_usage),
        'mean_messages_per_trajectory': round(sum(len(r['messages']) for r in converted) / max(1, len(converted)), 1),
        'resolved_share': round(sum(bool(r['resolved']) for r in converted) / max(1, len(converted)), 3),
        'note': 'Sample conversion pipeline only; no training, no quality claim. '
                'System message dropped; inject the deployed prompt at training time.',
    }
    (ROOT / args.report).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
