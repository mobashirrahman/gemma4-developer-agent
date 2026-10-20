"""Build training-ready trajectory records from completed experiment traces (CPU only).

Reads SessionTrace JSONs under outputs/experiments/, joins resolved status from the
experiment records, and emits a neutral message-format dataset:

  role=system / user        initial prompts from the run
  role=assistant            agent steps, keeping tool_calls with raw JSON arguments
  role=tool                 the step's observation payload (content or error JSON)

This is a data-plumbing artifact for future SFT; it does not select training masks,
does not render the serving chat template, and claims nothing about quality.
"""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'research/analysis/trajectories'


def resolved_lookup(kernel_dir):
    lookup = {}
    for records_path in kernel_dir.rglob('records.json'):
        for rec in json.loads(records_path.read_text()):
            if rec.get('kind') == 'inference':
                lookup[(rec.get('arm'), rec.get('task_id'))] = bool(rec.get('resolved'))
    return lookup


def observation_payload(step):
    obs = step.get('observation')
    if isinstance(obs, dict) and 'content' in obs:
        content = obs['content']
        return content if isinstance(content, str) else json.dumps(content)
    if obs is None:
        return None
    return json.dumps(obs)


def build_messages(trace):
    messages = []
    for step in trace['steps']:
        source = step.get('source')
        if source in ('system', 'user'):
            messages.append({'role': source, 'message': step.get('message', '')})
        elif source == 'agent':
            entry = {'role': 'assistant', 'message': step.get('message', '')}
            calls = step.get('tool_calls') or []
            if calls:
                entry['tool_calls'] = [{'name': c.get('function_name'),
                                        'arguments': c.get('arguments')} for c in calls]
            messages.append(entry)
            payload = observation_payload(step)
            if payload is not None:
                messages.append({'role': 'tool', 'content': payload})
    return messages


def main():
    records = []
    tool_counter = Counter()
    for kernel_dir in sorted((ROOT / 'outputs/experiments').iterdir()):
        if not kernel_dir.is_dir():
            continue
        lookup = resolved_lookup(kernel_dir)
        for trace_path in sorted(kernel_dir.rglob('inference/*/traces/trace_*.json')):
            trace = json.loads(trace_path.read_text())
            arm = trace_path.parent.parent.name
            task_id = trace_path.stem.removeprefix('trace_')
            messages = build_messages(trace)
            for m in messages:
                for c in m.get('tool_calls', []):
                    tool_counter[c['name']] += 1
            records.append({
                'kernel': kernel_dir.name, 'arm': arm, 'task_id': task_id,
                'resolved': lookup.get((arm, task_id)),
                'steps': len(trace.get('steps', [])),
                'total_tokens': trace.get('final_metrics', {}).get('total_tokens'),
                'messages': messages,
            })
    OUT.mkdir(parents=True, exist_ok=True)
    combined = OUT / 'dataset.jsonl'
    combined.write_text('\n'.join(json.dumps(r) for r in records) + '\n')
    resolved_records = [r for r in records if r['resolved']]
    summary = {
        'created_at': datetime.now(timezone.utc).isoformat(),
        'traces_total': len(records), 'traces_resolved': len(resolved_records),
        'tasks': sorted({r['task_id'] for r in resolved_records}),
        'tool_calls': dict(tool_counter),
        'tokens_total_resolved': sum(r['total_tokens'] or 0 for r in resolved_records),
        'note': 'Message-format plumbing only; masking and chat-template rendering happen at training time. '
                'Repository overlap across tasks is not deduplicated here.',
    }
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    print('dataset:', combined)


if __name__ == '__main__':
    main()
