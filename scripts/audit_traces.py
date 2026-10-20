"""Audit inference traces of completed paired screens for failure taxonomy and waste.

Reads local trace JSONs (adk-eval-core SessionTrace format) under outputs/experiments/<kernel>/
and reports per-call status classifications, malformed tool arguments, rejected-edit streaks,
first-successful-edit position and token totals. No model calls; CPU only.
"""
from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KERNELS = ['gemma-4-paired-edit-recovery']
EDIT_TOOLS = {'edit_file', 'write_file'}


def load_observation(step):
    obs = step.get('observation')
    if not isinstance(obs, dict):
        return None
    content = obs.get('content')
    if isinstance(content, str):
        try:
            return json.loads(content)
        except ValueError:
            return {'unparsed': content[:200]}
    return content if isinstance(content, dict) else None


def classify(payload):
    if payload is None:
        return 'no_observation'
    if isinstance(payload, dict):
        if payload.get('error'):
            text = str(payload.get('error'))
        elif payload.get('status') == 'error':
            text = str(payload.get('error_message') or payload.get('error_type') or '')
        else:
            return 'ok'
    else:
        text = str(payload)
    if 'mandatory input parameters are not present' in text:
        return 'missing_argument'
    if 'No changes to apply' in text or 'old_string and new_string are identical' in text:
        return 'no_change'
    if 'FileEditError' in text:
        return 'edit_error'
    if 'CommandError' in text:
        return 'command_error'
    return 'other_error'


def audit_trace(path):
    data = json.loads(path.read_text())
    steps = data['steps']
    calls = []
    for step in steps:
        payload = load_observation(step)
        for call in step.get('tool_calls') or []:
            calls.append({'step': step['step_id'], 'tool': call.get('function_name'),
                          'status': classify(payload)})
    # Streaks of consecutive rejected edit calls.
    streak, streaks = 0, []
    for call in calls:
        bad_edit = call['tool'] == 'edit_file' and call['status'] in {
            'missing_argument', 'no_change', 'edit_error'}
        if bad_edit:
            streak += 1
        elif streak:
            streaks.append(streak)
            streak = 0
    if streak:
        streaks.append(streak)
    first_ok_edit = next((i + 1 for i, c in enumerate(calls)
                          if c['tool'] in EDIT_TOOLS and c['status'] == 'ok'), None)
    metrics = data.get('final_metrics', {})
    return {
        'trace': str(path.relative_to(ROOT)),
        'steps': len(steps),
        'tool_calls': len(calls),
        'tools': dict(Counter(c['tool'] for c in calls)),
        'status_counts': dict(Counter(c['status'] for c in calls)),
        'rejected_edit_streaks': streaks,
        'longest_rejected_edit_streak': max(streaks) if streaks else 0,
        'first_successful_edit_call_index': first_ok_edit,
        'total_llm_calls': sum(s.get('llm_call_count') or 0 for s in steps),
        'total_tokens': metrics.get('total_tokens'),
        'prompt_tokens': metrics.get('total_prompt_tokens'),
        'completion_tokens': metrics.get('total_completion_tokens'),
    }


def main():
    records = []
    for kernel in DEFAULT_KERNELS:
        base = ROOT / 'outputs/experiments' / kernel
        for path in sorted(base.rglob('inference/*/traces/trace_*.json')):
            records.append(audit_trace(path))
    summary = {
        'kernels': DEFAULT_KERNELS,
        'traces': records,
        'totals': {
            'traces': len(records),
            'tool_calls': sum(r['tool_calls'] for r in records),
            'missing_argument': sum(r['status_counts'].get('missing_argument', 0) for r in records),
            'no_change': sum(r['status_counts'].get('no_change', 0) for r in records),
            'command_error': sum(r['status_counts'].get('command_error', 0) for r in records),
            'other_error': sum(r['status_counts'].get('other_error', 0) for r in records),
        },
        'note': 'Small diagnostic panel (4 runs, 2 tasks, 2 arms); counts are descriptive, not an effect estimate.',
    }
    out = ROOT / 'research/analysis/trace_audit.json'
    out.write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
