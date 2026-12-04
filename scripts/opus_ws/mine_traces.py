"""Scan all ATIF traces with real model tool calls: per-model edit_file failure rate and escape artifacts."""
import json, re, sys, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
rows = []
for p in list(ROOT.glob('outputs/**/trace_*.json')) + list(ROOT.glob('research/**/trace_*.json')):
    try:
        t = json.loads(p.read_text())
    except Exception:
        continue
    model = None; ed = edf = wf = esc_args = esc_edits = 0; nl_lit = 0
    for s in t.get('steps', []):
        for c in s.get('tool_calls') or []:
            model = model or (c.get('extra') or {}).get('model_version')
            a = c.get('arguments') or {}
            blob = ''.join(str(v) for v in a.values()) if isinstance(a, dict) else str(a)
            has_esc = '\\"' in blob
            esc_args += has_esc
            if c['function_name'] == 'edit_file':
                ed += 1; esc_edits += has_esc
                nl_lit += '\\n' in str(a.get('old_string', ''))
            wf += c['function_name'] == 'write_file'
        obs = json.dumps(s.get('observation') or {})
        edf += 'old_string not found' in obs
    if model:
        m = re.search(r'gemma-4-[\w-]+?(?=-it|/)', model)
        rows.append({'path': str(p.relative_to(ROOT)), 'model': m.group(0) if m else model, 'edits': ed, 'edit_fail': edf,
                     'write_file': wf, 'calls_with_escaped_quote': esc_args, 'edits_with_escaped_quote': esc_edits, 'edits_with_literal_nl': nl_lit})
agg = collections.defaultdict(collections.Counter)
for r in rows:
    a = agg[r['model']]; a['traces'] += 1
    for k in ('edits', 'edit_fail', 'write_file', 'calls_with_escaped_quote', 'edits_with_escaped_quote', 'edits_with_literal_nl'):
        a[k] += r[k]
    a['traces_with_escape'] += r['calls_with_escaped_quote'] > 0
for m, a in agg.items():
    print(m, dict(a))
(ROOT / 'outputs/opus_ws/trace_mining.json').write_text(json.dumps({'rows': rows, 'agg': agg}, indent=1))
