#!/usr/bin/env python3
"""Audit DeepSeek teacher mining completeness and SFT export coverage.

Reads the planned (task, sample) pairs and every teacher result.json under
data/teacher_runs/, then reports:

  * planned pairs that have any result
  * resolved pairs
  * unresolved pairs by failure cause
  * which resolved task IDs are present in the SFT export
  * which resolved task IDs are missing from the export
  * what the current v1_A SFT mixture actually used

Writes research/analysis/deepseek_teacher_audit_20261105.json.
"""
import collections
import glob
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'opencode/deepseek-v4.1-flash-free'
KIND_SAMPLE = re.compile(r'(r1|synth)_s(\d+)')


def load_planned():
    heldout = set(json.load(open(ROOT / 'research/analysis/validated_panel.json'))['split']['heldout_eval'])
    r1 = [r['instance_id'] for r in json.load(open(ROOT / 'data/teacher_envs/r1_tasks.json')) if r.get('valid')]
    synth = [json.loads(l)['instance_id'] for l in open(ROOT / 'data/synth/tasks.jsonl') if l.strip()]
    planned = {('r1', 0, i) for i in r1} | {('r1', 1, i) for i in r1} | {('synth', 0, i) for i in synth}
    assert not ({p[2] for p in planned} & heldout), 'held-out task in planned teacher pairs'
    return heldout, r1, synth, planned


def load_results():
    """Return {(kind, sample, instance_id): [result dicts]} for DeepSeek only."""
    results = collections.defaultdict(list)
    for path in glob.glob(str(ROOT / 'data/teacher_runs/**/result.json'), recursive=True):
        try:
            rec = json.load(open(path))
        except Exception:
            continue
        if rec.get('model') != MODEL:
            continue
        kind = sample = None
        for part in Path(path).parts:
            m = KIND_SAMPLE.fullmatch(part)
            if m:
                kind, sample = m.group(1), int(m.group(2))
                break
        if kind is None:
            continue  # pilot / smoke / other non-planned run
        results[(kind, sample, rec['instance_id'])].append(rec)
    return results


def outcome(recs):
    if any(r.get('resolved') for r in recs):
        return 'resolved'
    causes = [r.get('failure_cause') for r in recs if r.get('failure_cause')]
    if causes and all(c == 'throttled' for c in causes):
        return 'throttled'
    return 'failed:' + (causes[-1] if causes else 'unknown')


def main():
    heldout, r1, synth, planned = load_planned()
    results = load_results()
    present = set(results)
    outcomes = {k: outcome(results[k]) for k in present}
    resolved = {k for k, v in outcomes.items() if v == 'resolved'}

    exported = []
    for path in sorted(glob.glob(str(ROOT / 'research/analysis/trajectories/round1_teacher_*.jsonl'))):
        rows = [json.loads(l) for l in open(path) if l.strip()]
        exported.append({'file': str(Path(path).relative_to(ROOT)), 'rows': len(rows),
                         'unique_tasks': len({r['instance_id'] for r in rows})})
    exported_rows = sum(e['rows'] for e in exported)
    exported_tasks = set()
    quality = collections.Counter()
    for path in sorted(glob.glob(str(ROOT / 'research/analysis/trajectories/round1_teacher_*.jsonl'))):
        for line in open(path):
            if not line.strip():
                continue
            r = json.loads(line)
            exported_tasks.add(r['instance_id'])
            quality['resolved'] += bool(r.get('resolved'))
            quality['grounding_ok'] += bool(r.get('grounding_ok'))
            quality['memorization_flagged'] += bool(r.get('memorization_flags'))
            quality['source_deepseek'] += r.get('source_model') == MODEL

    missing_plan = sorted(planned - present)
    unexported_resolved_tasks = sorted({k[2] for k in resolved} - exported_tasks)
    unresolved_by_kind = {}
    for kind in ('r1', 'synth'):
        c = collections.Counter()
        for k in planned:
            if k[0] != kind or k in resolved:
                continue
            c[outcomes.get(k, 'no_result')] += 1
        unresolved_by_kind[kind] = dict(c)

    v1a = json.load(open(ROOT / 'data/sft/v1_A/manifest.json'))
    synth_report = json.load(open(ROOT / 'research/analysis/synth_report.json'))
    audit = {
        'checked_at_utc': '2026-11-05',
        'model': MODEL,
        'planned': {
            'total': len(planned), 'r1_tasks': len(r1), 'r1_samples': 2,
            'synth_tasks': len(synth), 'heldout_overlap': len({p[2] for p in planned} & heldout),
        },
        'results': {
            'pairs_with_any_result': len(present & planned),
            'missing_pairs': len(missing_plan),
            'missing_pair_sample': missing_plan[:20],
            'resolved_pairs': len(resolved & planned),
            'unresolved_pairs': len(planned - resolved),
            'unresolved_by_kind': unresolved_by_kind,
            'resolved_unique_tasks': len({k[2] for k in resolved}),
            'resolved_by_kind': {
                kind: {
                    'planned_pairs': sum(1 for k in planned if k[0] == kind),
                    'resolved_pairs': sum(1 for k in resolved if k[0] == kind),
                    'resolved_unique_tasks': len({k[2] for k in resolved if k[0] == kind}),
                } for kind in ('r1', 'synth')
            },
        },
        'export': {
            'files': exported,
            'rows': exported_rows,
            'unique_tasks': len(exported_tasks),
            'quality': dict(quality),
            'resolved_unique_tasks_not_exported': len(unexported_resolved_tasks),
            'unexported_sample': unexported_resolved_tasks[:20],
        },
        'v1_A': {
            'windows': v1a['windows'],
            'tokens_total': v1a['tokens_total'],
            'teacher_windows': v1a['per_source']['deepseek_teacher']['windows'],
            'teacher_tokens': v1a['per_source']['deepseek_teacher']['tokens'],
            'teacher_trajectories': v1a.get('teacher'),
            'dropped': v1a.get('dropped'),
        },
        'synth_build': {
            'tasks_file_rows': len(synth),
            'report_n_tasks': synth_report['n_tasks'],
            'difference': synth_report['n_tasks'] - len(synth),
        },
    }
    out = ROOT / 'research/analysis/deepseek_teacher_audit_20261105.json'
    out.write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
