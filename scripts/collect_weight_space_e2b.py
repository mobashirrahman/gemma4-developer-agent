"""Collect only this E2B job, preserve raw artifacts, and summarize without scoring missing runs."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from weight_space_e2b import write_json, trace_metrics, paired_summary

ROOT = Path(__file__).resolve().parents[1]


def compare_probes(a, b):
    rows = []
    for x, y in zip(a, b, strict=True):
        x, y = x['choices'][0], y['choices'][0]
        xt, yt = x['logprobs']['content'], y['logprobs']['content']
        xp = {t['token']: t['logprob'] for t in xt[0]['top_logprobs']} if xt else {}
        yp = {t['token']: t['logprob'] for t in yt[0]['top_logprobs']} if yt else {}
        common = set(xp) & set(yp)
        rows.append({'tokens_identical': [t['token'] for t in xt] == [t['token'] for t in yt],
            'first_top20_common': len(common),
            'first_top20_max_abs_logprob_difference': max(abs(xp[t] - yp[t]) for t in common) if common else None,
            'first_top20_sets_identical': set(xp) == set(yp)})
    return rows


def summarize(folder):
    summary = json.loads((folder / 'summary.json').read_text())
    records = json.loads((folder / 'records.json').read_text()) if (folder / 'records.json').exists() else []
    for row in records:
        if row['kind'] == 'inference':
            for p in (folder / 'inference' / row['arm']).rglob(f'trace_{row["task_id"]}.json'):
                row['metrics'] = trace_metrics(json.loads(p.read_text()))
    mask = json.loads((folder / 'fixed_task_mask.json').read_text()) if (folder / 'fixed_task_mask.json').exists() else []
    base = [r for r in records if r['kind'] == 'inference' and r['arm'] == 'unchanged']
    failure = json.loads((folder / 'failure.json').read_text()) if (folder / 'failure.json').exists() else None
    result = {'collected_at': datetime.now(timezone.utc).isoformat(), 'raw_path': str(folder),
        'stage_summary': summary, 'failure': failure, 'fixed_task_mask': mask,
        'baseline': {'attempted': len(base), 'resolved': sum(r.get('resolved') is True for r in base),
            'infrastructure_errors': sum(bool(r.get('infrastructure_error') or r.get('error')) for r in base),
            'resolution_rate': sum(r.get('resolved') is True for r in base) / len(base)
                if base and len(base) == len(mask) and not any(r.get('infrastructure_error') or r.get('error') for r in base) else None,
            'scope': 'Retrospective calibration panel, not held-out SWE resolution'},
        'primary_comparison': paired_summary(records, mask), 'records': records,
        'official_effective_module_operation_verified': False}
    probe = folder / 'transport_probes.json'
    if probe.exists():
        data = json.loads(probe.read_text())
        base_id = next(k for k in data if k.startswith('/kaggle/'))
        result['adapter_probes'] = {
            'zero_vs_base': compare_probes(data[base_id][0], data['zero'][0]),
            'transport_vs_base': compare_probes(data[base_id][0], data['transport'][0]),
            'base_after_switching': compare_probes(data[base_id][0], data[base_id][-1]),
            'zero_after_switching': compare_probes(data['zero'][0], data['zero'][-1]),
            'base_without_vs_with_lora': compare_probes(json.loads((folder / 'unchanged_probes.json').read_text()), data[base_id][0]),
            'scope': 'Synthetic transport only; full effective-operation audit still required for a candidate'}
    return result


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--version', type=int, required=True, help='Local collection label for the just-finished version')
    p.add_argument('--stage', choices=['calibration', 'development', 'heldout'], default='calibration')
    p.add_argument('--local', type=Path, help='Summarize already downloaded artifacts without API calls')
    args = p.parse_args()
    if args.local:
        folder = args.local
    else:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi(); api.authenticate()
        slug = 'mdmobashirrahman/gemma-4-weight-space-e2b' + ('' if args.stage == 'calibration' else '-' + args.stage)
        status = api.kernels_status(slug).to_dict()
        print(status)
        if status['status'] not in ('COMPLETE', 'ERROR', 'CANCELLED'):
            return
        dest = ROOT / f'outputs/weight_space_e2b/{args.stage}_v{args.version}'
        api.kernels_output(slug, path=str(dest), quiet=True)
        folder = dest / 'weight_space_e2b'
    result = summarize(folder)
    write_json(ROOT / f'research/weight_space_e2b/{args.stage}_v{args.version}_results.json', result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('records', 'failure')}, indent=2))


if __name__ == '__main__':
    main()
