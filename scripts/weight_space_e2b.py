"""Small, gradient-free E2B inspection, rank-one export and paired analysis utilities.

No checkpoint is modified. A candidate must supply an observed mechanism, direction
and mask; this module deliberately does not search for an edit.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def inspect_checkpoint(folder):
    """Read the header and small shape tensors, never materialize the whole model."""
    from safetensors import safe_open
    folder = Path(folder)
    result = {'path': str(folder), 'config': json.loads((folder / 'config.json').read_text()),
              'files': {}, 'tensors': {}, 'linear_shapes': {}}
    for file in sorted(folder.iterdir()):
        if file.is_file() and (file.suffix in ('.json', '.jinja', '.safetensors', '.model')):
            result['files'][file.name] = {'bytes': file.stat().st_size, 'sha256': sha256(file)}
    for file in sorted(folder.glob('*.safetensors')):
        with safe_open(file, framework='pt', device='cpu') as src:
            for key in src.keys():
                view = src.get_slice(key)
                result['tensors'][key] = {'shape': view.get_shape(), 'dtype': view.get_dtype(), 'file': file.name}
                if key.endswith('.weight_shape'):
                    result['linear_shapes'][key.removesuffix('.weight_shape')] = src.get_tensor(key).tolist()
                elif key.endswith('.weight') and re.search(r'\.(down_proj|o_proj)\.weight$', key):
                    result['linear_shapes'][key.removesuffix('.weight')] = view.get_shape()
    return result


def read_qat_linear(folder, module):
    """Decode only one symmetric CT pack-quantized W4A16 matrix on CPU.

    CT stores eight offset-binary 4-bit values per int32 (little nibble order).
    Reject other schemes instead of silently approximating a different base.
    """
    import torch
    from safetensors import safe_open
    folder = Path(folder)
    cfg = json.loads((folder / 'config.json').read_text())['quantization_config']
    assert cfg['format'] == 'pack-quantized', cfg['format']
    groups = cfg['config_groups']
    assert len(groups) == 1, 'Resolve target-specific quantization before decoding'
    q = next(iter(groups.values()))['weights']
    assert q['num_bits'] == 4 and q['symmetric'] and q['strategy'] == 'group', q
    assert not q.get('actorder'), 'Activation ordering requires an explicit permutation'
    for file in folder.glob('*.safetensors'):
        with safe_open(file, framework='pt', device='cpu') as src:
            keys = set(src.keys())
            if module + '.weight_packed' not in keys:
                continue
            assert module + '.weight_zero_point' not in keys
            packed = src.get_tensor(module + '.weight_packed').to(torch.int64)
            shape = src.get_tensor(module + '.weight_shape').tolist()
            scale = src.get_tensor(module + '.weight_scale').float()
            quant = torch.stack([(packed >> (4 * i)) & 15 for i in range(8)], dim=-1)
            quant = quant.reshape(shape[0], -1)[:, :shape[1]].float() - 8
            return quant * scale.repeat_interleave(q['group_size'], dim=1)[:, :shape[1]]
    raise KeyError(module)


def projection_factors(weight, direction, mask, strength, alpha=1.0):
    import torch
    w, u = weight.detach().double().cpu(), direction.detach().double().cpu()
    mask = mask.detach().cpu()
    assert w.ndim == 2 and u.shape == (w.shape[0],) and mask.shape == (w.shape[1],)
    assert mask.dtype == torch.bool and mask.any()
    assert torch.isfinite(w).all() and torch.isfinite(u).all()
    assert math.isfinite(strength) and math.isfinite(alpha) and alpha > 0
    assert u.norm() > 0
    u = u / u.norm()
    v = (w.T @ u) * mask
    # Rank r=1; standard PEFT scaling s=alpha/r=alpha. No RS-LoRA or DoRA.
    return v[None, :].float(), (-strength / alpha * u[:, None]).float(), u.float()


def export_projection(folder, module, weight, direction, mask, strength, *, base_id,
                      evidence, alpha=1.0, purpose='candidate'):
    import torch
    from safetensors.torch import save_file, load_file
    assert purpose in ('candidate', 'transport_control', 'zero_control')
    assert evidence.strip(), 'A falsifiable mechanism or control rationale is required'
    assert re.fullmatch(r'model\.language_model\.layers\.\d+\.(mlp\.down_proj|self_attn\.o_proj)', module)
    folder = Path(folder)
    assert not folder.exists(), f'Refusing to overwrite {folder}'
    a, b, u = projection_factors(weight, direction, mask, strength, alpha)
    folder.mkdir(parents=True)
    prefix = 'base_model.model.' + module
    tensors = {prefix + '.lora_A.weight': a, prefix + '.lora_B.weight': b}
    cfg = {'base_model_name_or_path': base_id, 'peft_type': 'LORA', 'task_type': 'CAUSAL_LM',
           'r': 1, 'lora_alpha': alpha, 'lora_dropout': 0.0, 'bias': 'none',
           'inference_mode': True, 'target_modules': [module], 'fan_in_fan_out': False,
           'modules_to_save': None, 'use_dora': False, 'use_rslora': False}
    write_json(folder / 'adapter_config.json', cfg)
    save_file(tensors, str(folder / 'adapter_model.safetensors'))
    loaded = load_file(str(folder / 'adapter_model.safetensors'))
    assert all(torch.equal(v, loaded[k]) for k, v in tensors.items())
    w = weight.detach().float().cpu()
    expected = -strength * torch.outer(u, (w.T @ u) * mask.cpu())
    actual = alpha * b @ a
    err = (actual - expected).norm() / expected.norm().clamp_min(1e-30)
    assert err < 2e-6 and torch.isfinite(actual).all()
    # BF16 is the official server's computation dtype, not the export dtype.
    rounded = alpha * b.bfloat16().float() @ a.bfloat16().float()
    meta = {'purpose': purpose, 'module': module, 'base_id': base_id, 'evidence': evidence,
            'formula': 'v=(W.T@unit(u))*mask; A=v[None,:]; B=-(strength/(alpha/r))*unit(u)[:,None]',
            'strength': strength, 'rank': 1, 'alpha': alpha, 'shape': list(w.shape),
            'selected_columns': mask.nonzero().flatten().tolist(),
            'changed_coordinates': int(torch.count_nonzero(actual)), 'delta_frobenius': float(actual.norm()),
            'relative_delta_frobenius': float(actual.norm() / w.norm().clamp_min(1e-30)),
            'float32_relative_reconstruction_error': float(err),
            'bf16_factor_relative_error': float((rounded - actual).norm() / actual.norm().clamp_min(1e-30)),
            'weight_float32_sha256': hashlib.sha256(w.numpy().tobytes()).hexdigest(),
            'adapter_sha256': sha256(folder / 'adapter_model.safetensors'),
            'direction': u.tolist(), 'reversal': 'Unload adapter; the packed base is never changed.'}
    write_json(folder / 'edit_manifest.json', meta)
    return meta


def trace_metrics(trace):
    """Descriptive metrics; unavailable timestamps/reasoning counts remain null."""
    calls, repeats, statuses = [], 0, Counter()
    previous, streak, longest, first_edit, first_edit_s = None, 0, 0, None, None
    observed_cutoffs = 0
    texts = []
    for step in trace.get('steps', []):
        obs = step.get('observation') or {}
        obs = obs.get('content', obs) if isinstance(obs, dict) else obs
        if isinstance(obs, str):
            try:
                obs = json.loads(obs)
            except ValueError:
                obs = {'unparsed': obs}
        for call in step.get('tool_calls') or []:
            name = call.get('function_name')
            args = call.get('arguments', {})
            key = json.dumps([name, args], sort_keys=True)
            repeats += key == previous
            previous = key
            error = str(obs.get('error') or obs.get('error_message') or '') if isinstance(obs, dict) else ''
            failed = error or (isinstance(obs, dict) and obs.get('status') == 'error')
            status = 'missing_argument' if 'mandatory input parameters' in error else 'error' if failed else 'ok'
            statuses[status] += 1
            calls.append(key)
            edit = name in ('edit_file', 'write_file')
            streak = streak + 1 if edit and status != 'ok' else 0
            longest = max(longest, streak)
            # Successful tool acknowledgement, not proof of a source diff.
            if edit and status == 'ok' and first_edit is None:
                first_edit = len(calls)
                first_edit_s = ((step.get('observation') or {}).get('extra') or {}).get('elapsed_s')
        if step.get('source') == 'agent' and isinstance(step.get('message'), str):
            texts.append(step['message'])
        if step.get('source') != 'agent' and 'reached the token limit' in str(step.get('message', '')):
            observed_cutoffs += 1
        for key in ('thought', 'reasoning', 'response'):
            if isinstance(step.get(key), str):
                texts.append(step[key])
    words = ' '.join(texts).split()
    grams = [tuple(words[i:i + 8]) for i in range(max(0, len(words) - 7))]
    metrics = trace.get('final_metrics', {})
    return {'tool_calls': len(calls), 'consecutive_duplicate_calls': repeats,
            'tool_status_counts': dict(statuses), 'longest_failed_edit_streak': longest,
            'first_acknowledged_edit_call': first_edit, 'first_acknowledged_edit_seconds': first_edit_s,
            'first_successful_source_edit_seconds': None,
            'duplicate_text_8gram_fraction': 1 - len(set(grams)) / len(grams) if grams else None,
            'reasoning_token_exhaustion': None, 'observed_generation_limit_notifications': observed_cutoffs,
            'reasoning_tokens': None,
            'prompt_tokens': metrics.get('total_prompt_tokens'),
            'completion_tokens': metrics.get('total_completion_tokens')}


def paired_summary(records, task_mask, a='unchanged', b='edited'):
    """Fixed denominator. Infrastructure errors are retained, never turned into wins."""
    index = {}
    for r in records:
        if r.get('kind') != 'inference' or r['task_id'] not in task_mask:
            continue
        key = (r['task_id'], r.get('seed', 3407), r['arm'])
        assert key not in index, f'Duplicate result {key}'
        index[key] = r
    seeds = sorted({k[1] for k in index}) or [3407]
    pairs, missing, infra = [], [], []
    for task in task_mask:
        for seed in seeds:
            x, y = index.get((task, seed, a)), index.get((task, seed, b))
            if x is None or y is None:
                missing.append([task, seed])
            elif x.get('infrastructure_error') or y.get('infrastructure_error'):
                infra.append([task, seed])
            else:
                pairs.append({'task_id': task, 'seed': seed, 'repo': x['repo'],
                              a: bool(x['resolved']), b: bool(y['resolved'])})
    complete = not missing and not infra and bool(pairs)
    wins = sum(p[b] and not p[a] for p in pairs)
    losses = sum(p[a] and not p[b] for p in pairs)
    n = len(pairs)
    discordant = wins + losses
    sign_p = min(1., 2 * sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1)) / 2**discordant)
    repositories = sorted({p['repo'] for p in pairs})
    # An intentionally conservative finite-sample bound on independent repository
    # mean differences in [-1,1]. Does not pretend tasks from a repo are iid.
    groups = defaultdict(list)
    for p in pairs:
        groups[p['repo']].append(int(p[b]) - int(p[a]))
    means = [sum(v) / len(v) for v in groups.values()]
    mean = sum(means) / len(means) if means else None
    radius = math.sqrt(2 * math.log(40) / len(means)) if means else None
    return {'comparison': f'{a} E2B versus {b} E2B', 'complete': complete,
            'fixed_tasks': len(task_mask), 'pairs': pairs, 'missing_pairs': missing,
            'infrastructure_pairs': infra, 'paired_wins': wins, 'paired_losses': losses,
            'unchanged_resolution': sum(p[a] for p in pairs) / n if complete else None,
            'edited_resolution': sum(p[b] for p in pairs) / n if complete else None,
            'absolute_difference_pp': 100 * (wins - losses) / n if complete else None,
            'descriptive_complete_pairs': n, 'exact_sign_p_unclustered_descriptive': sign_p if n else None,
            'repositories': repositories,
            'repository_mean_difference_95pct_hoeffding_pp':
                [100 * max(-1, mean - radius), 100 * min(1, mean + radius)] if complete else None,
            'uncertainty_note': 'Repository bound assumes independent sampled repositories; retrospective selection limits generalization. Few repositories give an uninformative interval.'}


def main():
    p = argparse.ArgumentParser(__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    i = sub.add_parser('inspect'); i.add_argument('checkpoint'); i.add_argument('output')
    e = sub.add_parser('export'); e.add_argument('checkpoint'); e.add_argument('spec'); e.add_argument('output')
    s = sub.add_parser('summarize'); s.add_argument('records'); s.add_argument('mask'); s.add_argument('output')
    f = sub.add_parser('freeze'); f.add_argument('candidate'); f.add_argument('records'); f.add_argument('mask'); f.add_argument('output')
    f.add_argument('--mechanism-evidence', required=True, help='Path to the calibration causal-probe report')
    args = p.parse_args()
    if args.command == 'inspect':
        write_json(args.output, inspect_checkpoint(args.checkpoint))
    elif args.command == 'export':
        import torch
        spec = json.loads(Path(args.spec).read_text())
        w = read_qat_linear(args.checkpoint, spec['module'])
        mask = torch.zeros(w.shape[1], dtype=torch.bool); mask[spec['columns']] = True
        meta = export_projection(args.output, spec['module'], w, torch.tensor(spec['direction']), mask,
                                 spec['strength'], base_id=spec['base_id'], evidence=spec['evidence'], alpha=spec.get('alpha', 1))
        meta['base_files'] = inspect_checkpoint(args.checkpoint)['files']
        write_json(Path(args.output) / 'edit_manifest.json', meta)
    elif args.command == 'summarize':
        write_json(args.output, paired_summary(json.loads(Path(args.records).read_text()), json.loads(Path(args.mask).read_text())))
    else:
        from datetime import datetime, timezone
        root = Path(__file__).resolve().parents[1]
        cfg = root / 'configs/weight_space_e2b.json'
        splits = json.loads((root / 'research/weight_space_e2b/splits.json').read_text())
        mask = json.loads(Path(args.mask).read_text())
        assert mask and set(mask) <= set(splits['selected']['development'])
        comparison = paired_summary(json.loads(Path(args.records).read_text()), mask)
        assert comparison['complete'], 'Finish all development pairs and resolve infrastructure failures'
        candidate = Path(args.candidate)
        meta = json.loads((candidate / 'edit_manifest.json').read_text())
        assert meta['purpose'] == 'candidate' and meta.get('base_files')
        assert sha256(candidate / 'adapter_model.safetensors') == meta['adapter_sha256']
        evidence = Path(args.mechanism_evidence)
        assert evidence.is_file() and evidence.stat().st_size > 0
        assert not Path(args.output).exists(), 'Freeze is immutable; do not replace a prior selection'
        write_json(args.output, {'frozen_at': datetime.now(timezone.utc).isoformat(),
            'adapter_sha256': meta['adapter_sha256'], 'config_sha256': sha256(cfg),
            'splits_sha256': json.loads(cfg.read_text())['splits_sha256'],
            'mechanism_evidence': {'path': str(evidence), 'sha256': sha256(evidence)},
            'development_comparison': comparison, 'development_records_sha256': sha256(args.records),
            'scope': 'Selection frozen before reading any E2B held-out outcomes'})


if __name__ == '__main__':
    main()
