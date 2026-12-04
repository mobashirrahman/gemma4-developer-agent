"""Verify the exported adapter and cache next-token probes for serving parity."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--source', required=True)
    ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)
    os.environ['OPUS_WS_CKPT'] = args.model; os.environ['OPUS_WS_DEVICE'] = 'cuda:0'
    scripts = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(scripts), str(scripts / 'opus_ws')]
    from load_e2b import load
    from train_qlora import attach_lora, build_example
    from train import FrozenHeadCE
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    source = load_file(args.source)
    model = load(device='cuda:0', dtype=torch.bfloat16)
    for p in model.parameters(): p.requires_grad_(False)
    modules = attach_lora(model, 8, 8, 0.0)
    expected = {f'base_model.model.{name}.lora_{ab}.weight' for name in modules for ab in ('A', 'B')}
    assert set(source) == expected
    for name, module in modules.items():
        module.A.data.copy_(source[f'base_model.model.{name}.lora_A.weight'])
    rows = sorted((json.loads(l) for l in Path(args.data).open() if json.loads(l)['split'] == 'validation'), key=lambda r:r['id'])[:6]
    examples = []
    cases = []
    for row in rows:
        ids, flags, truncated = build_example(tok, row, 8192); assert not truncated
        positions = [i for i, flag in enumerate(flags) if i and flag]
        response_end = tok.convert_tokens_to_ids('<tool_response|>')
        channel_open = tok.convert_tokens_to_ids('<|channel>')
        boundaries = [i+1 for i,t in enumerate(ids[:-1]) if t == response_end and ids[i+1] == channel_open][:2]
        chosen = sorted(set([positions[0], positions[len(positions)//2], positions[-1]] + boundaries))
        example = {'id': row['id'], 'ids': ids, 'positions': positions, 'chosen': chosen}
        examples.append(example)
        cases.extend({'id':row['id'], 'position':p, 'prompt_ids':ids[:p], 'target_id':ids[p],
            'kind':'continuation_boundary' if p in boundaries else 'supervised_target', 'hf':{}} for p in chosen)
    result = {'cases': cases, 'validation': {}, 'source_sha256': hashlib.sha256(Path(args.source).read_bytes()).hexdigest()}
    model.eval()
    with torch.no_grad():
        for label, gain in [('base', 0.0), ('full', 1.0), ('quarter', 0.25)]:
            for name, module in modules.items():
                module.B.data.copy_(source[f'base_model.model.{name}.lora_B.weight'] * gain)
            losses = []
            for ex in examples:
                ids = torch.tensor(ex['ids'], device='cuda:0')
                pos = torch.tensor(ex['positions'], device='cuda:0')
                hs = model.model(input_ids=ids[None], use_cache=False).last_hidden_state[0]
                loss = FrozenHeadCE.apply(hs[pos-1], ids[pos], model.lm_head.weight,
                    model.config.final_logit_softcapping, 64)
                losses.append(float(loss))
                for p in ex['chosen']:
                    logits = model.lm_head(hs[p-1]).float()
                    cap = model.config.final_logit_softcapping
                    logits = torch.tanh(logits/cap)*cap
                    lp = logits.log_softmax(-1)
                    values, indices = lp.topk(20)
                    case = next(c for c in cases if c['id'] == ex['id'] and c['position'] == p)
                    case['hf'][label] = {'top_id': int(indices[0]), 'target_lp': float(lp[case['target_id']]),
                        'top20': {str(int(i)): float(v) for i,v in zip(indices,values)}}
            result['validation'][label] = {'losses':losses, 'mean':sum(losses)/len(losses)}
            print(label, result['validation'][label], flush=True)
    assert abs(result['validation']['base']['mean'] - 1.8953032493591309) < 0.03
    assert abs(result['validation']['full']['mean'] - 1.4582411746184032) < 0.03, 'Exported LoRA differs from training'
    Path(args.out).write_text(json.dumps(result, indent=1) + '\n')


if __name__ == '__main__':
    main()
