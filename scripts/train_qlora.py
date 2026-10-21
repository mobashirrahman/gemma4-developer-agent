"""QLoRA SFT for Gemma 4 (written for the unquantized 31B on 4xL4, tested on a tiny random config locally).

Self-contained on purpose (no peft/trl dependency; the Kaggle offline image may not ship them):
  * NF4 (bitsandbytes) load of the language model, layers split across all visible GPUs (naive pipeline, one active
    GPU at a time), activation checkpointing, bf16 compute.
  * Hand-rolled LoRA on language-model q/k/v/o/gate/up/down projections only, alpha/r scale (1.0 for alpha=r).
  * Loss only on masked-in tokens (train_spans from data/sft/v1/train.jsonl); logits computed only at those
    positions (logits_to_keep) so the 262K-vocab head never materialises on 8K positions.
  * Exports PEFT-format adapter_config.json + adapter_model.safetensors whose key names equal the serving-check
    adapters (base_model.model.model.language_model.layers.N.<self_attn|mlp>.<proj>.lora_{A,B}.weight) and verifies
    them against module_shapes.json.
  * Time-based checkpoints (adapter + optimizer state) so a timeout leaves a usable adapter.
"""
import argparse
import glob
import json
import math
import os
import random
import re
import shutil
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJ = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
LAYER_RE = re.compile(r'(?:^|\.)language_model\.(?:model\.)?layers\.(\d+)\.(self_attn|mlp)\.(' + '|'.join(PROJ) + r')$')
PLAIN_RE = re.compile(r'^(?:model\.)?layers\.(\d+)\.(self_attn|mlp)\.(' + '|'.join(PROJ) + r')$')


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha, dropout):
        super().__init__()
        self.base = base
        in_f, out_f = base.in_features, base.out_features
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty(r, in_f, device=dev, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(out_f, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))  # same init as PEFT
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        out = self.base(x)
        h = F.linear(self.drop(x).to(torch.float32), self.A)
        h = F.linear(h, self.B) * self.scale
        return out + h.to(out.dtype)


def export_name(module_name):
    m = LAYER_RE.search(module_name) or PLAIN_RE.match(module_name)
    if not m:
        return None
    return f'model.language_model.layers.{m.group(1)}.{m.group(2)}.{m.group(3)}'


def attach_lora(model, r, alpha, dropout):
    """Wrap language-model projections. Returns {export_name: LoRALinear}."""
    found = {}
    for name, mod in list(model.named_modules()):
        if 'vision' in name or 'audio' in name:
            continue
        en = export_name(name)
        if en is None or not hasattr(mod, 'in_features'):
            continue
        parent_name, _, child = name.rpartition('.')
        parent = model.get_submodule(parent_name)
        lora = LoRALinear(mod, r, alpha, dropout)
        setattr(parent, child, lora)
        found[en] = lora
    return found


def export_adapter(loras, out_dir, r, alpha, dropout, base_name, shapes=None, extra=None):
    from safetensors.torch import save_file
    out_dir = Path(out_dir)
    tmp = out_dir.with_name(out_dir.name + '.tmp')
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    tensors = {}
    for en, l in loras.items():
        tensors[f'base_model.model.{en}.lora_A.weight'] = l.A.detach().to(torch.bfloat16).cpu().contiguous()
        tensors[f'base_model.model.{en}.lora_B.weight'] = l.B.detach().to(torch.bfloat16).cpu().contiguous()
    if shapes is not None:
        assert set(loras) == set(shapes), (len(loras), len(shapes), sorted(set(loras) ^ set(shapes))[:6])
        for en, (o, i) in shapes.items():
            assert tuple(loras[en].A.shape) == (r, i) and tuple(loras[en].B.shape) == (o, r), en
    cfg = {'base_model_name_or_path': base_name, 'peft_type': 'LORA', 'task_type': 'CAUSAL_LM', 'r': r,
           'lora_alpha': alpha, 'lora_dropout': dropout, 'bias': 'none', 'inference_mode': True,
           'target_modules': sorted({k.rsplit('.', 1)[1] for k in loras}), 'fan_in_fan_out': False,
           'modules_to_save': None, 'use_dora': False, 'use_rslora': False}
    (tmp / 'adapter_config.json').write_text(json.dumps(cfg, indent=2) + '\n')
    save_file(tensors, str(tmp / 'adapter_model.safetensors'), metadata={'format': 'pt'})
    if extra:
        (tmp / 'train_state.json').write_text(json.dumps(extra, indent=2) + '\n')
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)
    return sum(t.numel() for t in tensors.values())


def selected_logits(model, ids, keep, dev0):
    """Logits at positions `keep` only (CPU index tensor). Bypasses the root accelerate hook, which would move the
    index tensor to the first device while the final hidden states live on the last pipeline device."""
    inner = model.model(input_ids=ids[None].to(dev0), use_cache=False, return_dict=True)
    h = inner.last_hidden_state[0]
    h = h.index_select(0, keep.to(h.device))[None]
    logits = model.lm_head(h)
    cap = model.config.get_text_config().final_logit_softcapping
    if cap is not None:
        logits = torch.tanh(logits / cap) * cap
    return logits[0]


def build_example(tok, row, max_len):
    enc = tok(row['text'], add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc['input_ids'], enc['offset_mapping']
    mark = bytearray(len(row['text']))
    for s, e in row['train_spans']:
        mark[s:e] = b'\x01' * (e - s)
    flags = [bool(a < b and all(mark[a:b])) for a, b in offs]
    truncated = len(ids) > max_len
    ids, flags = ids[:max_len], flags[:max_len]
    flags[0] = False
    return ids, flags, truncated


def load_model(path, args):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    if args.tiny:  # local plumbing test: random tiny config, no quantisation
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(path)
        t = cfg.text_config
        t.num_hidden_layers, t.hidden_size, t.intermediate_size = 6, 128, 256
        t.num_attention_heads, t.num_key_value_heads, t.head_dim, t.global_head_dim = 4, 1, 32, 64
        t.hidden_size_per_layer_input, t.num_kv_shared_layers = 0, 0
        t.layer_types = t.layer_types[:6]
        t.attention_k_eq_v = True
        t.num_global_key_value_heads = 1
        t.use_double_wide_mlp = False
        cfg.vision_config = None
        cfg.audio_config = None
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
        return model.to('cuda:0')
    n_gpu = torch.cuda.device_count()
    prequant = bool(json.load(open(Path(path) / 'config.json')).get('quantization_config'))
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.bfloat16,
                               llm_int8_skip_modules=['vision_tower', 'embed_vision', 'audio_tower', 'embed_audio',
                                                      'multi_modal_projector', 'lm_head'])
    caps = args.gpu_weight_cap.split(',')  # one value for all GPUs, or one per GPU (GPU 0 also holds the bf16 embeddings)
    max_memory = {i: caps[i] if len(caps) > 1 else caps[0] for i in range(n_gpu)}
    kw = dict(**({} if prequant else {'quantization_config': quant}), device_map='auto', max_memory=max_memory, trust_remote_code=False)
    try:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, **kw)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--shapes', default=None, help='module_shapes.json from the serving check')
    ap.add_argument('--out', default='/kaggle/working/adapter')
    ap.add_argument('--work', default='/kaggle/working/ckpt')
    ap.add_argument('--resume', default=None, help='dir holding train_state.pt from a previous checkpoint')
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--alpha', type=int, default=16)
    ap.add_argument('--dropout', type=float, default=0.05)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--epochs', type=float, default=1.0)
    ap.add_argument('--window', type=int, default=8192)
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--max-microsteps', type=int, default=0, help='probe: stop after this many windows')
    ap.add_argument('--time-limit-min', type=float, default=0, help='probe/safety: stop training loop after N minutes')
    ap.add_argument('--save-minutes', type=float, default=30)
    ap.add_argument('--warmup-frac', type=float, default=0.05)
    ap.add_argument('--gpu-weight-cap', default='8GiB')
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--report', default='/kaggle/working/train_report.json')
    ap.add_argument('--tokenizer', default=None)
    ap.add_argument('--extra-data', nargs='*', default=[], help='probe: other train.jsonl files, only tokenised to project full-epoch time')
    ap.add_argument('--tiny', action='store_true')
    args = ap.parse_args()

    t_start = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    from transformers import AutoTokenizer
    import transformers
    print('torch', torch.__version__, 'transformers', transformers.__version__, 'gpus', torch.cuda.device_count(), flush=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model)

    rows = [json.loads(l) for l in open(args.data)]
    examples, n_trunc = [], 0
    for r in rows:
        ids, flags, tr = build_example(tok, r, args.window)
        n_trunc += tr
        examples.append({'id': r['id'], 'ids': ids, 'flags': flags, 'source': r['source']})
    tok_counts = [len(e['ids']) for e in examples]
    train_tok = sum(sum(e['flags']) for e in examples)
    print(f'{len(examples)} windows, {sum(tok_counts)} tokens ({train_tok} trainable), truncated {n_trunc}, '
          f'max {max(tok_counts)}', flush=True)

    t_load = time.time()
    model = load_model(args.model, args)
    print('model class', type(model).__name__, flush=True)
    model.config.use_cache = False
    load_s = time.time() - t_load
    for p in model.parameters():
        p.requires_grad_(False)
    loras = attach_lora(model, args.rank, args.alpha, args.dropout)
    shapes = None
    if args.shapes:
        shapes = {k: tuple(v) for k, v in json.load(open(args.shapes)).items()}
    print('lora modules', len(loras), 'by proj',
          {p: sum(1 for k in loras if k.endswith(p)) for p in PROJ}, flush=True)
    if shapes is not None:
        assert set(loras) == set(shapes), sorted(set(loras) ^ set(shapes))[:8]
    params = [p for l in loras.values() for p in (l.A, l.B)]
    n_trainable = sum(p.numel() for p in params)
    print(f'trainable params {n_trainable / 1e6:.1f}M; load {load_s:.0f}s', flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()

    total_micro = int(len(examples) * args.epochs)
    if args.max_microsteps:
        total_micro = min(total_micro, args.max_microsteps)
    total_opt = max(1, math.ceil(total_micro / args.grad_accum))
    warm = max(1, round(total_opt * args.warmup_frac))
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)

    def lr_at(step):
        if step < warm:
            return args.lr * (step + 1) / warm
        prog = (step - warm) / max(1, total_opt - warm)
        return args.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    order = []
    ep = 0
    while len(order) < total_micro:
        idx = list(range(len(examples)))
        random.Random(args.seed + ep).shuffle(idx)
        order += idx
        ep += 1
    order = order[:total_micro]

    micro, opt_step = 0, 0
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    if args.resume and (Path(args.resume) / 'train_state.pt').exists():
        st = torch.load(Path(args.resume) / 'train_state.pt', map_location='cpu')
        micro, opt_step = st['micro'], st['opt_step']
        for en, l in loras.items():
            l.A.data.copy_(st['lora'][en]['A'])
            l.B.data.copy_(st['lora'][en]['B'])
        opt.load_state_dict(st['opt'])
        print('resumed at micro', micro, flush=True)

    dev0 = next(p for p in model.parameters()).device
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)

    def save_ckpt(tag):
        n = export_adapter(loras, args.out, args.rank, args.alpha, args.dropout,
                           'google/gemma-4-31b-it-qat-w4a16-ct', shapes,
                           extra={'micro': micro, 'opt_step': opt_step, 'tag': tag, 'time': time.time()})
        torch.save({'micro': micro, 'opt_step': opt_step, 'opt': opt.state_dict(),
                    'lora': {en: {'A': l.A.detach().cpu(), 'B': l.B.detach().cpu()} for en, l in loras.items()}},
                   work / 'train_state.pt.tmp')
        os.replace(work / 'train_state.pt.tmp', work / 'train_state.pt')
        print(f'[ckpt:{tag}] micro={micro} opt_step={opt_step} tensors={n}', flush=True)

    log, step_times = [], []
    t_loop = time.time()
    last_save = time.time()
    accum_loss, accum_tokens = 0.0, 0
    stop = False
    while micro < total_micro and not stop:
        group = order[micro: micro + args.grad_accum]
        g_tokens = sum(sum(examples[i]['flags'][1:]) for i in group)
        for i in group:
            ex = examples[i]
            t0 = time.time()
            ids = torch.tensor(ex['ids'], dtype=torch.long)
            flags = torch.tensor(ex['flags'], dtype=torch.bool)
            tgt_pos = torch.nonzero(flags).squeeze(-1)           # positions whose token is a target
            keep = (tgt_pos - 1)                                  # logits positions predicting them
            logits = selected_logits(model, ids, keep, dev0).float()
            tgt = ids[tgt_pos].to(logits.device)
            loss_sum = F.cross_entropy(logits, tgt, reduction='sum')
            (loss_sum / g_tokens).backward()
            torch.cuda.synchronize()
            dt = time.time() - t0
            micro += 1
            accum_loss += loss_sum.item()
            accum_tokens += tgt.numel()
            step_times.append({'micro': micro, 'sec': dt, 'tokens': len(ex['ids']), 'target_tokens': int(tgt.numel()),
                               'loss': loss_sum.item() / max(1, tgt.numel()), 'src': ex['source']})
            print(f"micro {micro}/{total_micro} {ex['source'][:3]} tok={len(ex['ids'])} tgt={tgt.numel()} "
                  f"loss={loss_sum.item() / max(1, tgt.numel()):.4f} {dt:.1f}s "
                  f"({len(ex['ids']) / dt:.0f} tok/s)", flush=True)
            if micro == 1:
                first_loss = step_times[0]['loss']
                print(f'first-window loss {first_loss:.3f} (random init would be ~12.5)', flush=True)
                assert first_loss < 8.0, 'base weights look uninitialised (key-prefix mismatch on load?)'
            del logits, loss_sum
            torch.cuda.empty_cache()  # long windows fragment GPU 0 (OOM at an 8172-token window)
            if args.time_limit_min and (time.time() - t_loop) / 60 > args.time_limit_min:
                stop = True
                break
        for g in opt.param_groups:
            g['lr'] = lr_at(opt_step)
        gn = torch.nn.utils.clip_grad_norm_([p for p in params if p.grad is not None], 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        opt_step += 1
        print(f'== opt_step {opt_step}/{total_opt} lr={lr_at(opt_step - 1):.2e} gnorm={float(gn):.3f} '
              f'mean_loss={accum_loss / max(1, accum_tokens):.4f}', flush=True)
        log.append({'opt_step': opt_step, 'loss': accum_loss / max(1, accum_tokens), 'gnorm': float(gn)})
        accum_loss, accum_tokens = 0.0, 0
        if (time.time() - last_save) / 60 >= args.save_minutes:
            save_ckpt('periodic')
            last_save = time.time()
    save_ckpt('final')

    steady = [s for s in step_times[2:]] or step_times
    sec = [s['sec'] for s in steady]
    tok_s = sum(s['tokens'] for s in steady) / max(1e-9, sum(sec))
    tgt_s = sum(s['target_tokens'] for s in steady) / max(1e-9, sum(sec))
    n_win_full = len(examples)
    projections = {}
    for ed in [args.data] + list(args.extra_data):
        try:
            if ed == args.data:
                n_w, n_t = len(examples), sum(tok_counts)
            else:
                ex2 = [build_example(tok, json.loads(l), args.window)[0] for l in open(ed)]
                n_w, n_t = len(ex2), sum(len(e) for e in ex2)
            projections[ed] = {'windows': n_w, 'tokens': n_t,
                               'projected_full_epoch_hours_by_tokens': n_t / max(1e-9, tok_s) / 3600,
                               'projected_full_epoch_hours_by_windows': (statistics.mean(sec) * n_w / 3600) if sec else None}
        except Exception as e:
            projections[ed] = {'error': repr(e)}
    print('PROBE tokens/s', round(tok_s, 1), 'peak mem GiB per GPU',
          {i: round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())},
          'projections', json.dumps(projections, indent=1), flush=True)
    report = {
        'windows_in_dataset': n_win_full, 'microsteps_run': micro, 'optimizer_steps': opt_step,
        'median_sec_per_window': statistics.median(sec) if sec else None,
        'mean_sec_per_window': statistics.mean(sec) if sec else None,
        'tokens_per_sec_total': tok_s, 'target_tokens_per_sec': tgt_s,
        'projected_full_epoch_hours': (statistics.mean(sec) * n_win_full / 3600) if sec else None,
        'peak_mem_allocated_gib': {f'cuda:{i}': torch.cuda.max_memory_allocated(i) / 2**30 for i in range(torch.cuda.device_count())},
        'peak_mem_reserved_gib': {f'cuda:{i}': torch.cuda.max_memory_reserved(i) / 2**30 for i in range(torch.cuda.device_count())},
        'gpu_total_gib': [torch.cuda.get_device_properties(i).total_memory / 2**30 for i in range(torch.cuda.device_count())],
        'load_seconds': load_s, 'wall_seconds': time.time() - t_start, 'trainable_params': n_trainable,
        'lora_modules': len(loras), 'rank': args.rank, 'alpha': args.alpha, 'lr': args.lr,
        'truncated_windows': n_trunc, 'tokenizer_total_tokens': sum(tok_counts),
        'loss_first_last': [step_times[0]['loss'], step_times[-1]['loss']] if step_times else None,
        'versions': {'torch': torch.__version__, 'transformers': transformers.__version__},
        'projections': projections,
        'per_micro': step_times,
    }
    Path(args.report).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'per_micro'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
