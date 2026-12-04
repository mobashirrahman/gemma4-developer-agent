"""bf16 LoRA SFT for Gemma 4 on a TPU VM (PyTorch/XLA SPMD), the TPU counterpart of train_qlora.py.

  * Base model in bf16 (no NF4: 31B bf16 ~ 62 GB fits sharded over 8 x 16 GB TPU chips), tensor-parallel over all
    chips via GSPMD: q/k/v/gate/up split on the output dim, o/down on the input dim, embeddings/lm_head on vocab.
    Any spec is numerically exact under GSPMD; the spec only changes communication.
  * Same LoRA modules, data format, assistant-only loss and PEFT export (key names checked against module_shapes.json)
    as train_qlora.py, whose helpers are imported.
  * Static shapes so XLA compiles each graph once: windows padded to a few bucket lengths, loss scale / lr / Adam bias
    corrections passed as device tensors, never Python scalars.
  * Writes the report after every stage, so a crash or OOM still says how far it got.
  * --tiny runs a random small Gemma 4 config (local test on PJRT CPU with CPU_NUM_DEVICES=8).
"""
import argparse
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_qlora import PROJ, attach_lora, build_example, export_adapter  # noqa: E402

COL = ('q_proj', 'k_proj', 'v_proj', 'gate_proj', 'up_proj')  # output dim sharded
ROW = ('o_proj', 'down_proj')                                  # input dim sharded

REPORT = {'stages': {}}
REPORT_PATH = None


def stage(name, **kw):
    REPORT['stages'][name] = {'t': time.time(), **kw}
    print(f'[stage] {name} {json.dumps(kw, default=str)[:600]}', flush=True)
    if REPORT_PATH:
        Path(REPORT_PATH).write_text(json.dumps(REPORT, indent=2, default=str))


def host_ram_gib():
    try:
        with open('/proc/meminfo') as f:
            m = {l.split(':')[0]: int(l.split()[1]) for l in f}
        return {'total': m['MemTotal'] / 2**20, 'available': m['MemAvailable'] / 2**20}
    except Exception as e:
        return repr(e)


def load_model_cpu(path, tiny):
    from transformers import AutoConfig, AutoModelForCausalLM
    if tiny:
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
        torch.manual_seed(0)
        return AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    try:
        return AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)


def spec_for(name, shape, n):
    """Partition spec over mesh axes ('data', 'model'); None = replicate."""
    if len(shape) != 2:
        return None
    leaf = name.rsplit('.', 2)
    if name.endswith('.base.weight') or name.endswith('.weight'):
        proj = leaf[-3] if name.endswith('.base.weight') else leaf[-2]
        if proj in COL and shape[0] % n == 0:
            return ('model', None)
        if proj in ROW and shape[1] % n == 0:
            return (None, 'model')
    if name.endswith('.A') or name.endswith('.B'):
        return None  # LoRA factors: small, replicated
    if shape[0] % n == 0 and shape[0] >= 4 * n:  # embeddings / lm_head (vocab rows), other big matrices
        return ('model', None)
    return None


def shard_model(model, dev, mesh, n, xs, torch_xla):
    """Move to the XLA device one top-level block at a time (bounded per-chip peak), sharding as we go."""
    counts = {'sharded': 0, 'replicated': 0}
    # decoder layers individually, then everything else in one go
    blocks = [(f'{ln}.{i}', layer) for ln, ml in model.named_modules()
              if ln.endswith('layers') and isinstance(ml, torch.nn.ModuleList) for i, layer in enumerate(ml)]
    done_params = set()
    for bname, blk in blocks:
        blk.to(dev)
        for pn, p in blk.named_parameters():
            full = f'{bname}.{pn}'
            sp = spec_for(full, tuple(p.shape), n)
            if sp is not None:
                xs.mark_sharding(p, mesh, sp)
                counts['sharded'] += 1
            else:
                counts['replicated'] += 1
            done_params.add(id(p))
        torch_xla.sync()
    model.to(dev)  # the rest: embeddings, norms, lm_head, towers
    for pn, p in model.named_parameters():
        if id(p) in done_params:
            continue
        sp = spec_for(pn, tuple(p.shape), n)
        if sp is not None:
            xs.mark_sharding(p, mesh, sp)
            counts['sharded'] += 1
        else:
            counts['replicated'] += 1
    torch_xla.sync()
    return counts


def bucket_len(n_tok, buckets):
    for b in buckets:
        if n_tok <= b:
            return b
    return buckets[-1]


def main():
    global REPORT_PATH
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--shapes', default=None)
    ap.add_argument('--out', default='/kaggle/working/adapter')
    ap.add_argument('--work', default='/kaggle/working/ckpt')
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--alpha', type=int, default=16)
    ap.add_argument('--dropout', type=float, default=0.05)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--epochs', type=float, default=1.0)
    ap.add_argument('--window', type=int, default=8192)
    ap.add_argument('--buckets', default='2048,4096,8192')
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--max-microsteps', type=int, default=0)
    ap.add_argument('--probe-order', action='store_true', help='probe: longest windows first, alternating buckets')
    ap.add_argument('--time-limit-min', type=float, default=0)
    ap.add_argument('--save-minutes', type=float, default=30)
    ap.add_argument('--warmup-frac', type=float, default=0.05)
    ap.add_argument('--no-checkpointing', action='store_true')
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--report', default='/kaggle/working/tpu_report.json')
    ap.add_argument('--tokenizer', default=None)
    ap.add_argument('--tiny', action='store_true')
    ap.add_argument('--reference-check', action='store_true', help='tiny: compare first-window loss with an unsharded CPU run')
    args = ap.parse_args()
    REPORT_PATH = args.report
    REPORT['args'] = vars(args)
    t_start = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.debug.metrics as met
    import torch_xla.distributed.spmd as xs
    import torch_xla.runtime as xr
    import transformers
    xr.use_spmd()
    dev = torch_xla.device()
    n = xr.global_runtime_device_count()
    try:
        attrs = xr.global_runtime_device_attributes()
    except Exception as e:
        attrs = repr(e)
    stage('env', torch=torch.__version__, torch_xla=torch_xla.__version__, transformers=transformers.__version__,
          devices=n, hw=xm.xla_device_hw(dev), attrs=attrs, ram=host_ram_gib())
    mesh = xs.Mesh(np.arange(n), (1, n), ('data', 'model'))
    buckets = sorted(int(b) for b in args.buckets.split(','))
    assert buckets[-1] >= args.window

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    rows = [json.loads(l) for l in open(args.data)]
    examples, n_trunc, n_empty = [], 0, 0
    for r in rows:
        ids, flags, tr = build_example(tok, r, args.window)
        n_trunc += tr
        if not any(flags[1:]):  # every target truncated away: nothing to learn, and a zero loss divisor
            n_empty += 1
            continue
        examples.append({'id': r['id'], 'ids': ids, 'flags': flags, 'source': r['source']})
    tok_counts = [len(e['ids']) for e in examples]
    by_bucket = {b: sum(1 for c in tok_counts if bucket_len(c, buckets) == b) for b in buckets}
    stage('data', windows=len(examples), tokens=sum(tok_counts), trainable=sum(sum(e['flags']) for e in examples),
          truncated=n_trunc, dropped_no_targets=n_empty, by_bucket=by_bucket,
          padded_tokens=sum(bucket_len(c, buckets) for c in tok_counts))

    t0 = time.time()
    model = load_model_cpu(args.model, args.tiny)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    loras = attach_lora(model, args.rank, args.alpha, args.dropout)
    shapes = {k: tuple(v) for k, v in json.load(open(args.shapes)).items()} if args.shapes else None
    if shapes is not None:
        assert set(loras) == set(shapes), sorted(set(loras) ^ set(shapes))[:8]
    params = [p for l in loras.values() for p in (l.A, l.B)]
    stage('load_cpu', seconds=time.time() - t0, cls=type(model).__name__, lora_modules=len(loras),
          trainable_m=sum(p.numel() for p in params) / 1e6, ram=host_ram_gib(),
          by_proj={p: sum(1 for k in loras if k.endswith(p)) for p in PROJ})

    ref = None
    if args.reference_check:
        e = max(examples, key=lambda x: len(x['ids']))
        ids = torch.tensor(e['ids'])[None]
        fl = torch.tensor(e['flags'])
        with torch.no_grad():
            lg = model(input_ids=ids, use_cache=False).logits[0, :-1].float()
            nll = F.cross_entropy(lg, ids[0, 1:], reduction='none')
            ref = float((nll * fl[1:]).sum() / fl[1:].sum())
        stage('reference', loss=ref)

    t0 = time.time()
    counts = shard_model(model, dev, mesh, n, xs, torch_xla)
    stage('shard', seconds=time.time() - t0, **counts, ram=host_ram_gib())
    params = [p for l in loras.values() for p in (l.A, l.B)]  # .to(xla) swaps in new Parameter objects
    assert all(p.device.type == 'xla' and p.requires_grad for p in params)

    if not args.no_checkpointing:
        import torch_xla.utils.checkpoint as xcp
        import transformers.modeling_utils as mu
        mu.checkpoint = xcp.checkpoint  # XLA-aware recompute (optimization barriers keep CSE from undoing it)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': True})
    model.train()
    cap = model.config.get_text_config().final_logit_softcapping

    def window_loss(ids, tgt, mask):
        h = model.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
        logits = model.lm_head(h)[0].float()
        if cap is not None:
            logits = torch.tanh(logits / cap) * cap
        nll = F.cross_entropy(logits, tgt, reduction='none')
        return (nll * mask).sum()

    total_micro = int(len(examples) * args.epochs)
    if args.max_microsteps:
        total_micro = min(total_micro, args.max_microsteps)
    if args.probe_order:  # exercise the largest bucket first (worst-case memory), then the next one, alternating
        groups = {b: sorted([i for i, c in enumerate(tok_counts) if bucket_len(c, buckets) == b],
                            key=lambda i: -tok_counts[i]) for b in buckets}
        order, big = [], [b for b in reversed(buckets) if groups[b]]
        while len(order) < total_micro and any(groups[b] for b in big):
            for b in big[:2]:
                if groups[b]:
                    order.append(groups[b].pop(0))
        order = order[:total_micro]
        total_micro = len(order)
    else:
        order, ep = [], 0
        while len(order) < total_micro:
            idx = list(range(len(examples)))
            random.Random(args.seed + ep).shuffle(idx)
            order += idx
            ep += 1
        order = order[:total_micro]
    total_opt = max(1, math.ceil(total_micro / args.grad_accum))
    warm = max(1, round(total_opt * args.warmup_frac))

    def lr_at(step):
        if step < warm:
            return args.lr * (step + 1) / warm
        prog = (step - warm) / max(1, total_opt - warm)
        return args.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    # AdamW by hand: hyper-parameters arrive as one device tensor so the update graph compiles once.
    b1, b2, eps = 0.9, 0.999, 1e-8
    m_state = [torch.zeros_like(p) for p in params]
    v_state = [torch.zeros_like(p) for p in params]

    def opt_step_fn(hyper):  # hyper = [lr, 1/(1-b1^t), 1/(1-b2^t)]
        grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
        gn = torch.sqrt(sum((g.float() ** 2).sum() for g in grads))
        clip = torch.clamp(1.0 / (gn + 1e-6), max=1.0)
        with torch.no_grad():
            for p, g, m, v in zip(params, grads, m_state, v_state):
                g = g * clip
                m.mul_(b1).add_(g, alpha=1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                p.sub_(hyper[0] * (m * hyper[1]) / (torch.sqrt(v * hyper[2]) + eps))
                p.grad = None
        return gn

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    micro, opt_step = 0, 0

    def save_ckpt(tag):
        nt = export_adapter(loras, args.out, args.rank, args.alpha, args.dropout,
                            'google/gemma-4-31b-it-qat-w4a16-ct', shapes,
                            extra={'micro': micro, 'opt_step': opt_step, 'tag': tag, 'time': time.time()})
        torch.save({'micro': micro, 'opt_step': opt_step,
                    'm': [t.cpu() for t in m_state], 'v': [t.cpu() for t in v_state],
                    'lora': {en: {'A': l.A.detach().cpu(), 'B': l.B.detach().cpu()} for en, l in loras.items()}},
                   work / 'train_state.pt.tmp')
        os.replace(work / 'train_state.pt.tmp', work / 'train_state.pt')
        print(f'[ckpt:{tag}] micro={micro} opt_step={opt_step} tensors={nt}', flush=True)

    step_times, log = [], []
    t_loop = last_save = time.time()
    seen_buckets = set()
    stop = False
    while micro < total_micro and not stop:
        group = order[micro: micro + args.grad_accum]
        g_tokens = sum(sum(examples[i]['flags'][1:]) for i in group)
        accum_loss, accum_tok = 0.0, 0
        for i in group:
            ex = examples[i]
            L = bucket_len(len(ex['ids']), buckets)
            pad = L - len(ex['ids'])
            ids = torch.tensor(ex['ids'] + [pad_id] * pad, dtype=torch.long)
            fl = torch.tensor(ex['flags'] + [False] * pad, dtype=torch.float32)
            tgt = torch.cat([ids[1:], ids[:1]])          # position t predicts token t+1 (last one masked out)
            mask = torch.cat([fl[1:], torch.zeros(1)])
            t0 = time.time()
            ids_d, tgt_d, mask_d = ids[None].to(dev), tgt.to(dev), mask.to(dev)
            scale = torch.tensor(1.0 / g_tokens, device=dev)
            loss_sum = window_loss(ids_d, tgt_d, mask_d)
            (loss_sum * scale).backward()
            torch_xla.sync()
            ls = float(loss_sum.item())
            dt = time.time() - t0
            micro += 1
            n_tgt = int(sum(ex['flags'][1:]))
            accum_loss += ls
            accum_tok += n_tgt
            first_of_bucket = L not in seen_buckets
            seen_buckets.add(L)
            step_times.append({'micro': micro, 'sec': dt, 'tokens': len(ex['ids']), 'bucket': L, 'compile': first_of_bucket,
                               'target_tokens': n_tgt, 'loss': ls / max(1, n_tgt), 'src': ex['source']})
            print(f"micro {micro}/{total_micro} {ex['source'][:3]} tok={len(ex['ids'])} L={L} tgt={n_tgt} "
                  f"loss={ls / max(1, n_tgt):.4f} {dt:.1f}s{' (incl. compile)' if first_of_bucket else ''} "
                  f"({len(ex['ids']) / dt:.0f} tok/s)", flush=True)
            if micro == 1:
                fl0 = step_times[0]['loss']
                stage('first_window', loss=fl0, sec=dt, bucket=L, reference=ref, mem=mem_info(xm, dev))
                if not args.tiny:
                    assert fl0 < 8.0, 'base weights look uninitialised (key-prefix mismatch on load?)'
            if args.time_limit_min and (time.time() - t_loop) / 60 > args.time_limit_min:
                stop = True
                break
        t1 = time.time()
        t = opt_step + 1
        hyper = torch.tensor([lr_at(opt_step), 1 / (1 - b1 ** t), 1 / (1 - b2 ** t)], device=dev)
        gn = opt_step_fn(hyper)
        torch_xla.sync()
        gn = float(gn.item())
        opt_step += 1
        print(f'== opt_step {opt_step}/{total_opt} lr={lr_at(opt_step - 1):.2e} gnorm={gn:.3f} '
              f'mean_loss={accum_loss / max(1, accum_tok):.4f} opt {time.time() - t1:.1f}s', flush=True)
        log.append({'opt_step': opt_step, 'loss': accum_loss / max(1, accum_tok), 'gnorm': gn})
        if opt_step == 1:
            stage('first_opt_step', gnorm=gn, sec=time.time() - t1)
        if (time.time() - last_save) / 60 >= args.save_minutes:
            save_ckpt('periodic')
            last_save = time.time()
    save_ckpt('final')

    steady = [s for s in step_times if not s['compile']] or step_times
    sec = sum(s['sec'] for s in steady)
    tok_s = sum(s['tokens'] for s in steady) / max(1e-9, sec)
    padded_s = sum(s['bucket'] for s in steady) / max(1e-9, sec)
    compile_metric = met.metric_data('CompileTime')
    stage('done', tokens_per_sec=tok_s, padded_tokens_per_sec=padded_s,
          projected_epoch_hours=sum(tok_counts) / max(1e-9, tok_s) / 3600,
          projected_epoch_hours_padded=sum(bucket_len(c, buckets) for c in tok_counts) / max(1e-9, padded_s) / 3600,
          compiles=compile_metric[0] if compile_metric else None,
          compile_seconds=(compile_metric[1] / 1e9) if compile_metric else None,
          per_bucket={b: [round(s['sec'], 1) for s in step_times if s['bucket'] == b] for b in buckets},
          mem=mem_info(xm, dev), wall=time.time() - t_start)
    REPORT['per_micro'] = step_times
    REPORT['opt_log'] = log
    Path(args.report).write_text(json.dumps(REPORT, indent=2, default=str))
    print(met.short_metrics_report(), flush=True)


def mem_info(xm, dev):
    """Per-chip memory; the call spelling differs between torch_xla versions, so try a few."""
    import torch_xla
    import torch_xla.runtime as xr
    out = {}
    try:
        k = xr.addressable_runtime_device_count()
    except Exception:
        k = 1
    for i in range(k):
        for name in (f'xla:{i}', f'TPU:{i}', f'CPU:{i}'):
            try:
                out[i] = torch_xla._XLAC._xla_memory_info(name)
                break
            except Exception as e:
                out[i] = repr(e)[:120]
    return out


if __name__ == '__main__':
    main()
