"""E4B self-distillation LoRA on the exact dequantized competition checkpoint (docs/e4b_lora_plan_20261128.md).

Copied from scripts/e4b_repair/train.py, plus --epochs (reshuffled, one cosine schedule over all steps), --alpha,
--max-windows 0 (= all) and skip-on-truncation. No base files are modified; only attention/MLP LoRA tensors are
exported. The frozen vocabulary projection uses recomputation to bound activation memory.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import torch
from torch.nn import functional as F
from protocol import boundary_positions, protocol_guard


class FrozenHeadCE(torch.autograd.Function):
    """Exact mean cross entropy, chunked in both forward and backward.

    The head is frozen; gradients are required only for hidden states. This
    avoids keeping target_count x 262144 logits alive through the decoder.
    """
    @staticmethod
    def forward(ctx, hidden, target, weight, cap, chunk):
        if hidden.shape[0] == 0:
            raise ValueError("No supervised tokens")
        if weight.requires_grad:
            raise ValueError("FrozenHeadCE requires a frozen head")
        ctx.save_for_backward(hidden, target, weight)
        ctx.cap, ctx.chunk = cap, chunk
        loss = torch.zeros((), dtype=torch.float32, device=hidden.device)
        for start in range(0, len(target), chunk):
            z = F.linear(hidden[start:start + chunk], weight).float()
            if cap:
                z = torch.tanh(z / cap) * cap
            loss += F.cross_entropy(z, target[start:start + chunk], reduction="sum")
        return loss / len(target)

    @staticmethod
    def backward(ctx, grad_output):
        hidden, target, weight = ctx.saved_tensors
        grad_hidden = torch.empty_like(hidden)
        for start in range(0, len(target), ctx.chunk):
            with torch.enable_grad():
                h = hidden[start:start + ctx.chunk].detach().requires_grad_(True)
                z = F.linear(h, weight).float()
                if ctx.cap:
                    z = torch.tanh(z / ctx.cap) * ctx.cap
                loss = F.cross_entropy(z, target[start:start + ctx.chunk], reduction="sum")
                grad, = torch.autograd.grad(loss, h)
            grad_hidden[start:start + ctx.chunk] = grad * (grad_output / len(target))
        return grad_hidden, None, None, None, None


def loss_components(model, example, device):
    ids = torch.tensor(example["ids"], device=device)
    pos = torch.tensor(example["positions"], device=device)
    hs = model.model(input_ids=ids[None], use_cache=False).last_hidden_state[0]
    ordinary = FrozenHeadCE.apply(hs[pos - 1], ids[pos], model.lm_head.weight,
                                  model.config.final_logit_softcapping, 64)
    protocol_pos = example.get('protocol_positions', [])
    if protocol_pos:
        protocol_pos = torch.tensor(protocol_pos, device=device)
        protocol = FrozenHeadCE.apply(hs[protocol_pos-1], ids[protocol_pos], model.lm_head.weight,
                                       model.config.final_logit_softcapping, 64)
    else:
        protocol = ordinary.new_zeros(())
    return ordinary, protocol


def loss_for(model, example, device, protocol_weight=0.0):
    ordinary, protocol = loss_components(model, example, device)
    return ordinary + protocol_weight * protocol


@torch.no_grad()
def validation_statistics(model, examples, device):
    losses = []; boundary_nll = []
    for example in examples:
        ids = torch.tensor(example['ids'], device=device)
        pos = torch.tensor(example['positions'], device=device)
        hs = model.model(input_ids=ids[None], use_cache=False).last_hidden_state[0]
        losses.append(float(FrozenHeadCE.apply(hs[pos-1], ids[pos], model.lm_head.weight,
                                              model.config.final_logit_softcapping, 64)))
        bp = example.get('protocol_positions', [])
        for start in range(0, len(bp), 64):
            pp = torch.tensor(bp[start:start+64], device=device)
            z = model.lm_head(hs[pp-1]).float()
            cap = model.config.final_logit_softcapping
            if cap: z = torch.tanh(z/cap)*cap
            boundary_nll.extend(F.cross_entropy(z, ids[pp], reduction='none').cpu().tolist())
    return {'losses':losses, 'mean':sum(losses)/len(losses), 'boundary_nll':boundary_nll,
            'boundary_mean':sum(boundary_nll)/len(boundary_nll) if boundary_nll else None}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-windows", type=int, default=0, help="0 = all training windows")
    ap.add_argument("--minutes", type=float, default=200)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=0, help="0 = rank")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=20261105)
    ap.add_argument("--protocol-weight", type=float, default=0.0)
    ap.add_argument("--protocol-select", action="store_true")
    args = ap.parse_args()
    started = time.monotonic()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    os.environ["OPUS_WS_CKPT"] = args.model
    os.environ["OPUS_WS_DEVICE"] = "cuda:0"
    scripts = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(scripts), str(scripts / "opus_ws")]
    from load_e2b import load
    from train_qlora import attach_lora, build_example, export_adapter
    from transformers import AutoTokenizer
    import transformers
    tok = AutoTokenizer.from_pretrained(args.model)
    response_end = tok.convert_tokens_to_ids('<tool_response|>')
    channel_open = tok.convert_tokens_to_ids('<|channel>')
    rows = [json.loads(line) for line in Path(args.data).read_text().splitlines()]
    examples = {"train": [], "validation": []}
    skipped_truncated = []
    for row in rows:
        ids, flags, truncated = build_example(tok, row, 8192)
        if truncated:
            skipped_truncated.append(row["id"])
            continue
        positions = [i for i, f in enumerate(flags) if i and f]
        if positions:
            examples[row["split"]].append({"id": row["id"], "ids": ids,
                "positions": positions, "source": row["source"],
                "protocol_positions": [p for p in boundary_positions(ids,response_end,channel_open) if flags[p]]})
    random.Random(args.seed).shuffle(examples["train"])
    if args.max_windows:
        examples["train"] = examples["train"][:args.max_windows]
    examples["validation"] = sorted(examples["validation"], key=lambda r: r["id"])[:6]
    assert examples["train"] and examples["validation"]
    alpha = args.alpha or args.rank
    alpha = int(alpha) if float(alpha).is_integer() else alpha
    write_json(out / "selection.json", {**{k: [r["id"] for r in v] for k, v in examples.items()},
                                        "skipped_truncated": skipped_truncated})
    print("examples", {k: len(v) for k, v in examples.items()}, "skipped_truncated", len(skipped_truncated), flush=True)
    model = load(device="cuda:0", dtype=torch.bfloat16)
    for param in model.parameters():
        param.requires_grad_(False)
    loras = attach_lora(model, args.rank, alpha, 0.0)
    params = [p for module in loras.values() for p in (module.A, module.B)]
    assert loras and all(p.device.type == "cuda" for p in params)
    base_id = "google/gemma-4-e4b-it-qat-w4a16-ct"
    model.eval()
    statistics_before = validation_statistics(model, examples['validation'], 'cuda:0')
    val_before = statistics_before['losses']
    if args.protocol_weight or args.protocol_select:
        assert statistics_before['boundary_nll'], 'No supervised continuation boundaries'
    # Verify zero-B adapter really preserves the forward operation.
    assert all(torch.count_nonzero(m.B) == 0 for m in loras.values())
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    log = []; accum = 4; completed = 0
    train_start = time.monotonic()
    per_epoch = math.ceil(len(examples["train"]) / accum)
    n_groups = per_epoch * args.epochs
    schedule = []
    for epoch in range(args.epochs):
        order = list(examples["train"])
        random.Random(args.seed + epoch).shuffle(order)
        schedule += [order[g * accum:(g + 1) * accum] for g in range(per_epoch)]
    torch.cuda.reset_peak_memory_stats()
    for group_index in range(n_groups):
        if group_index and time.monotonic() - train_start > args.minutes * 60:
            break
        group = schedule[group_index]
        denominator = sum(len(ex["positions"]) for ex in group)
        opt.zero_grad(set_to_none=True)
        lr = args.lr * min(1.0, (group_index + 1) / 3) * 0.5 * (1 + math.cos(math.pi * group_index / n_groups))
        for param_group in opt.param_groups:
            param_group["lr"] = lr
        for ex in group:
            t0 = time.monotonic()
            ordinary, protocol = loss_components(model, ex, 'cuda:0')
            loss = ordinary + args.protocol_weight * protocol
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite loss")
            (loss * (len(ex["positions"]) / denominator)).backward()
            torch.cuda.synchronize()
            row = {"id": ex["id"], "loss": float(loss.detach()), "tokens": len(ex["ids"]),
                   "targets": len(ex["positions"]), "seconds": time.monotonic() - t0,
                   "task_loss":float(ordinary.detach()), "protocol_loss":float(protocol.detach())}
            log.append(row); completed += 1
            print(json.dumps(row), flush=True)
            del loss, ordinary, protocol
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        if group_index % 5 == 0:
            export_adapter(loras, out / "candidate", args.rank, alpha, 0.0, base_id,
                extra={"completed_windows": completed, "optimizer_steps": group_index + 1})
        print("step", group_index + 1, "gnorm", float(norm), "lr", lr, flush=True)
        write_json(out / "progress.json", {"windows": completed, "log": log})
    export_adapter(loras, out / "candidate", args.rank, alpha, 0.0, base_id,
        extra={"completed_windows": completed, "optimizer_steps": math.ceil(completed / accum)})
    model.gradient_checkpointing_disable(); model.eval()
    selection = []; selected_gain = 1.0
    if args.protocol_select:
        # Select using the exact exported factor precision, before any SWE run.
        original_b = {name:m.B.detach().to(torch.bfloat16).float() for name,m in loras.items()}
        with torch.no_grad():
            for m in loras.values(): m.A.copy_(m.A.to(torch.bfloat16).float())
        for gain in (1.0, 0.5, 0.25):
            with torch.no_grad():
                for name,m in loras.items(): m.B.copy_(original_b[name]*gain)
            stats = validation_statistics(model, examples['validation'], 'cuda:0')
            acceptable = protocol_guard(statistics_before['boundary_nll'],stats['boundary_nll'])
            selection.append({'gain':gain, 'statistics':stats,
                              'protocol_guard_passed':acceptable,
                              'nll_improves':stats['mean'] < statistics_before['mean']})
            print('PROTOCOL_SELECTION', selection[-1], flush=True)
        eligible = [r for r in selection if r['protocol_guard_passed'] and r['nll_improves']]
        selected = min(eligible,key=lambda r:r['statistics']['mean']) if eligible else None
        selected_gain = selected['gain'] if selected else 0.0
        with torch.no_grad():
            for name,m in loras.items(): m.B.copy_(original_b[name]*selected_gain)
        statistics_after = selected['statistics'] if selected else statistics_before
        export_adapter(loras, out/'candidate',args.rank,alpha,0.0,base_id,
                       extra={'completed_windows':completed,'selected_gain':selected_gain,
                              'protocol_guard_passed':selected is not None})
    else:
        statistics_after = validation_statistics(model,examples['validation'],'cuda:0')
    val_after = statistics_after['losses']
    with torch.no_grad():
        delta = {name: {"frobenius": float((m.B @ m.A).norm()),
                       "base_frobenius": float(m.base.weight.float().norm())} for name, m in loras.items()}
    write_json(out / "weight_deltas.json", delta)
    write_json(out / "report.json", {"completed_windows": completed, "steps": math.ceil(completed / accum),
        "trainable_parameters": sum(p.numel() for p in params), "modules": len(loras),
        "validation_before": val_before, "validation_after": val_after,
        "validation_mean_before": sum(val_before) / len(val_before),
        "validation_mean_after": sum(val_after) / len(val_after),
        "protocol_before":statistics_before, "protocol_after":statistics_after,
        "protocol_selection":selection, "selected_gain":selected_gain,
        "selection_before_swe":True,
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30,
        "seconds": time.monotonic() - started, "args": vars(args), "log": log,
        "data_sha256": hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "scope": "Supervised training and task-disjoint NLL; SWE resolution must be measured separately."})
    assert completed > 0
    assert all(torch.isfinite(p).all() for p in params)
    print("TRAINING_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
