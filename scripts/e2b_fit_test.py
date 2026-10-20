"""Single/multi-step E2B QLoRA fit test on the local GPU (measurement only).

Loads unsloth/gemma-4-E2B-it in 4-bit according to configs/e2b_pilot.yaml, attaches the
rank-8 language-only LoRA, and runs synthetic sequence steps to measure peak VRAM,
loss finiteness and seconds per step. Synthetic text is a fit probe, not training data.
"""
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import time

from unsloth import FastModel  # Must precede Transformers/TRL imports.
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=1)
    parser.add_argument('--min-free-gb', type=float, default=5.5)
    parser.add_argument('--text-only', action='store_true',
                        help='Load the language model only (skip vision/audio towers)')
    parser.add_argument('--fp32-mix', action='store_true',
                        help='Pass float32_mixed_precision=True to the Unsloth loader')
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / 'configs/e2b_pilot.yaml').read_text())
    report = {'checked_at': datetime.now(timezone.utc).isoformat(), 'config': cfg,
              'text_only': args.text_only, 'fp32_mix': args.fp32_mix,
              'steps_planned': args.steps, 'model_loaded': False, 'training_step_tested': False}
    free, total = torch.cuda.mem_get_info()
    report['gpu_free_bytes_before'] = free
    report['gpu_total_bytes'] = total
    if free < args.min_free_gb * 1024**3:
        report['aborted'] = f'Only {free / 1024**3:.2f} GiB free; below --min-free-gb {args.min_free_gb}.'
        (ROOT / 'research/raw/e2b_fit_test.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2))
        return
    try:
        started = time.monotonic()
        model, tokenizer = FastModel.from_pretrained(
            model_name=cfg['model'],
            max_seq_length=cfg['max_seq_length'],
            dtype=torch.float16,
            load_in_4bit=bool(cfg['load_in_4bit']),
            full_finetuning=bool(cfg['full_finetuning']),
            use_gradient_checkpointing='unsloth',
            text_only=args.text_only,
            float32_mixed_precision=True if args.fp32_mix else None,
        )
        report['load_seconds'] = time.monotonic() - started
        report['model_loaded'] = True
        report['gpu_peak_allocated_after_load'] = torch.cuda.max_memory_allocated()
        model = FastModel.get_peft_model(
            model,
            finetune_vision_layers=bool(cfg['finetune_vision_layers']),
            finetune_language_layers=bool(cfg['finetune_language_layers']),
            finetune_attention_modules=bool(cfg['finetune_attention_modules']),
            finetune_mlp_modules=bool(cfg['finetune_mlp_modules']),
            r=int(cfg['lora_rank']),
            lora_alpha=int(cfg['lora_alpha']),
            lora_dropout=float(cfg['lora_dropout']),
            bias='none',
            random_state=int(cfg['seed']),
        )
        report['trainable_parameters'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        tok = getattr(tokenizer, 'tokenizer', tokenizer)
        text = ('def add(a, b):\n    """Return the sum of a and b."""\n    return a + b\n\n'
                'The verifier checks boundary conditions, exact error strings and types. ') * 8
        batch = tok([text, text], return_tensors='pt', padding='max_length', truncation=True,
                    max_length=int(cfg['max_seq_length']))
        input_ids = batch['input_ids'].cuda()
        attention_mask = batch['attention_mask'].cuda()
        model.train()
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                      lr=float(cfg['learning_rate']))
        torch.cuda.reset_peak_memory_stats()
        losses, step_seconds = [], []
        for i in range(args.steps):
            t0 = time.monotonic()
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
            loss = out.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            losses.append(float(loss.detach()))
            step_seconds.append(time.monotonic() - t0)
        report['training_step_tested'] = True
        report['losses'] = losses
        report['loss_finite'] = all(v == v and abs(v) != float('inf') for v in losses)
        report['step_seconds'] = step_seconds
        report['gpu_peak_allocated_after_steps'] = torch.cuda.max_memory_allocated()
        report['gpu_peak_reserved_after_steps'] = torch.cuda.max_memory_reserved()
    except Exception as exc:  # noqa: BLE001 - report every failure mode for the operator
        report['error'] = f'{type(exc).__name__}: {exc}'
        if torch.cuda.is_available():
            report['gpu_peak_allocated_after_error'] = torch.cuda.max_memory_allocated()
    finally:
        free, total = torch.cuda.mem_get_info()
        report['gpu_free_bytes_after'] = free
        report['total_seconds'] = time.monotonic() - started
        (ROOT / 'research/raw/e2b_fit_test.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
