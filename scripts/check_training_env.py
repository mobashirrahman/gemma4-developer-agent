"""Check the isolated training stack and a small CUDA operation; never load a model."""
import importlib.metadata
import json
from datetime import datetime, timezone
from pathlib import Path

from unsloth import FastModel  # Must precede Transformers/TRL imports.
import torch
from transformers import Gemma4ForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
report = {'checked_at': datetime.now(timezone.utc).isoformat(),
          'packages': {n: importlib.metadata.version(n) for n in
                       ['torch', 'torchvision', 'xformers', 'unsloth', 'unsloth_zoo',
                        'transformers', 'trl', 'peft', 'bitsandbytes', 'torchao']},
          'unsloth_import': 'passed', 'gemma4_architecture_import': 'passed',
          'cuda_available': torch.cuda.is_available(), 'cuda_runtime': torch.version.cuda,
          'device': torch.cuda.get_device_name(0), 'capability': list(torch.cuda.get_device_capability(0)),
          'bf16_supported': torch.cuda.is_bf16_supported(), 'model_loaded': False,
          'training_step_tested': False}
x = torch.ones((64, 64), device='cuda', dtype=torch.float16)
y = x @ x
torch.cuda.synchronize()
assert y[0, 0].item() == 64
report['fp16_cuda_matmul'] = 'passed'
free, total = torch.cuda.mem_get_info()
report['gpu_free_bytes'] = free
report['gpu_total_bytes'] = total
(ROOT / 'research/raw/training_environment.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
