"""Export candidate B as a rank-1 PEFT LoRA on layer-34 down_proj, plus a verification probe.

delta_W = -beta * outer(u, v)   (u in down_proj output space, v in its input space)
LoRA (r=1, alpha=1, s=1):  A = v[None, :],  B = -beta * u[:, None]  => s * B @ A == delta_W exactly.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import torch
from safetensors.torch import save_file, load_file
sys.path.insert(0, str(Path(__file__).parent))
from probe_escape import tok, build, escape_pairs, ROOT
from build_edit_bc import OUT as DIRS, TRACE

import os
_ncfg = json.loads((Path(os.environ.get('OPUS_WS_CKPT', ROOT / 'models/weight_space_e2b/qat_v2')) / 'config.json').read_text())['text_config']
LAYER = int(os.environ.get('OPUS_WS_LAYER', -1)) % _ncfg['num_hidden_layers']
MODULE = f'model.language_model.layers.{LAYER}.mlp.down_proj'
BASE_ID = os.environ.get('OPUS_WS_BASE_ID', 'google/gemma-4/other/gemma-4-e2b-it-qat-w4a16-ct/2')

ap = argparse.ArgumentParser()
ap.add_argument('--beta', type=float, required=True)
ap.add_argument('--name', default=None)
a = ap.parse_args()
name = a.name or f'edit_b{os.environ.get("OPUS_WS_TAG", "")}_beta{a.beta:g}'
out = ROOT / 'outputs/opus_ws/adapters' / name
assert not out.exists(), out
out.mkdir(parents=True)
d = torch.load(DIRS / 'directions.pt')
u, v = d['u_ff'].float(), d['v_act'].float()
A = v[None, :].contiguous()
B = (-a.beta * u[:, None]).contiguous()
dW = -a.beta * torch.outer(u, v)
assert torch.allclose(B @ A, dW, atol=1e-6)
pre = 'base_model.model.' + MODULE
save_file({pre + '.lora_A.weight': A.to(torch.bfloat16), pre + '.lora_B.weight': B.to(torch.bfloat16)}, str(out / 'adapter_model.safetensors'))
L = load_file(str(out / 'adapter_model.safetensors'))
bf_err = ((L[pre + '.lora_B.weight'].float() @ L[pre + '.lora_A.weight'].float() - dW).norm() / dW.norm()).item()
cfg = {'base_model_name_or_path': BASE_ID, 'peft_type': 'LORA',
       'task_type': 'CAUSAL_LM', 'r': 1, 'lora_alpha': 1, 'lora_dropout': 0.0, 'bias': 'none', 'inference_mode': True,
       'target_modules': [MODULE], 'fan_in_fan_out': False, 'modules_to_save': None, 'use_dora': False, 'use_rslora': False}
(out / 'adapter_config.json').write_text(json.dumps(cfg, indent=2))
sha = hashlib.sha256((out / 'adapter_model.safetensors').read_bytes()).hexdigest()
manifest = {'name': name, 'module': MODULE, 'formula': 'dW = -beta * outer(u, v); A=v, B=-beta*u, r=1, alpha=1',
            'beta': a.beta, 'u': 'unit((g_final * mean_pairs(E[esc]-E[twin])) / g_post_ffn_norm(L34))',
            'v': 'unit(mean down_proj input at escaped-quote targets - mean elsewhere), rich_2725 step 5',
            'shape': list(dW.shape), 'delta_frobenius': dW.norm().item(), 'bf16_factor_relative_error': bf_err,
            'adapter_sha256': sha, 'gradient_free': True, 'reversal': 'unload adapter; base untouched'}
(out / 'edit_manifest.json').write_text(json.dumps(manifest, indent=2))
# Verification probe: teacher-forced prompt for rich_2725 step 5 (official stack: prompt_logprobs)
prompt, cont = build(TRACE, 5)
n0 = len(tok(prompt, add_special_tokens=False)['input_ids'])
ids = tok(prompt + cont, add_special_tokens=False)['input_ids']
pairs = escape_pairs()
esc = [i for i in range(n0, len(ids)) if ids[i] in pairs]
(out / 'probe.json').write_text(json.dumps({'token_ids': ids, 'n_prompt': n0, 'escaped_positions': esc,
                                            'twins': {str(i): pairs[ids[i]] for i in esc}}))
print(json.dumps(manifest, indent=1))
