"""Local CPU diagnostic loader for the official E2B QAT checkpoint (text decoder only).

Dequantizes CT pack-quantized W4A16 linears with the same math Astra verified bit-exact
against the official compressed_tensors unpack, then loads into transformers Gemma4ForCausalLM.
Never writes to the checkpoint.
"""
import json, os, re, sys
from pathlib import Path
import torch
from safetensors import safe_open

# Override for E4B / 31B: OPUS_WS_CKPT=/path/to/checkpoint ; OPUS_WS_DEVICE=cuda (bf16 by default there)
CKPT = Path(os.environ.get('OPUS_WS_CKPT', Path(__file__).resolve().parents[2] / 'models/weight_space_e2b/qat_v2'))
DEVICE = os.environ.get('OPUS_WS_DEVICE', 'cpu')


def _dequant(src, mod, group):
    packed = src.get_tensor(mod + '.weight_packed').to(torch.int64)
    shape = src.get_tensor(mod + '.weight_shape').tolist()
    scale = src.get_tensor(mod + '.weight_scale').float()
    q = torch.stack([(packed >> (4 * i)) & 15 for i in range(8)], -1).reshape(shape[0], -1)[:, :shape[1]].float() - 8
    return q * scale.repeat_interleave(group, 1)[:, :shape[1]]


class _multi_open:
    """safe_open over one or many safetensors shards (31B is sharded)."""
    def __init__(self, folder):
        self.files = sorted(Path(folder).glob('*.safetensors'))
    def __enter__(self):
        self.h = [safe_open(f, 'pt') for f in self.files]
        self.where = {k: h for h in self.h for k in h.keys()}
        return self
    def __exit__(self, *a):
        pass
    def keys(self):
        return self.where.keys()
    def get_tensor(self, k):
        return self.where[k].get_tensor(k)


def load(dtype=None, device=None):
    device = device or DEVICE
    dtype = dtype or getattr(torch, os.environ['OPUS_WS_DTYPE']) if os.environ.get('OPUS_WS_DTYPE') else dtype or (torch.bfloat16 if device != 'cpu' else torch.float32)
    from transformers import AutoConfig, Gemma4ForCausalLM
    full = json.loads((CKPT / 'config.json').read_text())
    group = full['quantization_config']['config_groups']['group_0']['weights']['group_size']
    cfg = AutoConfig.for_model(**full['text_config'])
    with torch.device('meta'):
        model = Gemma4ForCausalLM(cfg)
    want = model.state_dict().keys()
    sd = {}
    with _multi_open(CKPT) as src:
        keys = set(src.keys())
        for k in want:
            ck = k.replace('model.', 'model.language_model.', 1) if k.startswith('model.') else k
            if ck in keys:
                t = src.get_tensor(ck)
                sd[k] = (t if 'embed_tokens_per_layer' in k else t.to(dtype)).to(device)
            elif ck.endswith('.weight') and ck[:-7] + '.weight_packed' in keys:
                sd[k] = _dequant(src, ck[:-7], group).to(dtype).to(device)
            else:
                raise KeyError(k)
    model.load_state_dict(sd, assign=True, strict=True)
    # Non-persistent buffers stay on meta; rebuild them on CPU.
    for emb in (model.model.embed_tokens, model.model.embed_tokens_per_layer):
        emb.embed_scale = torch.tensor(emb.scalar_embed_scale, device=device)
    model.model.rotary_emb = type(model.model.rotary_emb)(cfg).to(device)
    # Per-layer embedding table stays bf16 (exact checkpoint values, 4.7 GB); upcast lookups.
    if getattr(model.model, 'embed_tokens_per_layer', None) is not None:
        model.model.embed_tokens_per_layer.register_forward_hook(lambda m, i, o: o.to(dtype))
    model.config._attn_implementation = 'sdpa'
    model.tie_weights() if cfg.tie_word_embeddings else None
    return model.eval()


if __name__ == '__main__':
    import time
    t = time.time(); m = load(); print('loaded', time.time() - t)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(CKPT)
    ids = tok.apply_chat_template([{'role': 'user', 'content': 'Write a python function that adds two numbers.'}],
                                  add_generation_prompt=True, return_tensors='pt', return_dict=True)
    out = m.generate(**ids, max_new_tokens=40, do_sample=False)
    print(repr(tok.decode(out[0, ids['input_ids'].shape[1]:])))
