"""Stream-quantize a bf16 safetensors checkpoint to a transformers-compatible bitsandbytes NF4 checkpoint.

Tensor by tensor (safetensors mmap -> GPU -> bnb.functional.quantize_4bit -> CPU -> shard writer). Peak memory is one
tensor plus one output shard buffer, so this runs on an 8 GB GPU / small RAM.

On-disk format is what transformers writes for a `load_in_4bit` model (Linear4bit._save_to_state_dict):
  <name>.weight                                  uint8 [numel/2, 1]  packed NF4
  <name>.weight.absmax                           (nested-quantised absmax, uint8)
  <name>.weight.quant_map                        float32[16]
  <name>.weight.nested_absmax                    float32
  <name>.weight.nested_quant_map                 float32[256]
  <name>.weight.quant_state.bitsandbytes__nf4    uint8 json blob
+ quantization_config in config.json. Quantised tensors: 2-D weights of the language-model decoder Linear layers
(q/k/v/o/gate/up/down_proj); everything else (embeddings, norms, vision/audio, scalars) stays as in the source.

  python quantize_nf4_stream.py SRC_DIR DST_DIR [--shard-gb 4.5] [--device cuda]
"""
import argparse
import gc
import json
import re
import shutil
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

import bitsandbytes as bnb

PROJ = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
QRE = re.compile(r'(?:^|\.)language_model\.(?:model\.)?layers\.\d+\.(?:self_attn|mlp)\.(' + '|'.join(PROJ) + r')\.weight$')
SKIP = ['vision_tower', 'embed_vision', 'audio_tower', 'embed_audio', 'multi_modal_projector', 'lm_head']


_DT = {'BF16': torch.bfloat16, 'F16': torch.float16, 'F32': torch.float32, 'U8': torch.uint8, 'I64': torch.int64,
       'I32': torch.int32, 'BOOL': torch.bool}


def iter_tensors(path):
    """Stream (key, tensor) with pread, no mmap (works under address-space limits and with huge shards)."""
    import os
    import struct
    fd = os.open(path, os.O_RDONLY)
    try:
        n = struct.unpack('<Q', os.pread(fd, 8, 0))[0]
        hdr = json.loads(os.pread(fd, n, 8))
        base = 8 + n
        for k, v in sorted(((k, v) for k, v in hdr.items() if k != '__metadata__'), key=lambda kv: kv[1]['data_offsets'][0]):
            a, b = v['data_offsets']
            buf = bytearray(b - a)
            mv, got = memoryview(buf), 0
            while got < b - a:
                r = os.preadv(fd, [mv[got:]], base + a + got)
                if r <= 0:
                    raise IOError(k)
                got += r
            yield k, torch.frombuffer(buf, dtype=_DT[v['dtype']]).reshape(v['shape']) if b > a else torch.empty(v['shape'], dtype=_DT[v['dtype']])
    finally:
        os.close(fd)


def quant_config_dict():
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=SKIP).to_dict()


def quantize_tensor(w, device):
    """returns {suffix: cpu tensor}, '' is the packed weight itself."""
    w = w.to(device=device, dtype=torch.bfloat16).contiguous()
    packed, qs = bnb.functional.quantize_4bit(w, blocksize=64, compress_statistics=True, quant_type='nf4',
                                              quant_storage=torch.uint8)
    out = {'': packed.cpu().contiguous()}
    for k, v in qs.as_dict(packed=True).items():  # keys are 'absmax', 'quant_map', 'nested_absmax', ..., 'quant_state.bitsandbytes__nf4'
        out['.' + k] = v.cpu().contiguous() if torch.is_tensor(v) else v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('--shard-gb', type=float, default=4.5)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    src, dst = Path(args.src), Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and f.suffix != '.safetensors' and f.name != 'model.safetensors.index.json' and f.name != 'config.json':
            shutil.copy2(f, dst / f.name)
    cfg = json.loads((src / 'config.json').read_text())
    cfg['quantization_config'] = quant_config_dict()
    (dst / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')

    shards = sorted(src.glob('*.safetensors'))
    weight_map, buf, buf_bytes, n_out, total_size = {}, {}, 0, 0, 0
    limit = int(args.shard_gb * 2**30)
    t0 = time.time()
    n_q = n_keep = 0
    tmp_names = []

    def flush():
        nonlocal buf, buf_bytes, n_out
        if not buf:
            return
        name = f'tmp-{n_out:05d}.safetensors'
        save_file(buf, str(dst / name), metadata={'format': 'pt'})
        for k in buf:
            weight_map[k] = name
        tmp_names.append(name)
        n_out += 1
        buf, buf_bytes = {}, 0
        gc.collect()

    for sh in shards:
        if True:
            for key, t in iter_tensors(str(sh)):
                if QRE.search(key) and t.dim() == 2:
                    q = quantize_tensor(t, args.device)
                    for suf, v in q.items():
                        buf[key + suf] = v
                        buf_bytes += v.numel() * v.element_size()
                    n_q += 1
                else:
                    buf[key] = t.contiguous()
                    buf_bytes += t.numel() * t.element_size()
                    n_keep += 1
                if buf_bytes >= limit:
                    flush()
        print(f'{sh.name}: quantised {n_q} kept {n_keep} out_shards {n_out} {time.time() - t0:.0f}s', flush=True)
    flush()
    # rename to final names
    final = {}
    for i, n in enumerate(tmp_names):
        fn = f'model-{i + 1:05d}-of-{len(tmp_names):05d}.safetensors'
        (dst / n).rename(dst / fn)
        final[n] = fn
    weight_map = {k: final[v] for k, v in weight_map.items()}
    total_size = sum((dst / fn).stat().st_size for fn in final.values())
    (dst / 'model.safetensors.index.json').write_text(
        json.dumps({'metadata': {'total_size': total_size}, 'weight_map': weight_map}, indent=2) + '\n')
    print(f'done: {n_q} tensors quantised, {n_keep} kept, {total_size / 2**30:.2f} GiB, {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
