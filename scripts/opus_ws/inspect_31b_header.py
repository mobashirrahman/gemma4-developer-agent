"""Read a Gemma 4 QAT checkpoint header and selected weight summaries.

Does not dequantize the whole model and does not run a forward pass.  The
purpose is to make the 31B checkpoint inspectable on a machine that cannot hold
it in RAM: tensor names, shapes, dtypes, layer grouping, quantization metadata,
and per-tensor summaries from memory-mapped slices.

Usage:
    python scripts/opus_ws/inspect_31b_header.py --ckpt /path/to/checkpoint
    python scripts/opus_ws/inspect_31b_header.py --ckpt ... --stats
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import struct
from pathlib import Path

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CKPT = ROOT / "models/weight_space_e2b/qat_v2"


def _files(ckpt: Path):
    if ckpt.is_file():
        return [ckpt]
    return sorted(ckpt.glob("*.safetensors"))


def _layer(name: str):
    m = re.search(r"(?:layers|layer)\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def _kind(name: str):
    if name.endswith(".weight_packed"):
        return "packed"
    if name.endswith(".weight_scale"):
        return "scale"
    if name.endswith(".weight_shape"):
        return "shape"
    if name.endswith(".weight_zero_point"):
        return "zero_point"
    return "other"


def _dtype_bytes(dtype: str):
    return {
        "F32": 4,
        "BF16": 2,
        "F16": 2,
        "I32": 4,
        "I64": 8,
        "U8": 1,
        "I8": 1,
        "BOOL": 1,
    }.get(dtype, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--prefix", type=Path, help="safetensors prefix containing the header JSON")
    ap.add_argument("--out", type=Path, default=ROOT / "research/analysis/31b_header.json")
    ap.add_argument("--stats", action="store_true", help="summarise selected tensors")
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()

    files = [] if args.prefix else _files(args.ckpt)
    if not files and not args.prefix:
        raise SystemExit(f"no safetensors under {args.ckpt}")

    config = {}
    cfg_path = (args.ckpt if args.ckpt and args.ckpt.is_dir() else (args.ckpt.parent if args.ckpt else Path("."))) / "config.json"
    if cfg_path.exists():
        config = json.loads(cfg_path.read_text())

    tensors = {}
    if args.prefix:
        raw = args.prefix.read_bytes()
        n = struct.unpack("<Q", raw[:8])[0]
        header = json.loads(raw[8:8 + n])
        for k, v in header.items():
            if k == "__metadata__":
                continue
            tensors[k] = {
                "file": args.prefix.name,
                "shape": list(v["shape"]),
                "dtype": v["dtype"],
                "kind": _kind(k),
                "layer": _layer(k),
            }
    else:
        handles = []
        try:
            for f in files:
                h = safe_open(f, "pt")
                handles.append(h)
                for k in h.keys():
                    sl = h.get_slice(k)
                    tensors[k] = {
                        "file": f.name,
                        "shape": list(sl.get_shape()),
                        "dtype": str(sl.get_dtype()),
                        "kind": _kind(k),
                        "layer": _layer(k),
                    }
        finally:
            for h in handles:
                try:
                    h.__exit__(None, None, None)
                except Exception:
                    pass

    layers = collections.Counter(t["layer"] for t in tensors.values() if t["layer"] is not None)
    kinds = collections.Counter(t["kind"] for t in tensors.values())
    dtypes = collections.Counter(t["dtype"] for t in tensors.values())
    bytes_by_dtype = collections.Counter()
    for t in tensors.values():
        n = 1
        for x in t["shape"]:
            n *= x
        bytes_by_dtype[t["dtype"]] += n * _dtype_bytes(t["dtype"])

    report = {
        "checkpoint": str(args.ckpt),
        "prefix": str(args.prefix) if args.prefix else None,
        "files": [str(f) for f in files],
        "file_bytes": {str(f): f.stat().st_size for f in files},
        "n_tensors": len(tensors),
        "n_layers": len([k for k in layers if k is not None]),
        "layer_tensor_counts": dict(sorted(layers.items())),
        "kinds": dict(kinds),
        "dtypes": dict(dtypes),
        "bytes_by_dtype": dict(bytes_by_dtype),
        "quantization_config": config.get("quantization_config"),
        "text_config_keys": sorted((config.get("text_config") or {}).keys()),
        "tensor_index": tensors,
    }

    if args.stats and not args.prefix:
        stats = {}
        # These are small tensors or narrow slices; never load the packed weights.
        candidates = [
            k for k in tensors
            if k.endswith((".input_layernorm.weight", ".post_attention_layernorm.weight",
                           ".pre_feedforward_layernorm.weight", ".post_feedforward_layernorm.weight",
                           ".q_norm.weight", ".k_norm.weight"))
        ]
        handles = [safe_open(f, "pt") for f in files]
        where = {k: h for h in handles for k in h.keys()}
        for k in candidates:
            t = where[k].get_tensor(k).float()
            stats[k] = {
                "shape": list(t.shape),
                "mean": float(t.mean()),
                "std": float(t.std()),
                "min": float(t.min()),
                "max": float(t.max()),
                "nonzero": int(torch.count_nonzero(t)),
            }
        # Quantisation scales for a few representative MLP output projections.
        scale_keys = [k for k in tensors if k.endswith(".mlp.down_proj.weight_scale")]
        for k in scale_keys[-4:]:
            t = where[k].get_tensor(k).float()
            stats[k] = {
                "shape": list(t.shape),
                "mean": float(t.mean()),
                "std": float(t.std()),
                "min": float(t.min()),
                "max": float(t.max()),
                "p99": float(torch.quantile(t.flatten(), 0.99)),
            }
        for h in handles:
            try:
                h.__exit__(None, None, None)
            except Exception:
                pass
        report["weight_stats"] = stats

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(f"wrote {args.out}")
    print(f"files={len(files)} tensors={len(tensors)} layers={report['n_layers']}")
    print("kinds:", dict(kinds))
    print("dtypes:", dict(dtypes))
    print("first tensors:")
    for k in list(tensors)[: args.top]:
        t = tensors[k]
        print(f"  {k:70} {str(t['shape']):20} {t['dtype']:5} {t['kind']}")


if __name__ == "__main__":
    main()
