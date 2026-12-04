"""Inspect raw QAT tensors; structural findings are not causal explanations."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import torch
from safetensors import safe_open


def audit(folder):
    config = json.loads((folder / "config.json").read_text())
    text = config["text_config"]
    quant = config["quantization_config"]["config_groups"]["group_0"]["weights"]
    group = quant["group_size"]
    errors = []; rows = []; floats = []; counts = Counter(); tied_head_equal = None
    with safe_open(folder / "model.safetensors", framework="pt") as src:
        keys = set(src.keys())
        if text.get('tie_word_embeddings') and 'lm_head.weight' in keys:
            head = src.get_slice('lm_head.weight')
            embedding = src.get_slice('model.language_model.embed_tokens.weight')
            tied_head_equal = head.get_shape() == embedding.get_shape() and all(
                torch.equal(head[i:i+1024], embedding[i:i+1024])
                for i in range(0, head.get_shape()[0], 1024))
        for key in sorted(keys):
            if not key.startswith("model.language_model."):
                continue
            sl = src.get_slice(key)
            counts[sl.get_dtype()] += math.prod(sl.get_shape())
            if key.endswith(".weight_packed"):
                prefix = key.removesuffix(".weight_packed")
                shape = src.get_tensor(prefix + ".weight_shape").tolist()
                scale = src.get_tensor(prefix + ".weight_scale").float()
                expected = [shape[0], math.ceil(shape[1] / 8)]
                if sl.get_shape() != expected:
                    errors.append({"key": key, "error": "packed shape", "expected": expected})
                if list(scale.shape) != [shape[0], math.ceil(shape[1] / group)]:
                    errors.append({"key": key, "error": "scale shape"})
                valid = bool(torch.isfinite(scale).all() and (scale > 0).all())
                if not valid:
                    errors.append({"key": key, "error": "nonpositive or nonfinite scales"})
                rows.append({"name": prefix, "shape": shape, "parameters": math.prod(shape),
                             "scale_min": float(scale.min()), "scale_max": float(scale.max()),
                             "scale_mean": float(scale.mean()), "scale_valid": valid})
            elif sl.get_dtype() in ("BF16", "F16", "F32") and not key.endswith(".weight_scale"):
                # Scan large embedding tables in slices, with bounded temporary memory.
                shape = sl.get_shape(); n = math.prod(shape); sumsq = 0.0; nonfinite = 0; zeros = 0
                if not shape:
                    chunks = [src.get_tensor(key).reshape(1)]
                else:
                    stride = max(1, 1_000_000 // max(1, math.prod(shape[1:])))
                    chunks = (sl[i:i + stride] for i in range(0, shape[0], stride))
                for chunk in chunks:
                    x = chunk.float()
                    nonfinite += int((~torch.isfinite(x)).sum())
                    zeros += int((x == 0).sum())
                    sumsq += float(x.square().sum(dtype=torch.float64))
                row = {"name": key, "shape": shape, "parameters": n, "nonfinite": nonfinite,
                       "zero_fraction": zeros / n, "rms": math.sqrt(sumsq / n)}
                floats.append(row)
                if nonfinite:
                    errors.append({"key": key, "error": "nonfinite values", "count": nonfinite})
    digest = hashlib.sha256()
    with (folder / "model.safetensors").open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 * 2**20), b""):
            digest.update(chunk)
    return {"checkpoint": str(folder), "weights_sha256": digest.hexdigest(),
        "config_sha256": hashlib.sha256((folder / "config.json").read_bytes()).hexdigest(),
        "file_bytes": (folder / "model.safetensors").stat().st_size,
        "architecture": {k: text[k] for k in ("hidden_size", "num_hidden_layers", "intermediate_size",
            "num_kv_shared_layers", "hidden_size_per_layer_input", "vocab_size", "final_logit_softcapping")},
        "quantization": quant, "stored_text_elements_by_dtype": dict(counts),
        "dequantized_linear_parameters": sum(r["parameters"] for r in rows),
        "floating_parameters": sum(r["parameters"] for r in floats),
        "tied_head_equal_to_embedding": tied_head_equal,
        "errors": errors, "linears": rows, "floating_tensors": floats,
        "interpretation": "Checks layout, scales and finiteness. Does not prove semantics, correct quantization, or SWE ability."}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True); args = ap.parse_args()
    torch.set_num_threads(4)
    report = audit(args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("linears", "floating_tensors")}, indent=2))
