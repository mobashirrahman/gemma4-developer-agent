"""Teacher-forced probe of E2B's escaped-quote choice inside tool-call string arguments.

For each position where the model emitted an escaped-quote token (e.g. ' \\"') inside a
<|"|>...<|"|> argument, measure logit(escaped) - logit(plain twin) and decompose that
margin into direct contributions of every residual write (embeddings, each layer's
attention heads, MLP, per-layer-input branch), carrying Gemma 4's downstream
layer_scalar products and linearising the final RMSNorm at that position.
Model execution: yes (forward passes only; no gradients).
"""
import json, sys, argparse
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
from load_e2b import load, CKPT
from rebuild_prompt import tool_schemas, messages
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
tok = AutoTokenizer.from_pretrained(CKPT)
VOCAB = tok.get_vocab()


def escape_pairs():
    """token id with backslash-quote -> id of the same string with the backslash removed."""
    pairs = {}
    for t, i in VOCAB.items():
        if '\\"' in t and '\\\\' not in t:
            twin = t.replace('\\"', '"')
            if twin in VOCAB:
                pairs[i] = VOCAB[twin]
    return pairs


def render_call(name, args):
    body = ','.join(f'{k}:<|"|>{v}<|"|>' for k, v in args.items())
    return f'<|tool_call>call:{name}{{{body}}}<tool_call|>'


def build(trace_path, step_id):
    trace = json.loads(Path(trace_path).read_text())
    msgs = messages(trace, step_id)
    prompt = tok.apply_chat_template(msgs, tools=tool_schemas(), add_generation_prompt=True,
                                     tokenize=False, enable_thinking=True)
    step = next(s for s in trace['steps'] if s['step_id'] == step_id)
    c = step['tool_calls'][0]
    cont = (step.get('message') or '') + render_call(c['function_name'], c['arguments'])
    return prompt, cont


def run(model, prompt, cont, pairs, top=12):
    p_ids = tok(prompt, add_special_tokens=False)['input_ids']
    c_ids = tok(cont, add_special_tokens=False)['input_ids']
    ids = torch.tensor([p_ids + c_ids], device=model.device)
    lm = model.model
    L = len(lm.layers)
    S = len(p_ids) - 1
    caps = {}
    hooks = []
    for li, layer in enumerate(lm.layers):
        for nm in ('post_attention_layernorm', 'post_feedforward_layernorm', 'post_per_layer_input_norm'):
            hooks.append(getattr(layer, nm).register_forward_hook(
                lambda m, i, o, k=(li, nm): caps.__setitem__(k, o.detach()[0, S:])))
        # per-head inputs to o_proj
        hooks.append(layer.self_attn.o_proj.register_forward_hook(
            lambda m, i, o, li=li: caps.__setitem__((li, 'o_in'), i[0].detach()[0, S:])))
    hooks.append(lm.layers[0].register_forward_pre_hook(
        lambda m, a, kw: caps.__setitem__('embed', (a[0] if a else kw['hidden_states']).detach()[0, S:]), with_kwargs=True))
    hooks.append(lm.norm.register_forward_hook(lambda m, i, o: caps.__setitem__('final_in', i[0].detach()[0, S:])))
    with torch.no_grad():
        hs = lm(input_ids=ids, use_cache=False).last_hidden_state[0, S:]
        logits = model.lm_head(hs).float()
        sc = model.config.final_logit_softcapping
        logits = torch.tanh(logits / sc) * sc if sc else logits
    for h in hooks:
        h.remove()
    n0 = len(p_ids)
    # positions t (predicting token t+1) where the emitted next token is escaped
    rows = []
    scal = torch.tensor([float(l.layer_scalar) for l in lm.layers], device=model.device)
    down = torch.ones(L + 1, device=model.device)
    for li in range(L - 1, -1, -1):
        down[li] = down[li + 1] * scal[li]
    E = model.lm_head.weight.float()
    g = lm.norm.weight.float()
    cfg = model.config
    for t in range(n0 - 1, ids.shape[1] - 1):
        nxt = ids[0, t + 1].item()
        if nxt not in pairs:
            continue
        twin = pairs[nxt]
        h = caps['final_in'][t - S].float()
        rms = h.pow(2).mean().add(cfg.rms_norm_eps).sqrt()
        # Gemma4 RMSNorm scales by weight (check with_scale semantics below)
        d = (E[nxt] - E[twin]) * lm.norm.weight.float() if lm.norm.weight is not None else (E[nxt] - E[twin])
        contrib = {'embed': (caps['embed'][t - S].float() * down[0]) @ d / rms}
        for li in range(L):
            for nm, short in (('post_attention_layernorm', 'attn'), ('post_feedforward_layernorm', 'mlp'),
                              ('post_per_layer_input_norm', 'ple')):
                contrib[f'L{li}.{short}'] = (caps[(li, nm)][t - S].float() * down[li]) @ d / rms
        recon = sum(contrib.values())
        z = logits[t - S]
        sc = cfg.final_logit_softcapping
        zraw = torch.atanh((z / sc).clamp(-0.999999, 0.999999)) * sc if sc else z
        rows.append({'pos': t - n0, 'token': tok.decode([nxt]), 'twin': tok.decode([twin]),
                     'p_escaped': torch.softmax(z, -1)[nxt].item(), 'p_twin': torch.softmax(z, -1)[twin].item(),
                     'margin_raw': (zraw[nxt] - zraw[twin]).item(), 'dla_sum': recon.item(),
                     'top': sorted(((k, round(v.item(), 3)) for k, v in contrib.items()), key=lambda kv: -abs(kv[1]))[:top]})
    return rows, caps, (n0, ids, S)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--trace', default=str(ROOT / 'outputs/opus_ws/astra_calib_v2/weight_space_e2b/inference/unchanged/traces/trace_rich_2725.json'))
    ap.add_argument('--step', type=int, default=5)
    ap.add_argument('--out', default=str(ROOT / 'outputs/opus_ws/probe_rich_2725_s5.json'))
    a = ap.parse_args()
    pairs = escape_pairs()
    print('escape pairs', len(pairs))
    prompt, cont = build(a.trace, a.step)
    print('prompt tokens', len(tok(prompt, add_special_tokens=False)['input_ids']))
    print(prompt[-600:])
    model = load()
    rows, _, _ = run(model, prompt, cont, pairs)
    Path(a.out).write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(r['pos'], repr(r['token']), repr(r['twin']), f"p_esc={r['p_escaped']:.3f} p_twin={r['p_twin']:.3f} m={r['margin_raw']:.2f} dla={r['dla_sum']:.2f}")
    print('TOP of first:', rows[0]['top'] if rows else None)
