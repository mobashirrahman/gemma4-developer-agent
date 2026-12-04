"""Candidate A: closed-form rank-1 edit of layer-34 down_proj that pushes escaped-quote
tokens (' \\"', '\\":', ...) toward their plain twins (' "', '":', ...).

dW = -beta * u e_n^T, u = unit( (g_final * D) / g_ff ), D = frequency-weighted mean of
(E[esc] - E[twin]) over escape pairs, n = the most constant-activation input neuron of
L34 down_proj (acts as a bias). beta is set from a logged sweep on cached activations
(everything after the L34 MLP input is position-wise, so the sweep is exact).
No gradients, no optimizer.
"""
import json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
from load_e2b import load
from probe_escape import tok, escape_pairs, build, ROOT

LI = 34
OUT = ROOT / 'outputs/opus_ws/edit_a'
OUT.mkdir(parents=True, exist_ok=True)


def capture(model, prompt, cont, keep_from):
    """Cache L34 pre-MLP residual, down_proj input and per-layer input at positions >= keep_from."""
    lm = model.model; layer = lm.layers[LI]; c = {}
    ids = torch.tensor([tok(prompt + cont, add_special_tokens=False)['input_ids']])
    hs = [layer.pre_feedforward_layernorm.register_forward_hook(lambda m, i, o: c.__setitem__('resid', i[0][0, keep_from:].clone())),
          layer.mlp.down_proj.register_forward_hook(lambda m, i, o: c.__setitem__('act', i[0][0, keep_from:].clone())),
          layer.per_layer_input_gate.register_forward_hook(lambda m, i, o: c.__setitem__('ple_in_h', i[0][0, keep_from:].clone()))]
    pli = {}
    orig = layer.forward
    def fwd(*a, **kw):
        pli['x'] = kw.get('per_layer_input', a[1] if len(a) > 1 else None)[0, keep_from:].clone()
        return orig(*a, **kw)
    layer.forward = fwd
    with torch.no_grad():
        lm(input_ids=ids, use_cache=False)
    layer.forward = orig
    for h in hs: h.remove()
    c['pli'] = pli['x']; c['ids'] = ids[0, keep_from:]
    return c


def tail(model, c, dW=None):
    """Exact recomputation of L34 MLP + post-norm + PLE branch + scalar + final norm + head."""
    layer = model.model.layers[LI]
    with torch.no_grad():
        resid = c['resid']
        y = layer.mlp(layer.pre_feedforward_layernorm(resid))
        if dW is not None:
            y = y + c['act'] @ dW.T
        h = resid + layer.post_feedforward_layernorm(y)
        r = h
        g = layer.act_fn(layer.per_layer_input_gate(h)) * c['pli']
        h = r + layer.post_per_layer_input_norm(layer.per_layer_projection(g))
        h = h * layer.layer_scalar
        z = model.lm_head(model.model.norm(h)).float()
        sc = model.config.final_logit_softcapping
        return torch.tanh(z / sc) * sc


if __name__ == '__main__':
    model = load()
    pairs = escape_pairs()
    trace = ROOT / 'outputs/opus_ws/astra_calib_v2/weight_space_e2b/inference/unchanged/traces/trace_rich_2725.json'
    prompt, cont = build(trace, 5)
    n0 = len(tok(prompt, add_special_tokens=False)['input_ids'])
    c = capture(model, prompt, cont, n0 - 1)
    torch.save(c, OUT / 'cache_rich2725_s5.pt')
    # sanity: tail() reproduces the full-model logits
    base = tail(model, c)
    tgt = c['ids'][1:]
    esc_pos = [t for t in range(len(tgt)) if tgt[t].item() in pairs]
    print('escaped targets', len(esc_pos), 'of', len(tgt))
    # direction
    E = model.lm_head.weight.float(); gF = model.model.norm.weight.float()
    gff = model.model.layers[LI].post_feedforward_layernorm.weight.float()
    freq = {}
    for t in esc_pos: freq[tgt[t].item()] = freq.get(tgt[t].item(), 0) + 1
    D = sum(freq.get(e, 0) + 1 for e in pairs) and sum((freq.get(e, 0) + 1) * (E[e] - E[w]) for e, w in pairs.items())
    u = (gF * D) / gff
    u = u / u.norm()
    # most constant down_proj input neuron (high |mean|/std, over all cached positions)
    a = c['act'].float()
    score = a.mean(0).abs() / (a.std(0) + 1e-6)
    n = int(score.argmax()); sign = float(torch.sign(a[:, n].mean()))
    print('bias neuron', n, 'mean', a[:, n].mean().item(), 'std', a[:, n].std().item(), 'score', score[n].item())
    e = torch.zeros(a.shape[1]); e[n] = 1.0
    plain_pos = [t for t in range(len(tgt)) if t not in esc_pos]
    logp0 = torch.log_softmax(base[:-1], -1)
    rows = []
    for beta in [0, 2, 5, 10, 20, 40, 80]:
        dW = -beta * sign * torch.outer(u, e)
        z = tail(model, c, dW)[:-1]
        logp = torch.log_softmax(z, -1)
        m = [(z[t, tgt[t]] - z[t, pairs[tgt[t].item()]]).item() for t in esc_pos]
        kl = (logp0[plain_pos].exp() * (logp0[plain_pos] - logp[plain_pos])).sum(-1)
        top1 = (logp[plain_pos].argmax(-1) == logp0[plain_pos].argmax(-1)).float().mean().item()
        rows.append({'beta': beta, 'esc_margin_mean': sum(m) / len(m), 'esc_flipped_frac': sum(x < 0 for x in m) / len(m),
                     'plain_kl_mean': kl.mean().item(), 'plain_kl_max': kl.max().item(), 'plain_top1_agree': top1})
        print(rows[-1])
    json.dump({'neuron': n, 'sign': sign, 'sweep': rows, 'n_esc': len(esc_pos), 'n_plain': len(plain_pos)},
              open(OUT / 'sweep_rich2725_s5.json', 'w'), indent=1)
    torch.save({'u': u, 'neuron': n, 'sign': sign}, OUT / 'direction.pt')
