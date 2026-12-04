"""Candidates B/C: gated rank-1 edits at layer 34 (closed form, no gradients).

B: down_proj  dW = -beta * u_ff  v^T,  v = unit(mean act[esc] - mean act[other]) of down_proj input
C: o_proj     dW = -beta * u_att v^T,  v = same statistic on o_proj input (concatenated heads)
u_* = unit((g_final * D) / g_post_norm), D = mean_{pairs}(E[esc]-E[twin]).
Calibrate on step 5 (first failed edit_file); validate on steps 6 and 8 (held out).
Everything after L34 o_proj input is position-wise -> exact cached recomputation.
"""
import json, os, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
from load_e2b import load
from probe_escape import tok, escape_pairs, build, ROOT

BETAS = [float(x) for x in os.environ.get('OPUS_WS_BETAS', '0,1,2,4,8,16,32').split(',')]
LI = int(os.environ.get('OPUS_WS_LAYER', -1))  # default: last decoder layer
OUT = ROOT / ('outputs/opus_ws/edit_bc' + os.environ.get('OPUS_WS_TAG', '')); OUT.mkdir(parents=True, exist_ok=True)
TRACE = ROOT / 'outputs/opus_ws/astra_calib_v2/weight_space_e2b/inference/unchanged/traces/trace_rich_2725.json'


def capture(model, step):
    prompt, cont = build(TRACE, step)
    n0 = len(tok(prompt, add_special_tokens=False)['input_ids']); k = n0 - 1
    ids = torch.tensor([tok(prompt + cont, add_special_tokens=False)['input_ids']], device=model.device)
    L = model.model.layers[LI]; c = {}
    hs = [L.register_forward_pre_hook(lambda m, a, kw: c.update(x=kw['hidden_states'][0, k:].clone() if 'hidden_states' in kw else a[0][0, k:].clone(),
                                                                pli=(kw.get('per_layer_input') if kw.get('per_layer_input') is not None else a[1])[0, k:].clone()), with_kwargs=True),
          L.self_attn.o_proj.register_forward_hook(lambda m, i, o: c.update(o_in=i[0][0, k:].clone())),
          L.mlp.down_proj.register_forward_hook(lambda m, i, o: c.update(act=i[0][0, k:].clone()))]
    with torch.no_grad():
        model.model(input_ids=ids, use_cache=False)
    for h in hs: h.remove()
    c['ids'] = ids[0, k:]
    return {k2: v.cpu() for k2, v in c.items()}


def tail(model, c, dWo=None, dWd=None):
    L = model.model.layers[LI]
    dev = model.device; c = {k: v.to(dev) for k, v in c.items()}
    dt = c['act'].dtype
    dWo = None if dWo is None else dWo.to(dev, dt); dWd = None if dWd is None else dWd.to(dev, dt)
    with torch.no_grad():
        a = L.self_attn.o_proj(c['o_in'])
        if dWo is not None: a = a + c['o_in'] @ dWo.T
        h = c['x'] + L.post_attention_layernorm(a)
        hn = L.pre_feedforward_layernorm(h)
        act = L.mlp.act_fn(L.mlp.gate_proj(hn)) * L.mlp.up_proj(hn)
        y = L.mlp.down_proj(act)
        if dWd is not None: y = y + act @ dWd.T
        h = h + L.post_feedforward_layernorm(y)
        g = L.act_fn(L.per_layer_input_gate(h)) * c['pli']
        h = (h + L.post_per_layer_input_norm(L.per_layer_projection(g))) * L.layer_scalar
        z = model.lm_head(model.model.norm(h)).float(); sc = model.config.final_logit_softcapping
        return torch.tanh(z / sc) * sc


def metrics(model, c, base, pairs, chunk=256, **dw):
    """Chunked over positions so full-vocab logits never exceed chunk x vocab (base is ignored; recomputed)."""
    tgt_all = c['ids'][1:]; n = len(tgt_all)
    m, kls, agree = [], [], []
    for i in range(0, n, chunk):
        sl = {k: v[i:i + chunk] for k, v in c.items()}
        z0, z = tail(model, sl), tail(model, sl, **dw)
        tgt = tgt_all[i:i + chunk]; L = min(len(tgt), z.shape[0])
        lp0, lp = torch.log_softmax(z0[:L], -1), torch.log_softmax(z[:L], -1)
        for t in range(L):
            tt = tgt[t].item()
            if tt in pairs:
                m.append((z[t, tt] - z[t, pairs[tt]]).item())
            else:
                kls.append((lp0[t].exp() * (lp0[t] - lp[t])).sum().item()); agree.append(lp0[t].argmax().item() == lp[t].argmax().item())
        del z0, z, lp0, lp
    kl = torch.tensor(kls)
    return {'n_esc': len(m), 'esc_margin_mean': sum(m) / max(len(m), 1), 'esc_flipped': sum(x < 0 for x in m) / max(len(m), 1),
            'other_kl_mean': kl.mean().item(), 'other_kl_p99': kl.quantile(.99).item(), 'other_top1_agree': sum(agree) / len(agree)}


if __name__ == '__main__':
    model = load(); pairs = escape_pairs()
    LI = LI % len(model.model.layers)
    caches = {}
    for s in (5, 6, 8):
        p = OUT / f'cache_s{s}.pt'
        caches[s] = torch.load(p) if p.exists() else capture(model, s)
        torch.save(caches[s], p)
    E = model.lm_head.weight.float(); gF = model.model.norm.weight.float(); L = model.model.layers[LI]
    D = torch.stack([E[e] - E[w] for e, w in pairs.items()]).mean(0)
    u_ff = (gF * D) / L.post_feedforward_layernorm.weight.float(); u_ff /= u_ff.norm()
    u_at = (gF * D) / L.post_attention_layernorm.weight.float(); u_at /= u_at.norm()
    cal = caches[5]; tgt = cal['ids'][1:]
    esc = torch.tensor([tgt[t].item() in pairs for t in range(len(tgt))] + [False])
    vs = {}
    for key in ('act', 'o_in'):
        X = cal[key].float(); v = X[esc].mean(0) - X[~esc].mean(0); v /= v.norm(); v = v.to(cal[key].dtype).float()
        # remove the mean (bias-like) component so the gate is ~0 at ordinary positions:
        # dW x = -beta u (v.x - v.mu_other)  is not linear; instead report selectivity and accept v.x offset
        s_e, s_o = (X[esc] @ v), (X[~esc] @ v)
        print(key, 'gate esc mean %.3f  other mean %.3f  other std %.3f' % (s_e.mean(), s_o.mean(), s_o.std()))
        vs[key] = v
    bases = {s: None for s in caches}
    res = {}
    for name, key, slot, u in [x for x in (('B_down', 'act', 'dWd', u_ff), ('C_oproj', 'o_in', 'dWo', u_at)) if x[0] in os.environ.get('OPUS_WS_ARMS', 'B_down,C_oproj')]:
        for beta in BETAS:
            dW = -beta * torch.outer(u, vs[key])
            r = {s: metrics(model, caches[s], bases[s], pairs, **{slot: dW}) for s in caches}
            res[f'{name}_b{beta}'] = r
            print(name, beta, {s: {k: round(v, 3) for k, v in x.items()} for s, x in r.items()})
    json.dump(res, open(OUT / 'sweep.json', 'w'), indent=1)
    torch.save({'u_ff': u_ff, 'u_at': u_at, 'v_act': vs['act'], 'v_oin': vs['o_in']}, OUT / 'directions.pt')
