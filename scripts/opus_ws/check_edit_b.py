"""Fine beta sweep for candidate B and listing of every non-escape top-1 change."""
import json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
from load_e2b import load
from probe_escape import tok, escape_pairs, ROOT
from build_edit_bc import capture, tail, metrics, OUT

model = load(); pairs = escape_pairs()
d = torch.load(OUT / 'directions.pt')
caches = {}
for s in (5, 6, 8):
    p = OUT / f'cache_s{s}.pt'
    caches[s] = torch.load(p) if p.exists() else capture(model, s)
    torch.save(caches[s], p)
bases = {s: tail(model, c) for s, c in caches.items()}
res = {}
for beta in (0.5, 0.75, 1.0, 1.25, 1.5):
    dW = -beta * torch.outer(d['u_ff'], d['v_act'])
    res[beta] = {s: metrics(model, caches[s], bases[s], pairs, dWd=dW) for s in caches}
    print(beta, {s: (round(x['esc_flipped'], 3), round(x['other_top1_agree'], 4), round(x['other_kl_mean'], 4)) for s, x in res[beta].items()})
    changes = []
    for s, c in caches.items():
        z = tail(model, c, dWd=dW)[:-1]; z0 = bases[s][:-1]; tgt = c['ids'][1:]
        for t in range(len(tgt)):
            if tgt[t].item() in pairs: continue
            a, b = z0[t].argmax().item(), z[t].argmax().item()
            if a != b:
                ctx = tok.decode(c['ids'][max(0, t - 8):t + 1])
                changes.append((s, t, ctx[-50:], tok.decode([a]), tok.decode([b]), tok.decode([tgt[t].item()])))
    res[beta]['changes'] = changes
    for ch in changes[:40]: print('   ', ch)
json.dump({str(k): v for k, v in res.items()}, open(OUT / 'fine_sweep.json', 'w'), indent=1, default=str)
