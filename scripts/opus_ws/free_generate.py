"""Let a model (env OPUS_WS_CKPT) freely generate the response at a trace step; report escapes in tool args.
Model execution: yes (greedy generation)."""
import json, sys, time, argparse, re
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
from load_e2b import load, CKPT
from probe_escape import tok, ROOT
from rebuild_prompt import tool_schemas, messages

ap = argparse.ArgumentParser()
ap.add_argument('--trace', default=str(ROOT / 'outputs/opus_ws/astra_calib_v2/weight_space_e2b/inference/unchanged/traces/trace_rich_2725.json'))
ap.add_argument('--step', type=int, default=5); ap.add_argument('--max-new', type=int, default=900)
ap.add_argument('--adapter', default=None, help='edit dir: applies dW=B@A to the named down_proj in-place (reversible)')
ap.add_argument('--out', required=True)
ap.add_argument('--continue-from', default=None, help='previous output json; resume its text')
a = ap.parse_args()
model = load(dtype=torch.bfloat16) if 'e4b' in str(CKPT) else load()
if a.adapter:
    from safetensors.torch import load_file
    t = load_file(str(Path(a.adapter) / 'adapter_model.safetensors'))
    for k in t:
        if k.endswith('lora_A.weight'):
            mod = k.removeprefix('base_model.model.model.language_model.').removesuffix('.lora_A.weight')
            lin = model.model.get_submodule(mod)
            with torch.no_grad():
                lin.weight += (t[k.replace('lora_A', 'lora_B')].float() @ t[k].float()).to(lin.weight.dtype)
            print('applied', mod)
trace = json.loads(Path(a.trace).read_text())
prompt = tok.apply_chat_template(messages(trace, a.step), tools=tool_schemas(), add_generation_prompt=True, tokenize=False, enable_thinking=True)
prev = json.loads(Path(a.continue_from).read_text())['text'] if a.continue_from else ''
ids = tok(prompt + prev, add_special_tokens=False, return_tensors='pt')['input_ids']
t0 = time.time()
with torch.no_grad():
    out = model.generate(input_ids=ids, max_new_tokens=a.max_new, do_sample=False,
                         eos_token_id=[tok.convert_tokens_to_ids(x) for x in ('<tool_call|>', '<turn|>')] + [1])
text = prev + tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False)
calls = re.findall(r'<\|tool_call>call:(\w+)\{(.*?)\}(?:<tool_call\|>|$)', text, re.S)
res = {'ckpt': str(CKPT), 'adapter': a.adapter, 'seconds': time.time() - t0, 'new_tokens': out.shape[1] - ids.shape[1],
       'text': text, 'calls': [{'name': n, 'args_raw': s, 'escaped_quotes': s.count('\\"'), 'literal_backslash_n': s.count('\\n')} for n, s in calls]}
Path(a.out).write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != 'text'}, indent=1)[:3000])
