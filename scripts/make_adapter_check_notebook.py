"""Build the Phase 0 adapter serving check notebook (31B, 4xL4, official vLLM route)."""
import ast
import json
import re
from pathlib import Path
import textwrap

import nbformat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'notebooks/adapter_serving_check'
SAMPLE = ROOT / 'data/competition/sample_submission'


def code(source):
    source = textwrap.dedent(source).strip()
    ast.parse(source)
    return nbformat.v4.new_code_cell(source)


def sample_files():
    files = {}
    for p in sorted(SAMPLE.rglob('*')):
        if p.is_file() and 'adapters' not in p.relative_to(SAMPLE).parts:
            files[p.relative_to(SAMPLE).as_posix()] = p.read_text()
    for rel in list(files):
        files[rel] = re.sub(r'(?m)^(\s*)adapter: \w+$', r'\1adapter: probe_small', files[rel])
    assert files['agent.yaml'].count('adapter: probe_small') == 1
    return files


INTRO = """# Adapter serving check (Phase 0 gate)

Private, offline, gemma-4-31b-it-qat-w4a16-ct on L4x4. Maximum about 1.5 GPU-hours. Verifies that a PEFT LoRA adapter for the 31B language model loads on the official serving route (`adk_submission.VllmServer` + `discover_adapters`, TP4) and changes outputs.

Adapters are synthetic, untrained and never promoted: rank 8 on all seven language-model projections (shapes read from the checkpoint's `weight_shape` tensors). `probe_zero` has B=0 (control for LoRA-path drift), `probe_small` has small nonzero weights, `probe_strong` has large ones. Phase A serves the base model with no adapters (a submission without `adapters/`). Phase B serves the same model with all three adapters mounted. Then a submission directory is compiled with the official compiler.

Prior art: Dmitry Gluzdov's serving and LoRA verification kit (Apache-2.0, A100 TP1) used the same tensor-shape derivation; this notebook is an independent TP4 L4 measurement."""

CELLS = {}

CELLS['env'] = r'''
import time, sys
SESSION_STARTED = time.monotonic()
print(sys.version, flush=True)
assert sys.version_info[:2] == (3, 12), "Official wheelhouse requires Python 3.12; pin the official starter image."
'''

CELLS['install'] = r'''
import glob, importlib, os, subprocess, time
from pathlib import Path

os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
os.environ['TRANSFORMERS_NO_TF'] = '1'
os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
os.environ['VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS'] = '1'
os.environ['VLLM_ENGINE_READY_TIMEOUT_S'] = '1200'
os.environ['VLLM_NO_USAGE_STATS'] = '1'
os.environ['OTEL_SDK_DISABLED'] = 'true'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

# Kaggle rolls out two mount layouts; resolve the wheelhouse instead of assuming one.
# Mounts can also appear a few seconds late, so poll before failing.
def _wheel_candidates():
    cands = [Path('/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse'),
             Path('/kaggle/input/gemma-4-developer-agent-wheelhouse')]
    cands += [Path(p).parent for p in glob.glob('/kaggle/input/**/adk_submission-*.whl', recursive=True)]
    return cands

WHEELHOUSE_DIR = None
for _attempt in range(40):
    for _p in _wheel_candidates():
        try:
            if _p.is_dir() and any(_p.glob('*.whl')):
                WHEELHOUSE_DIR = _p
                break
        except OSError:
            pass
    if WHEELHOUSE_DIR is not None:
        break
    time.sleep(3)
assert WHEELHOUSE_DIR is not None, (
    'wheelhouse not mounted; /kaggle/input = ' + repr(sorted(p.name for p in Path('/kaggle/input').glob('*'))))
print('wheelhouse:', WHEELHOUSE_DIR)
for pth_pattern in ('/usr/local/lib/python*/dist-packages/*cutlass*.pth',
                    '/usr/local/lib/python*/site-packages/*cutlass*.pth'):
    for pth in glob.glob(pth_pattern):
        try:
            os.unlink(pth)
        except OSError:
            pass
tmp_whl = Path('/tmp/wheelhouse')
tmp_whl.mkdir(parents=True, exist_ok=True)
_wheel_files = []
for _attempt in range(20):
    _wheel_files = sorted(WHEELHOUSE_DIR.glob('*.whl'))
    if _wheel_files:
        break
    time.sleep(3)
assert _wheel_files, f'no wheels visible in {WHEELHOUSE_DIR}'
for w in _wheel_files:
    if 'cutlass' in w.name.lower():
        continue
    target_name = (w.name.replace('cu128', '+cu128')
                   if ('cu128' in w.name and '+' not in w.name) else w.name)
    target = tmp_whl / target_name
    if not target.exists():
        os.symlink(w, target)
wheels = sorted(str(w) for w in tmp_whl.glob('*.whl'))
print(f'Installing {len(wheels)} wheels from {WHEELHOUSE_DIR}...')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall', *wheels], check=True)
importlib.invalidate_caches()
print('Wheelhouse installation complete.')
'''

CELLS['adapters'] = r'''
import hashlib, json, re
from datetime import datetime, timezone
import torch
from safetensors import safe_open
from safetensors.torch import save_file

MODEL_NAME = 'gemma-4-31b-it-qat-w4a16-ct'
MODEL_PATH = Path('/kaggle/input/models/google/gemma-4/other') / MODEL_NAME / '2'
assert MODEL_PATH.is_dir(), MODEL_PATH
OUT = Path('/kaggle/working/adapter_serving_check')
OUT.mkdir(parents=True, exist_ok=True)
WORK = Path('/tmp/adapter_check')
SERVE_SUB = WORK / 'serve_submission'      # all three adapters mounted (phase B)
COMPILE_SUB = WORK / 'compile_submission'  # one adapter, referenced from agent.yaml
(SERVE_SUB / 'adapters').mkdir(parents=True, exist_ok=True)
print(json.dumps({k: v for k, v in json.loads((MODEL_PATH / 'config.json').read_text())['text_config'].items()
                  if k in ('hidden_size', 'num_hidden_layers', 'num_attention_heads', 'num_key_value_heads',
                           'head_dim', 'global_head_dim', 'intermediate_size', 'num_global_key_value_heads')}))

RANK, ALPHA = 8, 16
PATTERN = re.compile(r'^model\.language_model\.layers\.(\d+)\.(self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.weight_shape$')
shapes, counts = {}, {}
with safe_open(str(MODEL_PATH / 'model.safetensors'), framework='pt', device='cpu') as src:
    for key in sorted(src.keys()):
        m = PATTERN.match(key)
        if m:
            out_f, in_f = src.get_tensor(key).tolist()
            shapes[key.removesuffix('.weight_shape')] = (out_f, in_f)
            counts[m.group(3)] = counts.get(m.group(3), 0) + 1
print('modules', len(shapes), 'by projection', counts, flush=True)
assert len(shapes) > 200 and len(counts) >= 6, counts
(OUT / 'module_shapes.json').write_text(json.dumps(shapes))

SPECS = {'probe_zero': (0.02, 0.0), 'probe_small': (0.02, 0.02), 'probe_strong': (0.02, 1.0)}  # (A std, B std)
adapter_meta = {}
for name, (a_std, b_std) in SPECS.items():
    gen = torch.Generator(device='cpu').manual_seed(4243)
    tensors = {}
    for module, (out_f, in_f) in shapes.items():
        prefix = 'base_model.model.' + module
        tensors[prefix + '.lora_A.weight'] = (torch.randn(RANK, in_f, generator=gen) * a_std).to(torch.bfloat16)
        tensors[prefix + '.lora_B.weight'] = (torch.randn(out_f, RANK, generator=gen) * b_std).to(torch.bfloat16)
    folder = SERVE_SUB / 'adapters' / name
    folder.mkdir(parents=True, exist_ok=True)
    config = {'base_model_name_or_path': 'google/gemma-4-31b-it-qat-w4a16-ct', 'peft_type': 'LORA',
              'task_type': 'CAUSAL_LM', 'r': RANK, 'lora_alpha': ALPHA, 'lora_dropout': 0.0, 'bias': 'none',
              'inference_mode': True, 'target_modules': sorted(counts), 'fan_in_fan_out': False,
              'modules_to_save': None, 'use_dora': False, 'use_rslora': False}
    (folder / 'adapter_config.json').write_text(json.dumps(config, indent=2) + '\n')
    save_file(tensors, str(folder / 'adapter_model.safetensors'))
    path = folder / 'adapter_model.safetensors'
    adapter_meta[name] = {'a_std': a_std, 'b_std': b_std, 'rank': RANK, 'alpha': ALPHA, 'tensors': len(tensors),
                          'bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                          'b_nonzero': b_std > 0}
    print(name, adapter_meta[name], flush=True)
    del tensors
(OUT / 'adapters.json').write_text(json.dumps(adapter_meta, indent=2))
'''

CELLS['helpers'] = r'''
import contextlib, subprocess, urllib.request
from adk_submission import VllmConfig, VllmServer, discover_adapters
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS
import litellm
litellm.drop_params = True
assert torch.cuda.device_count() == 4, 'This check requires L4 x4.'
print('GPUS:', [torch.cuda.get_device_name(i) for i in range(4)], flush=True)

PORT = 8000
PROMPTS = [
    'Complete this Python expression with the numeric result only: len([1, 2, 3]) =',
    'Write a Python function `is_palindrome(s)` that ignores case and non-alphanumeric characters. Reply with code only.',
    'In one sentence, explain what a git rebase does.',
]

def vram():
    out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True).stdout.strip().splitlines()
    return [tuple(int(x) for x in line.split(',')) for line in out]

def chat(model, prompt, max_tokens=64):
    payload = {'model': model, 'messages': [{'role': 'user', 'content': prompt}], 'temperature': 0, 'seed': 42,
               'max_tokens': max_tokens, 'logprobs': True, 'top_logprobs': 20,
               'chat_template_kwargs': {'enable_thinking': False}}
    req = urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions', data=json.dumps(payload).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=600) as r:
        data = json.loads(r.read())
    choice = data['choices'][0]
    content = choice['logprobs']['content']
    return {'model': model, 'text': choice['message'].get('content') or '',
            'tokens': [c['token'] for c in content],
            'chosen_logprobs': [c['logprob'] for c in content],
            'first_top20': {t['token']: t['logprob'] for t in content[0]['top_logprobs']} if content else {}}

def run_probe(label, model, results, timings):
    started = time.monotonic()
    results[label] = [chat(model, p) for p in PROMPTS]
    timings[label] = time.monotonic() - started
    print(f'[{label}] {model}: {timings[label]:.1f}s', flush=True)
    for r in results[label]:
        print('   ', repr(r['text'][:110]), flush=True)

def make_cfg(extra_args=()):
    return VllmConfig(model=str(MODEL_PATH), port=PORT, host='127.0.0.1', extra_args=list(extra_args),
        tool_call_parser='gemma4', reasoning_parser='gemma4', max_model_len=32768,
        dtype='bfloat16', gpu_memory_utilization=0.90, enable_auto_tool_choice=True,
        enable_lora=True, max_loras=8, max_lora_rank=128, tensor_parallel_size=4, startup_timeout=1500)

def stop_and_keep_log(server, tag):
    log = server._read_captured_output()
    (OUT / f'vllm_{tag}.log').write_text(log)
    lora_lines = [l for l in log.splitlines() if re.search(r'lora|adapter', l, re.I)]
    (OUT / f'vllm_{tag}_lora_lines.txt').write_text('\n'.join(lora_lines))
    server.stop()
    time.sleep(15)
    return log
'''

CELLS['phaseA'] = r'''
# Phase A: official route, submission without adapters (no --enable-lora).
RES_A, TIM_A, INFO_A = {}, {}, {}
manifest_none = discover_adapters(str(WORK / 'empty_submission'), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
assert not manifest_none.adapters
server = VllmServer(make_cfg(), adapter_manifest=manifest_none)
INFO_A['cmd'] = server.build_cmd()
assert '--enable-lora' not in INFO_A['cmd']
t0 = time.monotonic()
try:
    server.start()
    INFO_A['startup_seconds'] = time.monotonic() - t0
    INFO_A['vram_after_start_mib'] = vram()
    run_probe('base_warmup', str(MODEL_PATH), RES_A, TIM_A)
    run_probe('base', str(MODEL_PATH), RES_A, TIM_A)
    run_probe('base_repeat', str(MODEL_PATH), RES_A, TIM_A)
    INFO_A['vram_after_probe_mib'] = vram()
finally:
    stop_and_keep_log(server, 'phaseA')
json.dump({'info': INFO_A, 'results': RES_A, 'timings': TIM_A}, open(OUT / 'phaseA.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in INFO_A.items() if k != 'cmd'}), flush=True)
'''

CELLS['phaseB'] = r'''
# Phase B: official route with adapters discovered from adapters/<name>/ (--enable-lora --lora-modules ...).
RES_B, TIM_B, INFO_B = {}, {}, {}
manifest = discover_adapters(str(SERVE_SUB), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
INFO_B['manifest'] = {n: {'path': str(i.path), 'rank': i.rank, 'size_bytes': i.size_bytes} for n, i in manifest.adapters.items()}
print(json.dumps(INFO_B['manifest'], indent=1), flush=True)
assert set(manifest.adapters) == set(SPECS), manifest.adapters.keys()
server = VllmServer(make_cfg(), adapter_manifest=manifest)
cmd = server.build_cmd()
INFO_B['cmd'] = cmd
INFO_B['lora_flags'] = {'enable_lora': '--enable-lora' in cmd,
                        'max_loras': cmd[cmd.index('--max-loras') + 1],
                        'max_lora_rank': cmd[cmd.index('--max-lora-rank') + 1]}
print(INFO_B['lora_flags'], flush=True)
t0 = time.monotonic()
try:
    server.start()
    INFO_B['startup_seconds'] = time.monotonic() - t0
    INFO_B['vram_after_start_mib'] = vram()
    models_listed = json.loads(urllib.request.urlopen(f'http://127.0.0.1:{PORT}/v1/models', timeout=30).read())
    INFO_B['served_ids'] = [m['id'] for m in models_listed['data']]
    print('served ids:', INFO_B['served_ids'], flush=True)
    run_probe('base_warmup', str(MODEL_PATH), RES_B, TIM_B)
    for name in SPECS:
        run_probe('warmup_' + name, name, RES_B, TIM_B)
    run_probe('base', str(MODEL_PATH), RES_B, TIM_B)
    for name in SPECS:
        run_probe(name, name, RES_B, TIM_B)
    run_probe('base_repeat', str(MODEL_PATH), RES_B, TIM_B)
    INFO_B['vram_after_probe_mib'] = vram()
    # Same routing the harness uses: registry alias -> LiteLlm openai/<adapter name>.
    models = server.create_model_registry(aliases=[MODEL_NAME], model_prefix='openai/', api_key='EMPTY')
    via = litellm.completion(model='openai/probe_strong', api_base=server.base_url, api_key='EMPTY',
                             messages=[{'role': 'user', 'content': PROMPTS[0]}], temperature=0, max_tokens=32)
    INFO_B['litellm_probe_strong_text'] = via.choices[0].message.content
    print('litellm route probe_strong:', repr(INFO_B['litellm_probe_strong_text']), flush=True)
finally:
    stop_and_keep_log(server, 'phaseB')
json.dump({'info': INFO_B, 'results': RES_B, 'timings': TIM_B}, open(OUT / 'phaseB.json', 'w'), indent=1)
'''

CELLS['compare'] = r'''
def mean_logprob_diff(a, b):
    """Mean |logprob| difference of the chosen token over the common aligned prefix; None if first tokens differ."""
    n = 0
    total = 0.0
    for t1, t2, l1, l2 in zip(a['tokens'], b['tokens'], a['chosen_logprobs'], b['chosen_logprobs']):
        if t1 != t2:
            break
        total += abs(l1 - l2); n += 1
    return (total / n) if n else None

def first_top20_max_delta(a, b):
    common = a['first_top20'].keys() & b['first_top20'].keys()
    return max((abs(a['first_top20'][t] - b['first_top20'][t]) for t in common), default=None)

def compare(ref, other):
    rows = []
    for i, (r, o) in enumerate(zip(ref, other)):
        rows.append({'prompt': i, 'text_equal': r['text'] == o['text'], 'tokens_equal': r['tokens'] == o['tokens'],
                     'first_top20_max_delta': first_top20_max_delta(r, o),
                     'aligned_mean_abs_logprob_delta': mean_logprob_diff(r, o)})
    return rows

REPORT = {'generated': datetime.now(timezone.utc).isoformat()}
REPORT['phaseA_base_repeat_vs_base'] = compare(RES_A['base'], RES_A['base_repeat'])
REPORT['lora_server_base_vs_nolora_base'] = compare(RES_A['base'], RES_B['base'])
REPORT['phaseB_base_repeat_vs_base'] = compare(RES_B['base'], RES_B['base_repeat'])
for name in SPECS:
    REPORT[f'{name}_vs_base'] = compare(RES_B['base'], RES_B[name])
REPORT['texts'] = {'A_base': [r['text'] for r in RES_A['base']], 'B_base': [r['text'] for r in RES_B['base']],
                   **{n: [r['text'] for r in RES_B[n]] for n in SPECS}}
REPORT['lora_flags'] = INFO_B['lora_flags']
REPORT['served_ids'] = INFO_B['served_ids']
REPORT['startup_seconds'] = {'no_adapter': INFO_A['startup_seconds'], 'with_adapters': INFO_B['startup_seconds']}
REPORT['vram_mib_per_gpu_used_total'] = {'A_after_start': INFO_A['vram_after_start_mib'], 'A_after_probe': INFO_A['vram_after_probe_mib'],
                                         'B_after_start': INFO_B['vram_after_start_mib'], 'B_after_probe': INFO_B['vram_after_probe_mib']}
REPORT['probe_seconds'] = {'A': TIM_A, 'B': TIM_B}
def changed(name):
    rows = REPORT[f'{name}_vs_base']
    return any((not r['tokens_equal']) or (r['first_top20_max_delta'] or 0) > 1e-3 for r in rows)
REPORT['verdict'] = {
    'adapter_loaded_and_routed': all(n in INFO_B['served_ids'] for n in SPECS),
    'zero_adapter_changes_output': changed('probe_zero'),
    'small_adapter_changes_output': changed('probe_small'),
    'strong_adapter_changes_output': changed('probe_strong'),
    'base_deterministic': not any(not r['tokens_equal'] for r in REPORT['phaseB_base_repeat_vs_base']),
}
print(json.dumps(REPORT['verdict'], indent=1))
print(json.dumps({k: v for k, v in REPORT.items() if k.endswith('_vs_base') or k.startswith('lora_server') or k.startswith('phaseA')}, indent=1))
(OUT / 'report.json').write_text(json.dumps(REPORT, indent=2))
print('Session seconds:', time.monotonic() - SESSION_STARTED)
'''

CELLS['compile'] = r'''
# Compile a submission that declares `adapter: probe_small` with the official compiler (placeholder host tools).
import shutil
from adk_submission import ModelRegistry, ToolRegistry, compile_submission, discover_declared_models
from swegemma.config import build_submission_limits
from swegemma.harness.agent_runner import resolve_swegemma_adapter

FILES = __FILES__
if COMPILE_SUB.exists():
    shutil.rmtree(COMPILE_SUB)
for rel, text in FILES.items():
    dest = COMPILE_SUB / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text)
shutil.copytree(SERVE_SUB / 'adapters' / 'probe_small', COMPILE_SUB / 'adapters' / 'probe_small')
assert 'adapter: probe_small' in (COMPILE_SUB / 'agent.yaml').read_text()
declared = discover_declared_models(COMPILE_SUB)
assert declared == {MODEL_NAME}, declared
registry = ModelRegistry()
registry.register(MODEL_NAME, MODEL_NAME)
tools = ToolRegistry()
def compile_only_tool(**kwargs):
    raise RuntimeError('Compile-only tool must not be executed')
for t in ['run_command', 'read_file', 'edit_file', 'write_file', 'get_status', 'submit_patch',
          'get_code_neighbors', 'search_similar_code', 'get_code_subgraph']:
    tools.register(t, compile_only_tool)
limits, constraints = build_submission_limits()
manifest_c = discover_adapters(str(COMPILE_SUB), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
resolved = []
def resolver(base, info):
    r = resolve_swegemma_adapter(base, info, registry)
    resolved.append((getattr(info, 'name', str(info)), str(getattr(r, 'model', r))))
    return r
agent = compile_submission(COMPILE_SUB, tool_registry=tools, model_registry=registry, limits=limits,
                           generation_constraints=constraints, adapter_manifest=manifest_c, adapter_resolver_fn=resolver)
total = sum(p.stat().st_size for p in COMPILE_SUB.rglob('*') if p.is_file())
COMPILE = {'compiled_agent': agent.name, 'adapters_discovered': {n: i.rank for n, i in manifest_c.adapters.items()},
           'resolver_calls': resolved, 'agent_model': str(getattr(agent, 'model', None)),
           'submission_bytes': total, 'under_3GiB': total < 3 * 1024**3}
print(json.dumps(COMPILE, indent=1))
(OUT / 'compile.json').write_text(json.dumps(COMPILE, indent=2))
'''


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cells = [nbformat.v4.new_markdown_cell(INTRO)]
    for key in ['env', 'install', 'adapters', 'helpers', 'compile', 'phaseA', 'phaseB', 'compare']:
        src = CELLS[key].replace('__FILES__', repr(sample_files()))
        cells.append(code(src))
    nb = nbformat.v4.new_notebook(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
    nbformat.write(nb, OUT / 'adapter_check.ipynb')
    meta = json.loads((ROOT / 'notebooks/paired_shortlist/kernel-metadata.json').read_text())
    meta.update({'id': 'mdmobashirrahman/gemma-4-adapter-serving-check', 'title': 'Gemma 4 Adapter Serving Check',
                 'code_file': 'adapter_check.ipynb'})
    (OUT / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print('wrote', OUT)


if __name__ == '__main__':
    main()
