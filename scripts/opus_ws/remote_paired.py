# Opus weight-space E2B paired run (payload). Injected: PANEL, AGENT_FILES, ENCODED (adapter files), PROBE.
import asyncio, base64, concurrent.futures, json, re, subprocess, time, traceback, urllib.request
from datetime import datetime, timezone
from pathlib import Path
import torch
from adk_submission import ModelRegistry, VllmConfig, VllmServer, discover_adapters
from adk_eval_core.tracing import SessionTrace
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps._configs import EventsCompactionConfig
from safetensors.torch import load_file, save_file
from swegemma.config import EvalConfig, build_submission_limits, ALLOWED_ADAPTER_EXTENSIONS
from swegemma.evaluate import Evaluator
from swegemma.models import load_tasks
import litellm
litellm.drop_params = True

def _first_existing(cands, marker, timeout=240):
    """Kaggle mounts can appear a few seconds after the notebook starts; poll instead of failing."""
    deadline = time.time() + timeout
    while True:
        for p in cands:
            try:
                if (Path(p) / marker).exists():
                    return Path(p)
            except OSError:
                pass
        if time.time() >= deadline:
            raise FileNotFoundError(f'{marker} not found under {[str(p) for p in cands]}')
        time.sleep(3)


DATA_DIR = _first_existing([
    Path('/kaggle/input/competitions/gemma-4-developer-agent'),
    Path('/kaggle/input/gemma-4-developer-agent'),
], 'tasks.jsonl')
OUT = Path('/kaggle/working/opus_ws'); OUT.mkdir(exist_ok=True)
MODEL_PATH = _first_existing([
    Path('/kaggle/input/models/google/gemma-4/other') / MODEL_NAME / '2',
    Path('/kaggle/input/models/google/gemma-4/Other') / MODEL_NAME / '2',
    Path('/kaggle/input/models') / MODEL_NAME / '2',
], 'config.json', timeout=180)
TIME_CAP = TIME_CAP_SECONDS
records = []


def wj(p, v):
    Path(p).parent.mkdir(parents=True, exist_ok=True); Path(p).write_text(json.dumps(v, indent=1, default=str))


serve = OUT / 'serve'
for arm in ('edited', 'zero'):
    (serve / 'adapters' / arm).mkdir(parents=True, exist_ok=True)
BASELINE_ONLY = ENCODED is None
if BASELINE_ONLY:
    import shutil; shutil.rmtree(serve / 'adapters')
for n, c in (ENCODED or {}).items():
    (serve / 'adapters' / 'edited' / n).write_bytes(base64.b64decode(c))
t = None if BASELINE_ONLY else load_file(str(serve / 'adapters/edited/adapter_model.safetensors'))
if not BASELINE_ONLY:
    save_file({k: torch.zeros_like(v) if '.lora_B.' in k else v for k, v in t.items()}, str(serve / 'adapters/zero/adapter_model.safetensors'))
    (serve / 'adapters/zero/adapter_config.json').write_bytes((serve / 'adapters/edited/adapter_config.json').read_bytes())
serve.mkdir(parents=True, exist_ok=True)
for p in (serve / 'adapters/zero/edit_manifest.json', serve / 'adapters/edited/probe.json'):
    pass
ARM_DIRS = {}
for arm in (('unchanged',) if BASELINE_ONLY else ('unchanged', 'edited')):
    folder = OUT / 'agents' / arm
    for name, contents in AGENT_FILES.items():
        p = folder / name; p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(contents + ('\nadapter: edited\n' if arm == 'edited' and name == 'agent.yaml' else ''))
    ARM_DIRS[arm] = folder
all_tasks = {t.instance_id: t for t in load_tasks(DATA_DIR / 'tasks.jsonl')}
panel = [all_tasks[i] for i in PANEL if i in all_tasks]
wj(OUT / 'panel.json', [t.instance_id for t in panel])


def run_sync(fn, **kw):
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(fn(**kw))).result()


def config_for(folder, result_dir, models, adapters=None):
    limits, constraints = build_submission_limits()
    return EvalConfig(tasks_path=DATA_DIR / 'tasks.jsonl', snapshots_dir=DATA_DIR / 'snapshots',
        results_dir=result_dir, submission_dir=folder, models=models, sandbox='subprocess',
        timeout_seconds=180, max_tool_calls=MAX_TOOL_CALLS, max_time_minutes=MAX_TIME_MINUTES, max_turns=80,
        limits=limits, generation_constraints=constraints, adapter_manifest=adapters,
        context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        events_compaction_config=EventsCompactionConfig(compaction_interval=15, overlap_size=2, token_threshold=14336, event_retention_size=5),
        graph_dir=str(DATA_DIR / 'graphs'), embeddings_dir=str(DATA_DIR / 'embeddings'),
        wheels_dir=DATA_DIR / 'wheels', verbose=False, display_mode='quiet')


def save_record(kind, arm, task, result=None, error=None, **extra):
    rec = {'kind': kind, 'arm': arm, 'task_id': task.instance_id, 'repo': task.repo,
           'recorded_at': datetime.now(timezone.utc).isoformat(), 'elapsed': time.monotonic() - SESSION_STARTED, **extra}
    if result is not None:
        data = result.model_dump(exclude={'trace'})
        (OUT / kind / arm).mkdir(parents=True, exist_ok=True)
        (OUT / kind / arm / (task.instance_id + '.patch')).write_text(result.agent_patch or '')
        rec.update({k: data.get(k) for k in ['resolved', 'test_exit_code', 'duration_seconds', 'tool_calls', 'total_llm_calls', 'error', 'trace_json_path']})
        rec['patch_chars'] = len(result.agent_patch or '')
    if error is not None:
        rec.update(resolved=False, error=error, infrastructure_error=True)
    records.append(rec); wj(OUT / 'records.json', records); print(json.dumps(rec, default=str)[:400], flush=True)
    return rec


def evaluation_only(ev, patch):
    async def provided(*a, **k):
        return patch, None, SessionTrace()
    ev._run_agent_sandbox = provided
    return ev


def post(path, payload, timeout=300):
    req = urllib.request.Request('http://127.0.0.1:8000' + path, data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def official_probe(model, k=16):
    """Next-token logprobs at k escaped-quote positions of the rebuilt rich_2725 failing call
    (one short request per position; prefix caching shares the 10k-token context)."""
    pos = PROBE['escaped_positions']; pos = pos[::max(1, len(pos) // k)][:k]
    rows = []
    for i in pos:
        r = post('/v1/completions', {'model': model, 'prompt': PROBE['token_ids'][:i], 'max_tokens': 1, 'temperature': 0,
                                     'logprobs': 20})
        lp = r['choices'][0]['logprobs']['top_logprobs'][0]
        esc, twin = tok_text[PROBE['token_ids'][i]], tok_text[PROBE['twins'][str(i)]]
        rows.append({'pos': i, 'top1': max(lp, key=lp.get), 'lp_escaped': lp.get(esc), 'lp_twin': lp.get(twin), 'esc': esc, 'twin': twin})
    return {'rows': rows, 'top1_is_twin_frac': sum(r['top1'] == r['twin'] for r in rows) / len(rows),
            'top1_is_escaped_frac': sum(r['top1'] == r['esc'] for r in rows) / len(rows),
            'mean_lp_escaped': sum((r['lp_escaped'] if r['lp_escaped'] is not None else -30) for r in rows) / len(rows)}


def chat(model, prompt):
    return post('/v1/chat/completions', {'model': model, 'messages': [{'role': 'user', 'content': prompt}], 'temperature': 0,
                'max_tokens': 96, 'seed': 3407, 'chat_template_kwargs': {'enable_thinking': False}})['choices'][0]['message']['content']


SANITY = ['Return exactly this word and nothing else: READY', 'Write only a Python function add(a, b) that returns a + b.',
          'Write a Python line that prints the string He said "hi" using double quotes inside single quotes.',
          'Output a JSON object with keys "name" and "age" for Alice, 30. JSON only.']

server = None; stage = 'controls'
try:
    assert torch.cuda.device_count() == 4
    valid = []
    for task in panel:
        c = {}
        for label, patch in [('gold', task.patch or ''), ('empty', '')]:
            ev = evaluation_only(Evaluator(config_for(ARM_DIRS['unchanged'], OUT / 'controls' / label, ModelRegistry())), patch)
            try:
                c[label] = run_sync(ev.evaluate_task, task=task); save_record('controls', label, task, c[label])
            finally:
                ev.docker.cleanup_all()
        if c['gold'].resolved and not c['empty'].resolved:
            valid.append(task)
    wj(OUT / 'fixed_task_mask.json', [t.instance_id for t in valid])
    stage = 'server'
    manifest = None if BASELINE_ONLY else discover_adapters(str(serve), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
    cfg = VllmConfig(model=str(MODEL_PATH), port=8000, host='127.0.0.1', tool_call_parser='gemma4', reasoning_parser='gemma4',
                     max_model_len=32768, dtype='bfloat16', gpu_memory_utilization=0.8, enable_auto_tool_choice=True,
                     enable_lora=not BASELINE_ONLY, max_loras=2, max_lora_rank=128, tensor_parallel_size=4, startup_timeout=900,
                     extra_args=['--seed', '3407'])
    server = VllmServer(cfg, adapter_manifest=manifest); wj(OUT / 'vllm_command.json', server.build_cmd()); server.start()
    stage = 'probes'
    if not BASELINE_ONLY:
        from transformers import AutoTokenizer
        _tk = AutoTokenizer.from_pretrained(str(MODEL_PATH))
        tok_text = {i: _tk.decode([i]) for i in set(PROBE['token_ids']) | {int(v) for v in PROBE['twins'].values()}}
        probes = {m: official_probe(m) for m in (str(MODEL_PATH), 'zero', 'edited')}
        probes['sanity'] = {m: [chat(m, p) for p in SANITY] for m in (str(MODEL_PATH), 'edited')}
        wj(OUT / 'official_probes.json', probes)
        print({m: (v['top1_is_twin_frac'], v['mean_lp_escaped']) for m, v in probes.items() if m != 'sanity'}, flush=True)
        assert abs(probes['zero']['mean_lp_escaped'] - probes[str(MODEL_PATH)]['mean_lp_escaped']) < 0.05, 'zero adapter drift'
        assert probes['edited']['top1_is_twin_frac'] > 0.5, 'edit not effective on official stack; stop before task runs'
    stage = 'paired'
    models = server.create_model_registry(aliases=[AGENT_MODEL], model_prefix='openai/', api_key='EMPTY')
    for idx, task in enumerate(valid):
        if time.monotonic() - SESSION_STARTED > TIME_CAP:
            break
        for arm in (['unchanged'] if BASELINE_ONLY else ['unchanged', 'edited'] if idx % 2 == 0 else ['edited', 'unchanged']):
            ev = Evaluator(config_for(ARM_DIRS[arm], OUT / 'inference' / arm, models, manifest))
            try:
                save_record('inference', arm, task, run_sync(ev.evaluate_task, task=task))
            except Exception:
                save_record('inference', arm, task, error=traceback.format_exc())
            finally:
                ev.docker.cleanup_all()
    stage = 'complete'
except Exception:
    wj(OUT / 'failure.json', {'stage': stage, 'error': traceback.format_exc()}); print(traceback.format_exc(), flush=True)
finally:
    if server is not None:
        (OUT / 'vllm.log').write_text(server._read_captured_output()); server.stop()
    inf = [r for r in records if r['kind'] == 'inference']
    summ = {arm: {'n': sum(r['arm'] == arm for r in inf), 'resolved': sum(bool(r.get('resolved')) for r in inf if r['arm'] == arm)} for arm in ARM_DIRS}
    wj(OUT / 'summary.json', {'stage': stage, 'seconds': time.monotonic() - SESSION_STARTED, 'arms': summ})
    print(summ, flush=True)
