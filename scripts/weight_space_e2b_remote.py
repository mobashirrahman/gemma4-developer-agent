"""Notebook payload; CFG, SPLITS and existing paired harness helpers are injected.

This first stage diagnoses E2B before any corrective candidate is chosen.
"""
import asyncio
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
import traceback
import urllib.request

import torch
import yaml
from adk_submission import ModelRegistry, VllmConfig, VllmServer, discover_adapters
from adk_submission.resolvers.generation import apply_thinking_config_to_model
from adk_eval_core.tracing import SessionTrace
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps._configs import EventsCompactionConfig
from google.adk.models.lite_llm import LiteLlm
from google.genai import types
from swegemma.config import EvalConfig, build_submission_limits, ALLOWED_ADAPTER_EXTENSIONS
from swegemma.evaluate import Evaluator
from swegemma.models import load_tasks
from weight_space_e2b import inspect_checkpoint, read_qat_linear, export_projection, write_json, sha256, trace_metrics

DATA_DIR = Path('/kaggle/input/competitions/gemma-4-developer-agent')
OUT = Path('/kaggle/working/weight_space_e2b')
OUT.mkdir(exist_ok=True)
MODEL_PATH = Path('/kaggle/input/models/google/gemma-4/other') / CFG['model'] / '2'
records = []
ARM_DIRS = {}
write_json(OUT / 'config.json', CFG)
write_json(OUT / 'splits.json', SPLITS)
for arm in ('unchanged', 'zero'):
    folder = OUT / 'agents' / arm
    for name, contents in CFG['agent_files'].items():
        p = folder / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(contents + ('\nadapter: zero\n' if arm == 'zero' and name == 'agent.yaml' else ''))
    ARM_DIRS[arm] = folder
all_tasks = {t.instance_id: t for t in load_tasks(DATA_DIR / 'tasks.jsonl')}
candidate_tasks = [all_tasks[i] for i in SPLITS['selected']['calibration']]

# REUSED_HELPERS: generator inserts the existing config_for/save_record functions above.
def chat(model, prompt, *, tools=None, thinking=False):
    payload = {'model': model, 'messages': [{'role': 'user', 'content': prompt}],
               'temperature': 0, 'top_p': 0.95, 'seed': 3407, 'max_tokens': 128,
               'logprobs': True, 'top_logprobs': 20,
               'chat_template_kwargs': {'enable_thinking': thinking}}
    if tools:
        payload['tools'] = tools
        payload['tool_choice'] = 'auto'
    req = urllib.request.Request('http://127.0.0.1:8000/v1/chat/completions',
                                data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


PROMPTS = [
    'Return exactly this word and nothing else: READY',
    'Write only a Python function add(a, b) that returns a + b.',
    'Complete this Python expression with the numeric result only: len([1, 2, 3]) =',
]


def probes(model):
    return [chat(model, p) for p in PROMPTS]


def start_server(submission, tag):
    manifest = discover_adapters(str(submission), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
    config = VllmConfig(model=str(MODEL_PATH), port=8000, host='127.0.0.1',
        tool_call_parser='gemma4', reasoning_parser='gemma4', max_model_len=32768,
        dtype='bfloat16', gpu_memory_utilization=CFG['serving']['gpu_memory_utilization'],
        enable_auto_tool_choice=True, enable_lora=True, max_loras=2, max_lora_rank=128,
        tensor_parallel_size=4, startup_timeout=900, extra_args=['--seed', '3407'])
    server = VllmServer(config, adapter_manifest=manifest)
    write_json(OUT / f'{tag}_command.json', server.build_cmd())
    t = time.monotonic()
    try:
        server.start()
    except Exception:
        (OUT / f'{tag}_vllm.log').write_text(server._read_captured_output())
        server.stop()
        raise
    write_json(OUT / f'{tag}_startup.json', {'seconds': time.monotonic() - t,
        'gpu_memory': subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv'], text=True)})
    return server, manifest


def run_one(task, arm, models, adapters=None):
    evaluator = Evaluator(config_for(ARM_DIRS[arm], OUT / 'inference' / arm, models, adapters))
    timings = {}
    original = evaluator._run_agent_sandbox
    async def measured(*args, **kwargs):
        t = time.monotonic()
        try:
            return await original(*args, **kwargs)
        finally:
            timings['phase1_seconds_including_task_setup'] = time.monotonic() - t
    evaluator._run_agent_sandbox = measured
    try:
        result = run_sync(evaluator.evaluate_task, task=task)
        row = save_record('inference', arm, task, result, timings=timings)
        row['seed'] = 3407  # server seed; sampling config itself is unchanged
        row['infrastructure_error'] = bool(result.error)
        for p in (OUT / 'inference' / arm).rglob(f'trace_{task.instance_id}.json'):
            row['metrics'] = trace_metrics(json.loads(p.read_text()))
        write_json(OUT / 'records.json', records)
    except Exception:
        save_record('inference', arm, task, error=traceback.format_exc(), timings=timings)
        raise
    finally:
        evaluator.docker.cleanup_all()


server = None
stage = 'preflight'
try:
    assert torch.cuda.device_count() == 4
    import subprocess
    import importlib.metadata as metadata
    import litellm
    litellm.drop_params = True
    write_json(OUT / 'environment.json', {'packages': {n: metadata.version(n) for n in
        ['torch', 'transformers', 'vllm', 'swegemma', 'adk-submission', 'google-adk']},
        'gpu': subprocess.check_output(['nvidia-smi'], text=True)})
    actual = {n: sha256(WHEELHOUSE_DIR / n) for n in CFG['wheel_sha256']}
    write_json(OUT / 'wheel_sha256.json', actual)
    assert actual == CFG['wheel_sha256'], 'Wheel bytes changed; inspect and re-freeze before inference'
    inspection = inspect_checkpoint(MODEL_PATH)
    write_json(OUT / 'checkpoint.json', inspection)
    # Inspect the real bridge, not just YAML settings.
    gc = types.GenerateContentConfig(**yaml.safe_load(CFG['agent_files']['configs/sampling.yaml']))
    bridge = apply_thinking_config_to_model(LiteLlm(model='openai/e2b', api_base='http://127.0.0.1:8000/v1', api_key='EMPTY'), gc)
    write_json(OUT / 'thinking_bridge.json', bridge._additional_args)
    body = bridge._additional_args['extra_body']
    assert body['chat_template_kwargs']['enable_thinking'] is True and body['thinking_token_budget'] == 4096
    stage = 'controls'
    valid_tasks, mask = [], []
    for task in candidate_tasks:
        controls = {}
        for label, patch in [('gold', task.patch or ''), ('empty', '')]:
            ev = evaluation_only(Evaluator(config_for(ARM_DIRS['unchanged'], OUT / 'controls' / label, ModelRegistry())), patch)
            try:
                controls[label] = run_sync(ev.evaluate_task, task=task)
                save_record('controls', label, task, controls[label])
            finally:
                ev.docker.cleanup_all()
        gold, empty = controls['gold'], controls['empty']
        valid = bool(gold.resolved and not empty.resolved and empty.test_exit_code == 1
                     and re.search(r'\b[1-9]\d* failed\b', empty.test_output or ''))
        mask.append({'task_id': task.instance_id, 'valid': valid, 'gold': gold.resolved,
                     'empty': empty.resolved, 'empty_exit': empty.test_exit_code})
        if valid:
            valid_tasks.append(task)
    write_json(OUT / 'controls_mask.json', mask)
    write_json(OUT / 'fixed_task_mask.json', [t.instance_id for t in valid_tasks])
    assert valid_tasks, 'No valid tasks; no GPU inference warranted'
    stage = 'unchanged'
    server, _ = start_server(ARM_DIRS['unchanged'], 'unchanged')
    models = server.create_model_registry(aliases=[CFG['model']], model_prefix='openai/', api_key='EMPTY')
    write_json(OUT / 'unchanged_probes.json', probes(str(MODEL_PATH)))
    for task in valid_tasks:
        if time.monotonic() - SESSION_STARTED > 2100:
            break
        run_one(task, 'unchanged', models)
    (OUT / 'unchanged_vllm.log').write_text(server._read_captured_output())
    server.stop(); server = None
    stage = 'adapter_transport'
    if time.monotonic() - SESSION_STARTED > 2400:
        raise RuntimeError('Time reserved for clean shutdown; transport checks require continuation')
    # Fixed synthetic rank-one row edit checks transport only. Not a diagnosis,
    # candidate, search, or claimed useful correction.
    module = 'model.language_model.layers.0.mlp.down_proj'
    w = read_qat_linear(MODEL_PATH, module)
    u = torch.zeros(w.shape[0]); u[0] = 1
    columns = torch.ones(w.shape[1], dtype=torch.bool)
    serve = OUT / 'serve'
    for name, strength in [('zero', 0), ('transport', 4)]:
        export_projection(serve / 'adapters' / name, module, w, u, columns, strength,
            base_id=CFG['model_source'], evidence='Synthetic plumbing control only: row 0 of layer 0 MLP down projection.',
            purpose='zero_control' if not strength else 'transport_control')
    del w
    server, adapters = start_server(serve, 'transport')
    transport = {}
    for name in [str(MODEL_PATH), 'zero', 'transport', str(MODEL_PATH), 'zero']:
        transport.setdefault(name, []).append(probes(name))
        write_json(OUT / 'transport_probes.json', transport)
    # A task-level zero control checks the entire adapter routing in the evaluator.
    if time.monotonic() - SESSION_STARTED < 2900:
        models = server.create_model_registry(aliases=[CFG['model']], model_prefix='openai/', api_key='EMPTY')
        run_one(valid_tasks[0], 'zero', models, adapters)
    stage = 'complete'
except Exception:
    write_json(OUT / 'failure.json', {'stage': stage, 'error': traceback.format_exc()})
    print(traceback.format_exc(), flush=True)
finally:
    if server is not None:
        (OUT / f'{stage}_vllm.log').write_text(server._read_captured_output())
        server.stop()
    write_json(OUT / 'summary.json', {'stage': stage, 'seconds': time.monotonic() - SESSION_STARTED,
        'inference_runs': sum(r['kind'] == 'inference' for r in records),
        'corrective_candidates_evaluated': 0,
        'note': 'Calibration/transport only. Candidate and held-out comparisons are separate gated stages.'})
