# Multi-arm prompt panel (31B, no adapter). Injected: PANEL, ARMS, ARM_LIMITS, ARM_ORDER, MODEL_NAME, AGENT_MODEL.
import asyncio, concurrent.futures, json, time, traceback
from datetime import datetime, timezone
from pathlib import Path
import torch
from adk_submission import ModelRegistry, VllmConfig, VllmServer
from adk_eval_core.tracing import SessionTrace
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps._configs import EventsCompactionConfig
from swegemma.config import EvalConfig, build_submission_limits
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


ARM_DIRS = {}
for arm, files in ARMS.items():
    folder = OUT / 'agents' / arm
    for name, contents in files.items():
        p = folder / name; p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(contents)
    ARM_DIRS[arm] = folder
all_tasks = {t.instance_id: t for t in load_tasks(DATA_DIR / 'tasks.jsonl')}
panel = [all_tasks[i] for i in PANEL if i in all_tasks]
wj(OUT / 'panel.json', [t.instance_id for t in panel])
wj(OUT / 'arms.json', {'order': ARM_ORDER, 'limits': ARM_LIMITS,
                       'prompt_chars': {a: len(f.get('prompts/system.md', '')) for a, f in ARMS.items()}})


def run_sync(fn, **kw):
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(fn(**kw))).result()


def config_for(folder, result_dir, models, lim):
    limits, constraints = build_submission_limits()
    return EvalConfig(tasks_path=DATA_DIR / 'tasks.jsonl', snapshots_dir=DATA_DIR / 'snapshots',
        results_dir=result_dir, submission_dir=folder, models=models, sandbox='subprocess',
        timeout_seconds=int(lim.get('timeout_seconds', 240)),
        max_tool_calls=int(lim.get('max_tool_calls', 28)),
        max_time_minutes=int(lim.get('max_time_minutes', 8)),
        max_turns=int(lim.get('max_turns', 80)),
        limits=limits, generation_constraints=constraints,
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


server = None; stage = 'controls'; valid = []
try:
    print('CUDA devices:', torch.cuda.device_count(), flush=True)
    assert torch.cuda.device_count() == 4, f'expected 4 GPUs, got {torch.cuda.device_count()}'
    ctrl_arm = ARM_ORDER[0]
    for task in panel:
        c = {}
        for label, patch in [('gold', task.patch or ''), ('empty', '')]:
            ev = evaluation_only(Evaluator(config_for(ARM_DIRS[ctrl_arm], OUT / 'controls' / label, ModelRegistry(), ARM_LIMITS[ctrl_arm])), patch)
            try:
                c[label] = run_sync(ev.evaluate_task, task=task); save_record('controls', label, task, c[label])
            finally:
                ev.docker.cleanup_all()
        if c['gold'].resolved and not c['empty'].resolved:
            valid.append(task)
    wj(OUT / 'fixed_task_mask.json', [t.instance_id for t in valid])
    stage = 'server'
    cfg = VllmConfig(model=str(MODEL_PATH), port=8000, host='127.0.0.1', tool_call_parser='gemma4', reasoning_parser='gemma4',
                     max_model_len=32768, dtype='bfloat16', gpu_memory_utilization=0.8, enable_auto_tool_choice=True,
                     enable_lora=False, max_loras=1, max_lora_rank=128, tensor_parallel_size=4, startup_timeout=900,
                     extra_args=['--seed', '3407'])
    server = VllmServer(cfg); wj(OUT / 'vllm_command.json', server.build_cmd()); server.start()
    stage = 'panel'
    models = server.create_model_registry(aliases=[AGENT_MODEL], model_prefix='openai/', api_key='EMPTY')
    for idx, task in enumerate(valid):
        if time.monotonic() - SESSION_STARTED > TIME_CAP:
            break
        shift = idx % len(ARM_ORDER)
        order = ARM_ORDER[shift:] + ARM_ORDER[:shift]
        for arm in order:
            ev = Evaluator(config_for(ARM_DIRS[arm], OUT / 'inference' / arm, models, ARM_LIMITS[arm]))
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
    summ = {arm: {'n': sum(r['arm'] == arm for r in inf), 'resolved': sum(bool(r.get('resolved')) for r in inf if r['arm'] == arm)} for arm in ARM_ORDER}
    wj(OUT / 'summary.json', {'stage': stage, 'seconds': time.monotonic() - SESSION_STARTED, 'arms': summ,
                              'valid_tasks': [t.instance_id for t in valid]})
    print(summ, flush=True)
