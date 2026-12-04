# CPU-only robustness preflight and audit. Injected: EXPERIMENT, ARM_FILES, RANKER_SOURCE, PYGMENTS_BUNDLES, PYGMENTS_BY_TASK.
import asyncio, base64, concurrent.futures, dataclasses, hashlib, io, json, re, shlex, shutil, subprocess, sys, tarfile, tempfile, time, traceback
from datetime import datetime, timezone
from pathlib import Path
from adk_submission import ModelRegistry
from adk_eval_core.tracing import SessionTrace
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps._configs import EventsCompactionConfig
from swegemma.config import EvalConfig, build_submission_limits
from swegemma.evaluate import Evaluator
from swegemma.models import load_tasks
from swegemma.sandbox import SubprocessManager

GLOBAL_CAP_SECONDS = EXPERIMENT['global_cap_seconds']
CONTROL_RUNS = EXPERIMENT['control_runs']
ARM_NAMES = EXPERIMENT['panel_arms']
DATA_DIR = Path('/kaggle/input/competitions/gemma-4-developer-agent')
if not (DATA_DIR / 'tasks.jsonl').exists():
    DATA_DIR = Path('/kaggle/input/gemma-4-developer-agent')
OUT = Path('/kaggle/working/robustness_20261111')
OUT.mkdir(parents=True, exist_ok=True)
records, blockers, exceptions = [], [], []


def wj(path, value):
    path = OUT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str) + '\n')


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


wj('experiment.json', EXPERIMENT)
ARM_DIRS = {}
for arm, files in ARM_FILES.items():
    folder = OUT / 'agents' / arm
    for name, contents in files.items():
        dest = folder / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(contents)
    ARM_DIRS[arm] = folder
ARM_HASHES = {arm: {rel: sha((ARM_DIRS[arm] / rel).read_bytes()) for rel in files}
              for arm, files in ARM_FILES.items()}
assert ARM_HASHES['baseline'] == EXPERIMENT['arms']['baseline']['file_hashes'], 'baseline bytes changed'
assert ARM_HASHES['localization_prepass'] == ARM_HASHES['baseline'], 'localization arm must keep baseline budgets/prompt'
assert ARM_HASHES['uncapped_calls']['configs/sampling.yaml'] == ARM_HASHES['baseline']['configs/sampling.yaml']
assert ARM_HASHES['uncapped_calls']['agent.yaml'] == ARM_HASHES['baseline']['agent.yaml']
wj('arm_hashes.json', ARM_HASHES)

# Pin Rich's Pygments to the version in its source poetry.lock; no network and no gold labels.
PIN_ROOTS = {}
for version, encoded in PYGMENTS_BUNDLES.items():
    folder = OUT / 'vendor' / ('pygments-' + version)
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(encoded)), mode='r:gz') as tf:
        tf.extractall(folder, filter='data')
    assert (folder / 'pygments/__init__.py').is_file()
    PIN_ROOTS[version] = folder
wj('environment_repair.json', {'pygments_by_task': PYGMENTS_BY_TASK,
                              'source': 'per-task base snapshot poetry.lock',
                              'src_layout': True, 'gold_used_by_ranker': False})

all_tasks = {t.instance_id: t for t in load_tasks(DATA_DIR / 'tasks.jsonl')}
panel = [all_tasks[i] for i in EXPERIMENT['panel']]
assert len(panel) == len(EXPERIMENT['panel']), 'panel task missing'
CURRENT = {'task_id': None, 'repo': ''}
original_exec = SubprocessManager.exec
origin_records = []


def src_layout_exec(self, sandbox_id, command, *args, **kwargs):
    workspace = self.sandboxes[sandbox_id]['workspace']
    paths = [str(workspace / 'src'), str(workspace)]
    if CURRENT['repo'] == 'rich':
        paths.insert(0, str(PIN_ROOTS[PYGMENTS_BY_TASK[CURRENT['task_id']]]))
    prefix = 'export PYTHONPATH=' + shlex.quote(':'.join(paths)) + '\n'
    if '-m pytest ' in command:
        modules = ['requests', 'httpx', 'fastapi', 'rich']
        probe = ('import importlib.util,json; print(json.dumps({m: getattr(importlib.util.find_spec(m), "origin", None) '
                 'for m in %r}))' % modules)
        if CURRENT['repo'] == 'rich':
            probe = ('import importlib.util,json,pygments; print(json.dumps({m: getattr(importlib.util.find_spec(m), "origin", None) '
                     'for m in %r} | {"pygments": pygments.__version__, "pygments_origin": pygments.__file__}))' % modules)
        observed = original_exec(self, sandbox_id, prefix + 'python3 -s -c ' + shlex.quote(probe))
        origin_records.append({'task_id': CURRENT['task_id'], 'repo': CURRENT['repo'],
                               'module_origins': observed.stdout, 'probe_error': observed.stderr})
        wj('import_origins.json', origin_records)
    return original_exec(self, sandbox_id, prefix + command, *args, **kwargs)


SubprocessManager.exec = src_layout_exec

# Deterministic ranker from a clean snapshot. Only problem_statement and source enter; gold never does.
def rank_task(task):
    from collections import Counter
    namespace = {'__name__': 'embedded_ranker'}
    exec(RANKER_SOURCE, namespace)
    docs = {}
    started = time.monotonic()
    with tarfile.open(DATA_DIR / 'snapshots' / (task.instance_id + '.tgz'), 'r|gz') as tf:
        for member in tf:
            name = member.name.removeprefix('./')
            if member.isfile() and namespace['source_path'](name) and member.size < 2_000_000:
                source = tf.extractfile(member).read().decode('utf-8', errors='replace')
                docs[name] = (Counter(namespace['tokens'](name + '\n' + source)),
                              Counter(re.findall(r'[A-Za-z_][A-Za-z_0-9]*', source)))
    rankings, terms = namespace['rank_documents'](docs, task.problem_statement)
    return {'task_id': task.instance_id, 'candidates': rankings['fusion'][:10],
            'source_files': len(docs), 'seconds': time.monotonic() - started,
            'ranker_sha256': sha(RANKER_SOURCE), 'gold_used': False}


GUIDANCE = ('\n\n## Lexical localization candidates (host-side screen, not submission-ready)\n'
            'A deterministic ranker ran on the clean base snapshot using only this problem statement and source paths. '
            'These are candidates, not answers; verify by reading source and following imports before editing.\n')
RANKINGS, LOCALIZED = {}, {}
for task in panel:
    try:
        ranking = rank_task(task)
        RANKINGS[task.instance_id] = ranking
        guidance = GUIDANCE + ''.join('- `%s`\n' % p for p in ranking['candidates'])
        update = {'problem_statement': task.problem_statement + guidance}
        LOCALIZED[task.instance_id] = (task.model_copy(update=update) if hasattr(task, 'model_copy')
                                       else dataclasses.replace(task, **update))
    except Exception:
        blockers.append({'task_id': task.instance_id, 'stage': 'ranker', 'error': traceback.format_exc()})
wj('rankings.json', RANKINGS)
assert not blockers, 'localization prepass failed; aborting before controls/model'
assert all(LOCALIZED[t.instance_id].problem_statement != t.problem_statement for t in panel)

# Controls run twice per label; every failure is retained with full verifier output.
def run_sync(fn, **kwargs):
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(fn(**kwargs))).result()


def _int(value):
    return None if value is None else int(value)


def _num(value):
    return None if value is None else float(value)


def config_for(folder, result_dir, limits):
    limits_obj, constraints = build_submission_limits()
    return EvalConfig(tasks_path=DATA_DIR / 'tasks.jsonl', snapshots_dir=DATA_DIR / 'snapshots',
        results_dir=result_dir, submission_dir=folder, models=ModelRegistry(), sandbox='subprocess',
        timeout_seconds=_int(limits.get('timeout_seconds')), max_tool_calls=_int(limits.get('max_tool_calls')),
        max_time_minutes=_num(limits.get('max_time_minutes')), max_turns=_int(limits.get('max_turns')),
        limits=limits_obj, generation_constraints=constraints,
        context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        events_compaction_config=EventsCompactionConfig(compaction_interval=15, overlap_size=2,
            token_threshold=14336, event_retention_size=5),
        graph_dir=str(DATA_DIR / 'graphs'), embeddings_dir=str(DATA_DIR / 'embeddings'),
        wheels_dir=DATA_DIR / 'wheels', verbose=False, display_mode='quiet')


def save_record(kind, arm, task, run, result=None, error=None):
    rec = {'kind': kind, 'arm': arm, 'task_id': task.instance_id, 'repo': task.repo, 'run': run,
           'recorded_at': datetime.now(timezone.utc).isoformat(),
           'session_elapsed_seconds': time.monotonic() - SESSION_STARTED}
    if result is not None:
        data = result.model_dump(exclude={'trace'})
        folder = OUT / kind / arm
        folder.mkdir(parents=True, exist_ok=True)
        (folder / ('%s.r%d.json' % (task.instance_id, run))).write_text(json.dumps(data, indent=2, default=str) + '\n')
        (folder / ('%s.r%d.patch' % (task.instance_id, run))).write_text(result.agent_patch or '')
        rec.update({k: data.get(k) for k in ['resolved', 'test_exit_code', 'duration_seconds', 'tool_calls',
                                             'total_llm_calls', 'error', 'trace_json_path', 'test_output']})
        rec['patch_chars'] = len(result.agent_patch or '')
    if error is not None:
        rec.update(resolved=False, error=error, infrastructure_error=True)
    records.append(rec)
    wj('records.json', records)
    return rec


def evaluation_only(evaluator, patch):
    async def provided(*args, **kwargs):
        return patch, None, SessionTrace()
    evaluator._run_agent_sandbox = provided
    return evaluator


def behavioral_failure(result):
    text = result.test_output or ''
    broken = re.search(r'ModuleNotFoundError|ImportError|ERROR collecting|errors? during collection', text, re.I)
    return (not result.resolved and result.test_exit_code == 1 and bool(re.search(r'\b[1-9]\d* failed\b', text))
            and not broken)


controls, valid_ids = [], []
stage = 'controls'
server = None
inference_started = False
try:
    for task in panel:
        if time.monotonic() - SESSION_STARTED > GLOBAL_CAP_SECONDS:
            blockers.append({'task_id': task.instance_id, 'stage': 'controls', 'error': 'global 3h time cap'})
            break
        CURRENT.update(task_id=task.instance_id, repo=task.repo.split('/')[-1])
        outcomes = {'gold': [], 'empty': []}
        for label, patch in [('gold', task.patch or ''), ('empty', '')]:
            for run in range(1, CONTROL_RUNS + 1):
                evaluator = evaluation_only(Evaluator(config_for(ARM_DIRS['baseline'],
                    OUT / 'controls' / label, EXPERIMENT['arms']['baseline']['limits'])), patch)
                try:
                    result = run_sync(evaluator.evaluate_task, task=task)
                    save_record('controls', label, task, run, result)
                    outcomes[label].append(result)
                except Exception:
                    save_record('controls', label, task, run, error=traceback.format_exc())
                finally:
                    evaluator.docker.cleanup_all()
        gold_ok = len(outcomes['gold']) == CONTROL_RUNS and all(r.resolved and r.test_exit_code == 0 for r in outcomes['gold'])
        empty_ok = len(outcomes['empty']) == CONTROL_RUNS and all(behavioral_failure(r) for r in outcomes['empty'])
        valid = bool(gold_ok and empty_ok)
        reason = 'valid' if valid else ('gold not resolved/exit0 or empty not exit1 behavioral failure' if outcomes else 'control exception')
        controls.append({'task_id': task.instance_id, 'valid': valid, 'reason': reason,
                         'gold_exits': [r.test_exit_code for r in outcomes['gold']],
                         'empty_exits': [r.test_exit_code for r in outcomes['empty']],
                         'empty_behavioral': [behavioral_failure(r) for r in outcomes['empty']]})
        wj('controls.json', controls)
        if valid:
            valid_ids.append(task.instance_id)
        else:
            blockers.append({'task_id': task.instance_id, 'stage': 'controls', 'error': reason})
    all_valid = len(valid_ids) == len(panel) and not blockers
    if not all_valid:
        stage = 'blocked'
        raise RuntimeError('CPU preflight invalid for %d/%d tasks; no model/GPU action taken.' %
                           (len(panel) - len(valid_ids), len(panel)))
    stage = 'server'
    import torch
    import litellm
    from adk_submission import VllmConfig, VllmServer
    assert torch.cuda.device_count() == 4
    litellm.drop_params = True
    model_name = 'gemma-4-31b-it-qat-w4a16-ct'
    candidates = [Path('/kaggle/input/models/google/gemma-4') / case / model_name / '2'
                  for case in ('other', 'Other')]
    model_path = next(p for p in candidates if (p / 'config.json').exists())
    server = VllmServer(VllmConfig(model=str(model_path), port=8000, host='127.0.0.1',
        tool_call_parser='gemma4', reasoning_parser='gemma4', max_model_len=32768,
        dtype='bfloat16', gpu_memory_utilization=0.8, enable_auto_tool_choice=True,
        enable_lora=False, tensor_parallel_size=4, startup_timeout=900,
        extra_args=['--seed', '3407']))
    server.start()
    models = server.create_model_registry(aliases=[model_name], model_prefix='openai/', api_key='EMPTY')
    stage = 'inference'
    inference_started = True
    for index, task in enumerate(panel):
        shift = index % len(ARM_NAMES)
        order = ARM_NAMES[shift:] + ARM_NAMES[:shift]
        needed = sum(EXPERIMENT['arms'][arm]['limits']['max_time_minutes'] * 60 + 60 for arm in order)
        if GLOBAL_CAP_SECONDS - (time.monotonic() - SESSION_STARTED) < needed:
            stage = 'time_cap'
            break
        CURRENT.update(task_id=task.instance_id, repo=task.repo.split('/')[-1])
        for arm in order:
            cfg = config_for(ARM_DIRS[arm], OUT / 'inference' / arm, EXPERIMENT['arms'][arm]['limits'])
            cfg.models = models
            if arm == 'localization_prepass':
                # Charge CPU localization against the session allowance.
                cfg.budget = dataclasses.replace(cfg.budget,
                    time_minutes=max(0.001, cfg.budget.time_minutes - RANKINGS[task.instance_id]['seconds'] / 60))
            evaluator = Evaluator(cfg)
            try:
                result = run_sync(evaluator.evaluate_task,
                    task=LOCALIZED[task.instance_id] if arm == 'localization_prepass' else task)
                save_record('inference', arm, task, 1, result)
            except Exception:
                save_record('inference', arm, task, 1, error=traceback.format_exc())
            finally:
                evaluator.docker.cleanup_all()
    else:
        stage = 'complete' 
except Exception:
    exceptions.append(traceback.format_exc())
    if stage != 'blocked':
        stage = 'blocked'
    raise
finally:
    if server is not None:
        (OUT / 'vllm.log').write_text(server._read_captured_output())
        server.stop()
    plan, paired = [], {}
    for index, task in enumerate(panel):
        shift = index % len(ARM_NAMES)
        order = ARM_NAMES[shift:] + ARM_NAMES[:shift]
        block_seconds = sum((EXPERIMENT['arms'][a]['limits'].get('max_time_minutes') or 0) * 60 + 60 for a in order)
        plan.append({'task_id': task.instance_id, 'arm_order': order, 'paired_key': task.instance_id,
                     'require_remaining_seconds_for_block': block_seconds,
                     'limits': {a: EXPERIMENT['arms'][a]['limits'] for a in order}})
        paired[task.instance_id] = {a: {'status': 'unmeasured', 'paired_key': task.instance_id} for a in ARM_NAMES}
    wj('plan.json', plan)
    for rec in records:
        if rec['kind'] == 'inference':
            paired[rec['task_id']][rec['arm']] = rec
    wj('paired_index.json', paired)
    wj('launch.json', {'launched': inference_started, 'gpu_quota_hours': EXPERIMENT['gpu_quota_hours'],
                       'reason': EXPERIMENT['scope']})
    wj('summary.json', {'stage': stage, 'panel': EXPERIMENT['panel'], 'valid_task_ids': valid_ids,
        'controls': controls, 'blockers': blockers, 'exceptions': exceptions,
        'manifest_sha256': EXPERIMENT['manifest_sha256'], 'ranker_source_sha256': sha(RANKER_SOURCE),
        'baseline_source_sha256': EXPERIMENT['baseline_source_sha256'], 'arm_hashes': ARM_HASHES,
        'limits': EXPERIMENT['limits'], 'global_cap_seconds': GLOBAL_CAP_SECONDS,
        'session_seconds': time.monotonic() - SESSION_STARTED,
        'control_runs': CONTROL_RUNS, 'launched': inference_started, 'gpu_quota_hours': EXPERIMENT['gpu_quota_hours'],
        'note': EXPERIMENT['scope'] + ' Localization prepass is a host-side mechanism screen, not submission-ready.'})
    print(json.dumps({'stage': stage, 'valid': len(valid_ids), 'of': len(panel), 'blockers': len(blockers)}), flush=True)
