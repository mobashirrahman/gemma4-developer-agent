"""Build the private A/B notebook: budget_fit 31B base vs base + D50 pilot LoRA, 10 held-out validated tasks, 1 attempt per arm."""
import ast
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import textwrap

import nbformat

from build_submission import baseline_files

ROOT = Path(__file__).resolve().parents[1]
K = 1
ADAPTER = 'd50_pilot'
ADAPTER_DATASET = 'mdmobashirrahman/gemma4-d50-pilot-adapter'
CONCURRENCY = 4
SESSION_HARD_SECONDS = 4 * 3600      # kernel timeout (quota: 2 quota-h per hour)
LAUNCH_STOP_SECONDS = 3 * 3600        # no new attempts after 3 h of session wall time
SLUG = 'gemma-4-d50-pilot-eval'


def code(source):
    source = textwrap.dedent(source).strip()
    ast.parse(source)
    return nbformat.v4.new_code_cell(source)


def main():
    panel = json.loads((ROOT / 'research/analysis/validated_panel.json').read_text())
    heldout = set(panel['split']['heldout_eval'])
    dev = ['fastapi_11194', 'fastapi_14306', 'requests_7309', 'rich_3105']
    assert len(dev) == 4 and set(dev) <= heldout
    files = baseline_files()
    adapter_files = dict(files)
    assert files['agent.yaml'].count('model: gemma-4-31b-it-qat-w4a16-ct\n') == 1 and 'adapter:' not in files['agent.yaml']
    adapter_files['agent.yaml'] = files['agent.yaml'].replace(
        'model: gemma-4-31b-it-qat-w4a16-ct\n', 'model: gemma-4-31b-it-qat-w4a16-ct\nadapter: ' + ADAPTER + '\n')
    arms = {'base': files, 'adapter': adapter_files}
    sampling = files['configs/sampling.yaml']
    manifest = {
        'created_at': datetime.now(timezone.utc).isoformat(), 'experiment': 'd50-pilot-eval', 'adapter': ADAPTER, 'adapter_dataset': ADAPTER_DATASET,
        'arms_description': {'base': 'budget_fit, no adapter', 'adapter': 'budget_fit + agent.yaml adapter: ' + ADAPTER},
        'agent': 'budget_fit', 'model': 'gemma-4-31b-it-qat-w4a16-ct', 'task_ids': dev,
        'heldout_excluded': [], 'attempts_per_task': K, 'concurrency': CONCURRENCY,
        'agent_sha256': {a: {p: hashlib.sha256(s.encode()).hexdigest() for p, s in f.items()} for a, f in arms.items()},
        'sampling': {'temperature': 0.2, 'top_p': 0.95, 'thinking_budget': 4096, 'max_output_tokens': 8192},
        'sampling_note': 'Agent temperature is 0.2 (non-zero): the agent config is used unchanged for every attempt; '
                         'no override applied. Attempts differ only through sampling randomness.',
        'budgets': {'max_tool_calls': 28, 'max_time_minutes': 8, 'max_turns': 80, 'timeout_seconds': 240},
        'environment': 'Repository src/ before root on sandbox PYTHONPATH (CPU-control-verified repair)',
        'session_hard_limit_seconds': SESSION_HARD_SECONDS, 'launch_stop_seconds': LAUNCH_STOP_SECONDS,
        'order': 'task-major, arm order alternated per task, so a timeout leaves complete pairs',
        'serving': 'One vLLM server (enable_lora, max_loras 8, max_lora_rank 128, TP4) serves both arms; adapters discovered from the adapter arm directory.',
        'resume': 'Attach a prior run output as a dataset; completed (task, attempt) records found under /kaggle/input are copied and skipped.',
    }
    assert 'temperature: 0.2' in sampling
    official_path = next((ROOT / 'research/notebooks/ryanholbrook__getting-started-gemma-4-developer-agent').glob('*.ipynb'))
    official = nbformat.read(official_path, as_version=4)
    docker_image = json.loads((official_path.parent / 'api_metadata.json').read_text())['dockerImage']
    install = next(c.source for c in official.cells if c.cell_type == 'code' and 'Installing {len(wheels)} wheels' in c.source)
    src_repair = nbformat.read(ROOT / 'notebooks/src_controls/controls.ipynb', as_version=4).cells[5].source
    assert 'SubprocessManager.exec = src_layout_exec' in src_repair
    # The control notebook's import-origin probe refers to a per-task global; the rollout needs only the PYTHONPATH repair.
    src_repair = '''
import shlex
from swegemma.sandbox import SubprocessManager
original_exec = SubprocessManager.exec

def src_layout_exec(self, sandbox_id, command, *args, **kwargs):
    workspace = self.sandboxes[sandbox_id]['workspace']
    pythonpath = str(workspace / 'src') + ':' + str(workspace)
    return original_exec(self, sandbox_id, 'export PYTHONPATH=' + shlex.quote(pythonpath) + '\\n' + command, *args, **kwargs)

SubprocessManager.exec = src_layout_exec
print('Local development environment repair enabled; verification and labels unchanged.', flush=True)
'''
    cells = [
        nbformat.v4.new_markdown_cell(
            '# A/B: Budget-Fit base vs base + D50 pilot LoRA (rank 16), held-out panel\n\n'
            f'Private, offline, gemma-4-31b-it-qat-w4a16-ct on L4x4. Two arms on the {len(dev)} HELD-OUT validated tasks, one attempt per arm, '
            f'{CONCURRENCY} concurrent: (base) the exact Budget-Fit baseline; (adapter) the same files plus `adapter: {ADAPTER}` in agent.yaml. '
            'The adapter is the D50 QLoRA pilot (rank 16, 0.52M own + 0.53M DeepSeek V4.1 Flash teacher tokens) trained on the unquantized 31B, mounted from a private dataset. '
            'Same budgets, same sampling, src/ repair, one vLLM server (LoRA enabled) for both arms. Each attempt writes its record, patch and ATIF trace immediately; '
            'resolved flags and resolved vLLM flags are saved. Resumable via an attached previous output.\n\n'
            'Credits: Ryan Holbrook’s official starter and verracodeguacas’s Budget-Fit agent (Apache-2.0).'),
        code('import time, sys\nSESSION_STARTED = time.monotonic()\nprint(sys.version, flush=True)\n'
             'assert sys.version_info[:2] == (3, 12), "Official wheelhouse requires Python 3.12; pin the official starter image."'),
        code(install),
        code(f'EXPERIMENT = {manifest!r}\nEXPERIMENT_ARM_FILES = {arms!r}'),
        code('''
            import asyncio, collections, concurrent.futures, glob, json, shutil, threading, traceback
            from datetime import datetime, timezone
            from pathlib import Path
            import yaml
            from adk_submission import ModelRegistry, discover_declared_models
            from google.adk.agents.context_cache_config import ContextCacheConfig
            from google.adk.apps._configs import EventsCompactionConfig
            from swegemma.config import EvalConfig, build_submission_limits
            from swegemma.evaluate import Evaluator
            from swegemma.models import load_tasks

            DATA_DIR = Path('/kaggle/input/competitions/gemma-4-developer-agent')
            OUT = Path('/kaggle/working/distill_ab')
            ATT = OUT / 'attempts'
            ATT.mkdir(parents=True, exist_ok=True)
            (OUT / 'manifest.json').write_text(json.dumps(EXPERIMENT, indent=2))
            ARM_DIRS = {}
            for arm, files in EXPERIMENT_ARM_FILES.items():
                folder = OUT / 'agents' / arm
                for name, text in files.items():
                    p = folder / name
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(text)
                assert discover_declared_models(folder) == {EXPERIMENT['model']}
                ARM_DIRS[arm] = folder
            _src = sorted(Path('/kaggle/input').glob('**/adapter_config.json'))
            _want = EXPERIMENT['adapter']
            _src = [p for p in _src if any(k in str(p).lower() for k in
                    ('teichai', _want.lower(), _want.replace('_', '-').lower()))]
            assert len(_src) == 1, f'expected one adapter_config.json, found {[str(p) for p in _src]}'
            assert len(_src) == 1, _src
            shutil.copytree(_src[0].parent, ARM_DIRS['adapter'] / 'adapters' / EXPERIMENT['adapter'])
            print('adapter files:', sorted(p.name for p in (ARM_DIRS['adapter'] / 'adapters' / EXPERIMENT['adapter']).iterdir()), flush=True)
            all_tasks = {t.instance_id: t for t in load_tasks(DATA_DIR / 'tasks.jsonl')}
            dev_tasks = [all_tasks[i] for i in EXPERIMENT['task_ids']]

            # Resume: copy completed attempts from any previous output attached under /kaggle/input.
            done = set()
            for rec_path in glob.glob('/kaggle/input/**/attempts/*/record.json', recursive=True):
                src = Path(rec_path).parent
                try:
                    rec = json.loads((src / 'record.json').read_text())
                except Exception:
                    continue
                if rec.get('infrastructure_error') or 'task_id' not in rec or 'arm' not in rec:
                    continue
                key = (rec['task_id'], rec['arm'])
                if key in done or rec['task_id'] not in EXPERIMENT['task_ids']:
                    continue
                dest = ATT / src.name
                if not dest.exists():
                    shutil.copytree(src, dest)
                done.add(key)
            print('RESUMED attempts:', len(done), flush=True)
            for p in ATT.glob('*/record.json'):
                rec = json.loads(p.read_text())
                if not rec.get('infrastructure_error'):
                    done.add((rec['task_id'], rec['arm']))

            def run_sync(fn, **kwargs):
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    return pool.submit(lambda: asyncio.run(fn(**kwargs))).result()

            def config_for(result_dir, models, arm):
                limits, constraints = build_submission_limits()
                cfg = yaml.safe_load((ARM_DIRS[arm] / 'eval_config.yaml').read_text())['evaluation']
                return EvalConfig(
                    tasks_path=DATA_DIR / 'tasks.jsonl', snapshots_dir=DATA_DIR / 'snapshots',
                    results_dir=result_dir, submission_dir=ARM_DIRS[arm], models=models, sandbox='subprocess',
                    timeout_seconds=cfg['timeout_seconds'], max_tool_calls=cfg['max_tool_calls'],
                    max_time_minutes=cfg['max_time_minutes'], max_turns=cfg['max_turns'],
                    limits=limits, generation_constraints=constraints, adapter_manifest=adapters,
                    context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
                    events_compaction_config=EventsCompactionConfig(compaction_interval=15, overlap_size=2,
                        token_threshold=14336, event_retention_size=5),
                    graph_dir=str(DATA_DIR / 'graphs'), embeddings_dir=str(DATA_DIR / 'embeddings'),
                    wheels_dir=DATA_DIR / 'wheels', verbose=False, display_mode='quiet')

            def load_observation(step):
                obs = step.get('observation')
                if not isinstance(obs, dict):
                    return None
                content = obs.get('content')
                if isinstance(content, str):
                    try:
                        return json.loads(content)
                    except ValueError:
                        return {'unparsed': content[:200]}
                return content if isinstance(content, dict) else None

            def classify(payload):
                if payload is None:
                    return 'no_observation'
                if isinstance(payload, dict):
                    if payload.get('error'):
                        text = str(payload.get('error'))
                    elif payload.get('status') == 'error':
                        text = str(payload.get('error_message') or payload.get('error_type') or '')
                    else:
                        return 'ok'
                else:
                    text = str(payload)
                if 'mandatory input parameters are not present' in text:
                    return 'missing_argument'
                if 'No changes to apply' in text or 'old_string and new_string are identical' in text:
                    return 'no_change'
                if 'FileEditError' in text:
                    return 'edit_error'
                if 'CommandError' in text:
                    return 'command_error'
                return 'other_error'

            def trace_stats(path):
                try:
                    steps = json.loads(Path(path).read_text())['steps']
                except Exception:
                    return None
                tools, status = collections.Counter(), collections.Counter()
                for step in steps:
                    st = classify(load_observation(step))
                    for call in step.get('tool_calls') or []:
                        tools[call.get('function_name')] += 1
                        status[st] += 1
                return {'tool_call_counts': dict(tools), 'status_counts': dict(status),
                        'rejected_calls': status['missing_argument'] + status['no_change'] + status['edit_error']}
        '''),
        code(src_repair),
        code('''
            import litellm, torch
            from adk_submission import VllmConfig, VllmServer, discover_adapters
            from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS
            assert torch.cuda.device_count() == 4, 'This run requires L4 x4.'
            print('GPUS:', [torch.cuda.get_device_name(i) for i in range(4)], flush=True)
            litellm.drop_params = True
            name = EXPERIMENT['model']
            model_path = Path('/kaggle/input/models/google/gemma-4/other') / name / '2'
            assert model_path.is_dir(), model_path
            cfg = VllmConfig(model=str(model_path), port=8000, host='127.0.0.1', extra_args=(),
                tool_call_parser='gemma4', reasoning_parser='gemma4', max_model_len=32768,
                dtype='bfloat16', gpu_memory_utilization=0.90, enable_auto_tool_choice=True,
                enable_lora=True, max_loras=8, max_lora_rank=128, tensor_parallel_size=4,
                startup_timeout=2700)
            adapters = discover_adapters(str(ARM_DIRS['adapter']), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
            assert set(adapters.adapters) == {EXPERIMENT['adapter']}, adapters.adapters
            server_instance = VllmServer(cfg, adapter_manifest=adapters)
            (OUT / 'vllm_cmd.json').write_text(json.dumps(server_instance.build_cmd(), indent=1))
            print('resolved vLLM cmd:', ' '.join(server_instance.build_cmd()), flush=True)
            try:
                server_instance.start()
                models = server_instance.create_model_registry(aliases=[name], model_prefix='openai/', api_key='EMPTY')
                print('vLLM ready:', server_instance.base_url, flush=True)
            except Exception:
                server_instance.stop()
                raise
        '''),
        code('''
            queue = []
            for i, t in enumerate(dev_tasks):   # task-major, arm order alternates so partial runs stay paired
                for arm in (['base', 'adapter'] if i % 2 == 0 else ['adapter', 'base']):
                    if (t.instance_id, arm) not in done:
                        queue.append((t, arm))
            queue_lock, write_lock = threading.Lock(), threading.Lock()
            consecutive = {'errors': 0}
            stop = threading.Event()
            print('TODO attempts:', len(queue), 'of', len(dev_tasks) * 2, flush=True)

            def run_attempt(task, arm):
                folder = ATT / f'{task.instance_id}__{arm}'
                folder.mkdir(parents=True, exist_ok=True)
                rec = {'task_id': task.instance_id, 'repo': task.repo, 'arm': arm,
                       'temperature': EXPERIMENT['sampling']['temperature'],
                       'started_at': datetime.now(timezone.utc).isoformat(),
                       'session_elapsed_seconds_at_start': time.monotonic() - SESSION_STARTED}
                evaluator = Evaluator(config_for(folder / 'run', models, arm))
                started = time.monotonic()
                try:
                    result = run_sync(evaluator.evaluate_task, task=task)
                    data = result.model_dump(exclude={'trace'})
                    (folder / 'result.json').write_text(json.dumps(data, indent=2, default=str))
                    (folder / 'patch.diff').write_text(result.agent_patch or '')
                    trace_src = next(iter(sorted((folder / 'run').rglob('trace_*.json'))), None)
                    if trace_src:
                        shutil.copy(trace_src, folder / 'trace_atif.json')
                    rec.update({k: data.get(k) for k in ['resolved', 'status', 'test_exit_code', 'tool_calls',
                                                         'total_llm_calls', 'total_tokens']})
                    rec['agent_error'] = data.get('error_message')
                    rec['patch_chars'] = len(result.agent_patch or '')
                    rec['has_trace'] = trace_src is not None
                    stats = trace_stats(folder / 'trace_atif.json') if trace_src else None
                    if stats:
                        rec.update(stats)
                    rec['agent_duration_seconds'] = data.get('duration_seconds')
                    rec['infrastructure_error'] = bool(data.get('error_message')) and not (result.agent_patch or '')
                except Exception:
                    rec.update(resolved=False, infrastructure_error=True, error=traceback.format_exc())
                finally:
                    evaluator.docker.cleanup_all()
                    shutil.rmtree(folder / 'run' / 'workspaces', ignore_errors=True)
                rec['wall_seconds'] = time.monotonic() - started
                rec['finished_at'] = datetime.now(timezone.utc).isoformat()
                (folder / 'record.json').write_text(json.dumps(rec, indent=2, default=str))
                with write_lock:
                    print(json.dumps({k: rec.get(k) for k in ['task_id', 'arm', 'resolved', 'tool_calls',
                          'rejected_calls', 'wall_seconds', 'infrastructure_error']}, default=str), flush=True)
                    consecutive['errors'] = consecutive['errors'] + 1 if rec.get('infrastructure_error') else 0
                    if consecutive['errors'] >= 6:
                        stop.set()

            def worker():
                while not stop.is_set():
                    if time.monotonic() - SESSION_STARTED > EXPERIMENT['launch_stop_seconds']:
                        return
                    with queue_lock:
                        if not queue:
                            return
                        task, arm = queue.pop(0)
                    run_attempt(task, arm)

            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=EXPERIMENT['concurrency']) as pool:
                    for f in [pool.submit(worker) for _ in range(EXPERIMENT['concurrency'])]:
                        f.result()
            finally:
                server_instance.stop()
                recs = [json.loads(p.read_text()) for p in sorted(ATT.glob('*/record.json'))]
                (OUT / 'records.json').write_text(json.dumps(recs, indent=2, default=str))
                summary = {'completed_at': datetime.now(timezone.utc).isoformat(),
                           'session_seconds': time.monotonic() - SESSION_STARTED, 'attempt_records': len(recs),
                           'resolved': {a: sum(bool(r.get('resolved')) for r in recs if r.get('arm') == a) for a in ('base', 'adapter')},
                           'infrastructure_errors': sum(bool(r.get('infrastructure_error')) for r in recs),
                           'remaining_in_queue': len(queue), 'stopped_on_errors': stop.is_set()}
                (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
                print(json.dumps(summary), flush=True)
        '''),
    ]
    nb = nbformat.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
    for i, c in enumerate(nb.cells):
        c.setdefault('id', f'cell-{i}')
    nbformat.validate(nb)
    folder = ROOT / 'notebooks/d50_pilot_eval'
    folder.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, folder / 'ab.ipynb')
    (folder / 'ab_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    metadata = {'id': 'mdmobashirrahman/' + SLUG, 'title': 'Gemma 4 D50 Pilot Eval', 'code_file': 'ab.ipynb',
                'language': 'python', 'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': True,
                'enable_internet': False, 'docker_image': docker_image, 'docker_image_pinning_type': 'original',
                'competition_sources': ['gemma-4-developer-agent'],
                'dataset_sources': ['metric/gemma-4-developer-agent-wheelhouse', ADAPTER_DATASET],
                'model_sources': [f"google/gemma-4/Other/{manifest['model']}/2"], 'kernel_sources': []}
    (folder / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(folder / 'ab.ipynb', len(dev), 'pilot dev tasks')


if __name__ == '__main__':
    main()
