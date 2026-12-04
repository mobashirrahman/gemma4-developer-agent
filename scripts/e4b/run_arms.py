"""Run agent arms on competition tasks with the official harness (box side).

Port of notebooks/opus_ws_e4b-v3/experiment.ipynb as a resumable CLI.

  python run_arms.py --data /content/data --model /content/model --out /content/out \
      --arms base=agents/budget_fit_e4b cf=agents/lit_e4b_cf_think2k \
      --tasks tasks.json --draws 3 --concurrency 4
  python run_arms.py ... --controls          # gold/empty controls only, no GPU

One JSON line per (kind, arm, draw, task) in <out>/records.jsonl. Already recorded keys are skipped,
so the run can be restarted after a disconnect. Arm order rotates per task.
"""
from __future__ import annotations

import argparse, asyncio, concurrent.futures, json, os, threading, time, traceback
from datetime import datetime, timezone
from pathlib import Path

for k, v in {'LITELLM_LOCAL_MODEL_COST_MAP': 'True', 'TRANSFORMERS_NO_TF': '1', 'VLLM_WORKER_MULTIPROC_METHOD': 'spawn',
             'VLLM_ENGINE_READY_TIMEOUT_S': '1200', 'VLLM_NO_USAGE_STATS': '1', 'OTEL_SDK_DISABLED': 'true',
             'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}.items():
    os.environ.setdefault(k, v)

import yaml  # noqa: E402

LOCK = threading.Lock()
STARTED = time.monotonic()


def patch_subprocess_setup(data: Path):
    """The harness skips test-dependency setup for the subprocess sandbox. The scorer (Docker) injects all task
    wheels into site-packages (emulated once by bootstrap.sh in system python3.12) and then runs
    `sandbox/setup.py --fast-path <repo>` (workspace .pth, pytest.ini, conftest, editable install). Run that here."""
    import swegemma.evaluate as sev
    from swegemma.harness import container_setup as cs
    src = (data / 'sandbox/setup.py').read_text()
    patched = data / 'sandbox/setup_subprocess.py'
    patched.write_text(src.replace('WHEELS_DIR = Path("/wheels")', f'WHEELS_DIR = Path({str(data / "wheels")!r})'))
    orig = cs.install_test_dependencies
    import shutil
    resolver = Path(__file__).resolve().parent / 'sandbox_resolve.py'
    # SubprocessSandbox.exec rewrites /usr/local/bin to the sandbox venv, so use a copy of uv elsewhere.
    uv = Path(os.environ.get('E4B_ROOT', '/content/e4b')) / 'bin/uv'
    if not uv.exists():
        uv.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(shutil.which('uv'), uv)

    def install(docker, container_id, repo='', *, fast_path=True, config=None):
        if type(docker).__name__ in {'SubprocessManager', 'SubprocessSandbox'}:
            res = docker.exec(container_id, f'python3 {patched} --fast-path --workspace /workspace {repo}'.strip())
            if res.exit_code != 0:
                print(f'[setup.py] {repo} exit {res.exit_code}: {(res.stderr or "")[-500:]}', flush=True)
            res = docker.exec(container_id, f'python3 {resolver} {data / "wheels"} {uv}')
            if res.exit_code != 0 or 'failed:' in (res.stderr or ''):
                print(f'[resolve] {repo}: {(res.stdout or "").strip()} {(res.stderr or "")[-300:]}', flush=True)
            return
        return orig(docker, container_id, repo, fast_path=fast_path, config=config)

    import importlib, pkgutil, swegemma
    for m in pkgutil.walk_packages(swegemma.__path__, 'swegemma.'):
        try:
            mod = importlib.import_module(m.name)
        except Exception:
            continue
        if getattr(mod, 'install_test_dependencies', None) is orig:
            mod.install_test_dependencies = install
    sev.install_test_dependencies = install

    # Sandbox venvs must come from the CPython 3.13 that mirrors the scorer image (task wheels are cp313).
    sbx_file = Path(os.environ.get('E4B_ROOT', '/content/e4b')) / 'sandbox_python'
    if sbx_file.exists():
        import subprocess, types
        import swegemma.sandbox.subprocess as ssp
        sbx = sbx_file.read_text().strip()

        def create(env_dir, system_site_packages=False, clear=False, symlinks=False, with_pip=False, **_):
            # Always inherit the clean 3.13 base (it holds the scorer-image packages and task wheels).
            cmd = [sbx, '-m', 'venv', '--system-site-packages']
            cmd += ['--clear'] if clear else []
            cmd += ['--symlinks'] if symlinks else ['--copies']
            cmd += [] if with_pip else ['--without-pip']
            subprocess.run(cmd + [str(env_dir)], check=True, capture_output=True)

        ssp.venv = types.SimpleNamespace(create=create, EnvBuilder=getattr(ssp.venv, 'EnvBuilder', None))
        # Stop the sandbox from writing _host_env.pth, which would expose the harness's own 3.12 site-packages.
        for name in ('SubprocessManager', 'SubprocessSandbox'):
            cls = getattr(ssp, name, None)
            if cls is None:
                continue
            init = cls.__init__

            def __init__(self, *args, _init=init, **kw):
                _init(self, *args, **kw)
                self.system_site_packages = False
            cls.__init__ = __init__


def arm_limits(folder: Path) -> dict:
    ev = (yaml.safe_load((folder / 'eval_config.yaml').read_text()) or {}).get('evaluation', {})
    lim = {'timeout_seconds': ev.get('timeout_seconds', 240), 'max_tool_calls': ev.get('max_tool_calls', 28),
           'max_time_minutes': ev.get('max_time_minutes', 5), 'max_turns': ev.get('max_turns', 80)}
    assert lim['max_time_minutes'] <= 5, f'{folder}: E4B arms must use max_time_minutes <= 5'
    return lim


def config_for(data: Path, folder: Path, result_dir: Path, models, lim: dict, adapters=None):
    from google.adk.agents.context_cache_config import ContextCacheConfig
    from google.adk.apps._configs import EventsCompactionConfig
    from swegemma.config import EvalConfig, build_submission_limits
    limits, constraints = build_submission_limits()
    return EvalConfig(tasks_path=data / 'tasks.jsonl', snapshots_dir=data / 'snapshots', results_dir=result_dir,
        submission_dir=folder, models=models, sandbox='subprocess', **lim, limits=limits,
        # Harness default 300 s. Gold setup+verify takes at most 50 s on every valid task; patches that hang
        # the tests (rich_3480/3772/4006) fail either way, and at 300 s they idle the GPU by blocking a slot.
        verification_timeout_seconds=120,
        generation_constraints=constraints, adapter_manifest=adapters,
        context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        events_compaction_config=EventsCompactionConfig(compaction_interval=15, overlap_size=2, token_threshold=14336,
                                                        event_retention_size=5),
        graph_dir=str(data / 'graphs'), embeddings_dir=str(data / 'embeddings'), wheels_dir=data / 'wheels',
        verbose=False, display_mode='quiet')


def edit_failures(trace_path) -> int | None:
    try:
        t = json.loads(Path(trace_path).read_text())
    except Exception:
        return None
    if not isinstance(t, dict) or 'steps' not in t:
        return None  # pre-fix traces held str(SessionTrace), not the trace
    import re
    s = json.dumps(t)  # tool results are nested JSON strings, so quotes may be escaped
    return s.count('old_string not found') + len(re.findall(r'success\\*"\s*:\s*false', s))


def end_reason(rec) -> str:
    if rec.get('infrastructure_error'):
        return 'error'
    err = str(rec.get('error') or '')
    if 'time' in err.lower() or 'tool call' in err.lower() or 'turn' in err.lower():
        return 'cap'
    return 'error' if err else 'submit'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--model', type=Path, help='E4B checkpoint dir (not needed with --controls)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--arms', nargs='+', default=[], help='name=bundle_dir')
    ap.add_argument('--tasks', type=Path, help='JSON list of instance ids (default: all)')
    ap.add_argument('--draws', type=int, default=1)
    ap.add_argument('--concurrency', type=int, default=1)
    ap.add_argument('--adapter', type=Path, nargs='*', default=[],
                    help='PEFT adapter dir(s); arms whose agent.yaml has "adapter: <dirname>" use that one')
    ap.add_argument('--arm-tasks', nargs='*', default=[],
                    help='name=tasks.json: run that arm only on those task ids (other arms run on --tasks)')
    ap.add_argument('--controls', action='store_true')
    ap.add_argument('--tp', type=int, default=1)
    ap.add_argument('--gpu-util', type=float, default=0.85)
    ap.add_argument('--seed', type=int, default=3407)
    a = ap.parse_args()

    from swegemma.evaluate import Evaluator
    from swegemma.models import load_tasks
    from adk_eval_core.tracing import SessionTrace
    import litellm
    litellm.drop_params = True
    patch_subprocess_setup(a.data)

    a.out.mkdir(parents=True, exist_ok=True)
    rec_path = a.out / 'records.jsonl'
    done = set()
    if rec_path.exists():
        for ln in rec_path.read_text().splitlines():
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if not r.get('infrastructure_error'):
                done.add((r['kind'], r['arm'], r.get('draw', 0), r['task_id']))

    all_tasks = {t.instance_id: t for t in load_tasks(a.data / 'tasks.jsonl')}
    ids = json.loads(a.tasks.read_text()) if a.tasks else sorted(all_tasks)
    tasks = [all_tasks[i] for i in ids if i in all_tasks]
    print(f'{len(tasks)} tasks, {len(done)} records already done', flush=True)

    def run_sync(fn, **kw):
        return asyncio.run(fn(**kw))

    def save(kind, arm, draw, task, result=None, error=None, **extra):
        rec = {'kind': kind, 'arm': arm, 'draw': draw, 'task_id': task.instance_id, 'repo': task.repo,
               'recorded_at': datetime.now(timezone.utc).isoformat(), 'elapsed': time.monotonic() - STARTED, **extra}
        if result is not None:
            data = result.model_dump(exclude={'trace'})
            pd = a.out / kind / arm / f'd{draw}'; pd.mkdir(parents=True, exist_ok=True)
            (pd / f'{task.instance_id}.patch').write_text(result.agent_patch or '')
            rec.update({k: data.get(k) for k in ['resolved', 'test_exit_code', 'duration_seconds', 'tool_calls',
                                                 'total_llm_calls', 'error', 'trace_json_path']})
            rec['patch_chars'] = len(result.agent_patch or '')
            if kind == 'inference':
                tp = data.get('trace_json_path')
                if not tp and getattr(result, 'trace', None) is not None:
                    tr = result.trace
                    tp = pd / f'{task.instance_id}.trace.json'
                    try:  # adk_eval_core SessionTrace: .to_dict() (ATIF); pydantic fallback; never str(obj)
                        body = tr.to_dict() if hasattr(tr, 'to_dict') else tr.model_dump(mode='json')
                    except Exception:
                        body = {'entries': [e.to_dict() for e in getattr(tr, 'entries', [])]}
                    tp.write_text(json.dumps(body, default=str))
                    rec['trace_json_path'] = str(tp)
                rec['edit_failures'] = edit_failures(tp)
        if error is not None:
            rec.update(resolved=False, error=error, infrastructure_error=True)
        if kind == 'inference':
            rec['end'] = end_reason(rec)
        with LOCK:
            with rec_path.open('a') as f:
                f.write(json.dumps(rec, default=str) + '\n')
        print(json.dumps({k: rec.get(k) for k in ('kind', 'arm', 'draw', 'task_id', 'resolved', 'duration_seconds',
                                                  'tool_calls', 'patch_chars')}), flush=True)

    from adk_submission import ModelRegistry

    if a.controls:
        dummy = Path(next(iter(dict(x.split('=', 1) for x in a.arms).values()))) if a.arms else None
        assert dummy, 'pass one --arms entry (any bundle) for controls'
        lim = arm_limits(dummy)

        def control(task, label, patch):
            ev = Evaluator(config_for(a.data, dummy, a.out / 'controls' / label, ModelRegistry(), lim))

            async def provided(*_a, **_k):
                return patch, None, SessionTrace()
            ev._run_agent_sandbox = provided
            try:
                save('controls', label, 0, task, run_sync(ev.evaluate_task, task=task))
            except Exception:
                save('controls', label, 0, task, error=traceback.format_exc())
            finally:
                ev.docker.cleanup_all()

        jobs = [(t, lb, p) for t in tasks for lb, p in (('gold', t.patch or ''), ('empty', ''))
                if ('controls', lb, 0, t.instance_id) not in done]
        with concurrent.futures.ThreadPoolExecutor(a.concurrency) as pool:
            list(pool.map(lambda j: control(*j), jobs))
        return

    from adk_submission import VllmConfig, VllmServer, discover_adapters
    from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS
    arms = {k: Path(v).resolve() for k, v in (x.split('=', 1) for x in a.arms)}
    lims = {k: arm_limits(v) for k, v in arms.items()}
    model_names = set()
    for k, v in arms.items():
        ml = [ln.split(':', 1)[1].strip() for ln in (v / 'agent.yaml').read_text().splitlines() if ln.startswith('model:')]
        model_names.update(ml)
    assert len(model_names) == 1, model_names

    arm_tasks = {k: set(json.loads(Path(v).read_text())) for k, v in (x.split('=', 1) for x in a.arm_tasks)}
    assert set(arm_tasks) <= set(arms), (set(arm_tasks), set(arms))
    manifest = None
    if a.adapter:
        serve = a.out / 'serve'; (serve / 'adapters').mkdir(parents=True, exist_ok=True)
        for ad in a.adapter:  # copy, not symlink: discover_adapters rejects paths resolving outside serve/
            dst = serve / 'adapters' / ad.name
            if dst.is_symlink():
                dst.unlink()
            if not dst.exists():
                import shutil
                shutil.copytree(ad.resolve(), dst)
        manifest = discover_adapters(str(serve), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
        print('adapters', {n: i.rank for n, i in manifest.adapters.items()}, flush=True)
    cfg = VllmConfig(model=str(a.model), port=8000, host='127.0.0.1', tool_call_parser='gemma4', reasoning_parser='gemma4',
                     max_model_len=32768, dtype='bfloat16', gpu_memory_utilization=a.gpu_util, enable_auto_tool_choice=True,
                     enable_lora=bool(a.adapter), max_loras=max(2, len(a.adapter)), max_lora_rank=128, tensor_parallel_size=a.tp,
                     startup_timeout=1200, extra_args=['--seed', str(a.seed)])
    server = VllmServer(cfg, adapter_manifest=manifest)
    (a.out / 'vllm_command.json').write_text(json.dumps(server.build_cmd(), default=str))
    server.start()
    try:
        models = server.create_model_registry(aliases=sorted(model_names), model_prefix='openai/', api_key='EMPTY')

        def one(job):
            arm, draw, task = job
            ev = Evaluator(config_for(a.data, arms[arm], a.out / 'inference' / arm / f'd{draw}', models, lims[arm], manifest))
            try:
                save('inference', arm, draw, task, run_sync(ev.evaluate_task, task=task), concurrency=a.concurrency)
            except Exception:
                save('inference', arm, draw, task, error=traceback.format_exc())
            finally:
                ev.docker.cleanup_all()

        names = list(arms)
        jobs = []
        for draw in range(a.draws):
            for i, t in enumerate(tasks):
                rot = (i + draw) % len(names)
                for arm in names[rot:] + names[:rot]:
                    if arm in arm_tasks and t.instance_id not in arm_tasks[arm]:
                        continue
                    if ('inference', arm, draw, t.instance_id) not in done:
                        jobs.append((arm, draw, t))
        print(f'{len(jobs)} jobs queued', flush=True)
        with concurrent.futures.ThreadPoolExecutor(a.concurrency) as pool:
            list(pool.map(one, jobs))
    finally:
        try:
            (a.out / 'vllm.log').write_text(server._read_captured_output())
        except Exception:
            pass
        server.stop()


if __name__ == '__main__':
    main()
