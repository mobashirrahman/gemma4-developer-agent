"""Build a bounded, paired Kaggle experiment using the current official harness."""
import ast
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import textwrap

import nbformat

from build_submission import baseline_files, package, validate

ROOT = Path(__file__).resolve().parents[1]


def code(source):
    source = textwrap.dedent(source).strip()
    ast.parse(source)
    return nbformat.v4.new_code_cell(source)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='gemma-4-31b-it-qat-w4a16-ct', choices=[
        'gemma-4-31b-it-qat-w4a16-ct', 'gemma-4-12b-it-qat-w4a16-ct',
        'gemma-4-e4b-it-qat-w4a16-ct', 'gemma-4-e2b-it-qat-w4a16-ct'])
    parser.add_argument('--max-session-seconds', type=int, default=10800)
    parser.add_argument('--src-layout-env', action='store_true')
    parser.add_argument('--shortlist', action='store_true',
                        help='Second arm is the packaged candidate_shortlist bundle (prompt + skill setup + helper)')
    parser.add_argument('--mechanics', action='store_true',
                        help='Second arm adds hard edit-mechanics rules (write_file preference, mandatory heredoc fallback)')
    parser.add_argument('--verification', action='store_true',
                        help='Second arm adds the hard verification protocol (mandatory post-edit check, one repair, literal review)')
    parser.add_argument('--budget', action='store_true',
                        help='Second arm changes the evaluation budget (5-minute cap, 40-call allowance)')
    parser.add_argument('--prompt-file', help='Second arm replaces prompts/system.md with this file (e.g. configs/optimized_prompt.md)')
    parser.add_argument('--variant-name', help='Override the arm/experiment name for --prompt-file arms')
    parser.add_argument('--task-ids', nargs='+')
    args = parser.parse_args()
    assert 5400 <= args.max_session_seconds <= 10800
    assert sum([args.shortlist, args.mechanics, args.budget, args.verification]) <= 1, 'Choose at most one arm variant'
    assert not (args.prompt_file and (args.shortlist or args.mechanics or args.budget or args.verification)), 'Choose at most one arm variant'
    reference = baseline_files()
    reference['agent.yaml'] = reference['agent.yaml'].replace('gemma-4-31b-it-qat-w4a16-ct', args.model)
    if args.shortlist:
        assert '31b' in args.model, 'The shortlist bundle declares the 31B model'
        source = ROOT / 'agents/candidate_shortlist'
        second = {p.relative_to(source).as_posix(): p.read_text() for p in source.rglob('*') if p.is_file()}
        assert second, 'agents/candidate_shortlist is empty; run scripts/build_retrieval_agent.py first'
        second_name = 'shortlist'
        experiment_name = 'paired-shortlist-v1'
        changed_factor = 'Shortlist bundle: development prompt + skill setup agent + read-only localize.py helper; baseline sampling and evaluation limits'
    elif args.mechanics:
        second = dict(reference)
        second['prompts/system.md'] = reference['prompts/system.md'] + '\n\n' + (ROOT / 'configs/edit_mechanics.md').read_text()
        second_name = 'edit_mechanics'
        experiment_name = 'paired-edit-mechanics-v1'
        changed_factor = 'Hard edit-mechanics rules appended to the system prompt (write_file preference for small files, mandatory heredoc fallback after repeated edit failures); aliases identical'
    elif args.verification:
        second = dict(reference)
        second['prompts/system.md'] = reference['prompts/system.md'] + '\n\n' + (ROOT / 'configs/verification_protocol.md').read_text()
        second_name = 'verification_protocol'
        experiment_name = 'paired-verification-v1'
        changed_factor = 'Hard verification protocol appended to the system prompt (mandatory post-edit check, one focused repair, literal-compliance review); all other files identical'
    elif args.budget:
        second = dict(reference)
        second['eval_config.yaml'] = ('evaluation:\n  timeout_seconds: 240\n  max_tool_calls: 40\n'
                                      '  max_time_minutes: 5\n  max_turns: 80\n')
        second_name = 'budget_5min'
        experiment_name = 'paired-budget-v1'
        changed_factor = 'Evaluation budget: 5-minute cap with a 40-call allowance versus the 8-minute/28-call reference; all other files identical'
    elif args.prompt_file:
        prompt_path = ROOT / args.prompt_file
        assert prompt_path.is_file(), prompt_path
        second = dict(reference)
        second['prompts/system.md'] = prompt_path.read_text()
        second_name = args.variant_name or prompt_path.stem
        experiment_name = f'paired-{second_name}-v1'
        changed_factor = f'System prompt replaced by {args.prompt_file}; all other files identical'
    else:
        recovery = dict(reference)
        recovery['prompts/system.md'] = reference['prompts/system.md'].replace(
            'By your 12th tool call you must have edited a source file. If you have not, stop exploring and make your best-guess edit in the most likely place now. Runs that are still only reading after 12 calls almost never succeed; more reading does not help.',
            'Aim to make the first justified source edit by your 12th tool call, leaving time to test. If localization remains uncertain, use the remaining time to test your strongest hypothesis; do not make an arbitrary edit solely to meet a call count.',
        ) + (ROOT / 'configs/edit_recovery.md').read_text()
        second = recovery
        second_name = 'edit_recovery'
        experiment_name = 'paired-edit-recovery-v1'
        changed_factor = 'System prompt edit protocol; all other files identical'
    suffix = '' if '31b-' in args.model else '-' + args.model.removeprefix('gemma-4-').split('-it-')[0]
    if args.shortlist:
        print('shortlist bundle validation:', validate(source))
    elif args.prompt_file:
        print('prompt-file arm: no archive repackaged here (screen-only arm)')
    else:
        package(second, second_name + suffix.replace('-', '_'))
    arms = {'budget_fit': reference, second_name: second}
    manifest = {
        'created_at': datetime.now(timezone.utc).isoformat(),
        'experiment': experiment_name,
        'model': args.model,
        'candidate_task_ids': ['requests_6592', 'rich_2725', 'fastapi_14361',
                               'requests_6757', 'rich_3278', 'fastapi_14266'],
        'arms': {name: {p: hashlib.sha256(s.encode()).hexdigest() for p, s in files.items()}
                 for name, files in arms.items()},
        'constant_settings': {'temperature': 0.2, 'top_p': 0.95, 'thinking_budget': 4096,
                              'include_thoughts': True, 'max_output_tokens': 8192,
                              'max_tool_calls': 28, 'max_time_minutes': 8, 'max_turns': 80,
                              'timeout_seconds': 240},
        'changed_factor': changed_factor,
        'screen': 'Gold patch must pass; empty patch must fail with failing tests, not collection/setup errors',
        'sampling_note': 'Diagnostic tasks selected before outcomes. Not an unbiased accuracy estimate.',
        'session_hard_limit_seconds': args.max_session_seconds,
        'session_soft_limit_seconds': args.max_session_seconds - 1800,
        'maximum_gpu_quota_hours': args.max_session_seconds / 1800,
    }
    if args.task_ids:
        manifest['candidate_task_ids'] = args.task_ids
    manifest['environment'] = ('Repository src/ before root on sandbox PYTHONPATH; CPU-control-verified local environment repair'
                               if args.src_layout_env else 'Unchanged official subprocess environment')
    if not (args.shortlist or args.mechanics or args.budget or args.verification or args.prompt_file):
        assert all(reference[p] == recovery[p] for p in reference if p != 'prompts/system.md')
    official_path = next((ROOT / 'research/notebooks/ryanholbrook__getting-started-gemma-4-developer-agent').glob('*.ipynb'))
    official = nbformat.read(official_path, as_version=4)
    official_metadata = json.loads((official_path.parent / 'api_metadata.json').read_text())
    docker_image = official_metadata['dockerImage']
    manifest['docker_image'] = docker_image
    install = next(c.source for c in official.cells if c.cell_type == 'code' and 'Installing {len(wheels)} wheels' in c.source)
    arm_description = (
        'Exact Budget-Fit baseline versus the shortlist bundle (development prompt + skill setup + read-only helper). '
        'This bundles several changes; attribute only after follow-up ablations. '
        if args.shortlist else
        'Exact Budget-Fit baseline versus the same agent plus hard edit-mechanics rules (write_file preference for small files; mandatory heredoc fallback after repeated edit failures). '
        if args.mechanics else
        'Exact Budget-Fit baseline versus the same agent plus the hard verification protocol (mandatory post-edit check, one focused repair, literal-compliance review before submit). '
        if args.verification else
        'Exact Budget-Fit baseline versus the same agent under a 5-minute cap with a 40-call allowance (reference uses 8 minutes and 28 calls). '
        if args.budget else
        f'Exact Budget-Fit baseline versus the same agent with a system prompt produced by an external optimization pass ({args.prompt_file}). '
        if args.prompt_file else
        'Exact Budget-Fit baseline versus one system-prompt revision; sampling and budgets stay fixed. ')
    heading = ('# Paired shortlist experiment' if args.shortlist else
               '# Paired edit-mechanics experiment' if args.mechanics else
               '# Paired verification experiment' if args.verification else
               '# Paired budget experiment' if args.budget else
               f'# Paired {second_name.replace("_", " ")} experiment' if args.prompt_file else
               '# Paired edit recovery experiment')
    cells = [nbformat.v4.new_markdown_cell(
        heading + '\n\n'
        f'Private, offline, {args.model} on L4×4. Maximum {args.max_session_seconds / 3600:g} wall-clock hours / {args.max_session_seconds / 1800:g} quota hours. '
        + arm_description +
        'Verify gold and empty patches before inference; exclude invalid controls and retain every reason. '
        'Alternate arm order by task, save results and traces after every task, and stop the server on completion. '
        'This is a small diagnostic screen, not a leaderboard prediction.\n\n'
        'Credits: Ryan Holbrook’s official starter and verracodeguacas’s Budget-Fit agent (Apache-2.0).'),
        code('import time, sys\nSESSION_STARTED = time.monotonic()\nprint(sys.version, flush=True)\nassert sys.version_info[:2] == (3, 12), "Official wheelhouse requires Python 3.12; pin the official starter image."'), code(install),
        code(f'EXPERIMENT = {manifest!r}\nARM_FILES = {arms!r}'),
        code('''
            import asyncio, concurrent.futures, dataclasses, hashlib, json, traceback
            from datetime import datetime, timezone
            from pathlib import Path
            import pandas as pd
            import yaml
            from adk_submission import ModelRegistry, discover_declared_models
            from adk_eval_core.tracing import SessionTrace
            from google.adk.agents.context_cache_config import ContextCacheConfig
            from google.adk.apps._configs import EventsCompactionConfig
            from swegemma.config import EvalConfig, build_submission_limits
            from swegemma.evaluate import Evaluator
            from swegemma.models import load_tasks

            DATA_DIR = Path('/kaggle/input/competitions/gemma-4-developer-agent')
            WORKING_DIR = Path('/kaggle/working')
            OUT = WORKING_DIR / 'paired_edit_recovery'
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / 'manifest.json').write_text(json.dumps(EXPERIMENT, indent=2))
            wheel_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in WHEELHOUSE_DIR.glob('*.whl')}
            (OUT / 'wheelhouse_sha256.json').write_text(json.dumps(wheel_hashes, indent=2))
            ARM_DIRS = {}
            for arm, files in ARM_FILES.items():
                folder = OUT / 'agents' / arm
                for name, contents in files.items():
                    dest = folder / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_text(contents)
                assert discover_declared_models(folder) == {EXPERIMENT['model']}
                ARM_DIRS[arm] = folder
            all_tasks = {t.instance_id: t for t in load_tasks(DATA_DIR / 'tasks.jsonl')}
            candidate_tasks = [all_tasks[i] for i in EXPERIMENT['candidate_task_ids']]
            records = []

            def run_sync(fn, **kwargs):
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    return pool.submit(lambda: asyncio.run(fn(**kwargs))).result()

            def save_record(kind, arm, task, result=None, error=None, timings=None):
                rec = {'kind': kind, 'arm': arm, 'task_id': task.instance_id,
                       'repo': task.repo, 'recorded_at': datetime.now(timezone.utc).isoformat(),
                       'session_elapsed_seconds': time.monotonic() - SESSION_STARTED}
                if result is not None:
                    data = result.model_dump(exclude={'trace'})
                    folder = OUT / kind / arm
                    folder.mkdir(parents=True, exist_ok=True)
                    (folder / (task.instance_id + '.json')).write_text(json.dumps(data, indent=2, default=str))
                    (folder / (task.instance_id + '.patch')).write_text(result.agent_patch or '')
                    rec.update({k: data.get(k) for k in ['resolved', 'test_exit_code', 'duration_seconds',
                                                       'tool_calls', 'total_llm_calls', 'error', 'trace_json_path']})
                    rec['patch_chars'] = len(result.agent_patch or '')
                if error is not None:
                    rec.update(resolved=False, error=error, infrastructure_error=True)
                if timings:
                    rec.update(timings)
                records.append(rec)
                (OUT / 'records.json').write_text(json.dumps(records, indent=2, default=str))
                print(json.dumps(rec, default=str), flush=True)
                return rec

            def config_for(folder, result_dir, models, adapters=None):
                limits, constraints = build_submission_limits()
                eval_cfg = yaml.safe_load((folder / 'eval_config.yaml').read_text())['evaluation']
                return EvalConfig(
                    tasks_path=DATA_DIR / 'tasks.jsonl', snapshots_dir=DATA_DIR / 'snapshots',
                    results_dir=result_dir, submission_dir=folder, models=models, sandbox='subprocess',
                    timeout_seconds=eval_cfg['timeout_seconds'], max_tool_calls=eval_cfg['max_tool_calls'],
                    max_time_minutes=eval_cfg['max_time_minutes'], max_turns=eval_cfg['max_turns'],
                    limits=limits, generation_constraints=constraints, adapter_manifest=adapters,
                    context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
                    events_compaction_config=EventsCompactionConfig(compaction_interval=15, overlap_size=2,
                        token_threshold=14336, event_retention_size=5),
                    graph_dir=str(DATA_DIR / 'graphs'), embeddings_dir=str(DATA_DIR / 'embeddings'),
                    wheels_dir=DATA_DIR / 'wheels', verbose=False, display_mode='quiet')

            def evaluation_only(evaluator, patch):
                # Bypass inference only for explicit verifier controls. Gold never enters an agent prompt.
                async def provided_patch(*args, **kwargs):
                    return patch, None, SessionTrace()
                evaluator._run_agent_sandbox = provided_patch
                return evaluator
        '''),
        code('''
            # Check the verifier before paying model startup/inference costs.
            import re
            valid_tasks, control_screen = [], []
            for task in candidate_tasks:
                if time.monotonic() - SESSION_STARTED > 2400:
                    print('Stopping control screen at 40 minutes.', flush=True)
                    break
                controls = {}
                for label, patch in [('gold', task.patch), ('empty', '')]:
                    evaluator = evaluation_only(Evaluator(config_for(ARM_DIRS['budget_fit'],
                        OUT / 'controls' / label, ModelRegistry())), patch)
                    try:
                        result = run_sync(evaluator.evaluate_task, task=task)
                        save_record('controls', label, task, result)
                        controls[label] = result
                    except Exception:
                        save_record('controls', label, task, error=traceback.format_exc())
                    finally:
                        evaluator.docker.cleanup_all()
                gold, empty = controls.get('gold'), controls.get('empty')
                # Exit 1 plus a failing pytest summary distinguishes behavioral failure from exit 2/5 setup errors.
                valid = bool(gold is not None and gold.resolved and empty is not None and
                             not empty.resolved and empty.test_exit_code == 1 and
                             re.search(r'\\b[1-9]\\d* failed\\b', empty.test_output or ''))
                reason = ('valid' if valid else 'gold failed, empty passed, or empty had a nonbehavioral failure')
                control_screen.append({'task_id': task.instance_id, 'valid': valid, 'reason': reason})
                (OUT / 'control_screen.json').write_text(json.dumps(control_screen, indent=2))
                if valid:
                    valid_tasks.append(task)
            print('VALID DIAGNOSTIC TASKS:', [t.instance_id for t in valid_tasks], flush=True)
        '''),
        code('''
            import litellm, torch
            from adk_submission import VllmConfig, VllmServer, discover_adapters
            from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS
            server_instance = None
            models = None
            adapters = None
            if valid_tasks and time.monotonic() - SESSION_STARTED < 5400:
                assert torch.cuda.device_count() == 4, 'This experiment requires L4 x4; abort another GPU configuration.'
                print('GPUS:', [torch.cuda.get_device_name(i) for i in range(4)], flush=True)
                litellm.drop_params = True
                name = EXPERIMENT['model']
                model_path = Path('/kaggle/input/models/google/gemma-4/other') / name / '2'
                assert model_path.is_dir(), model_path
                adapters = discover_adapters(str(ARM_DIRS['budget_fit']), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
                overrides = (('--hf-overrides', '{"architectures":["Gemma4ForCausalLM"],"model_type":"gemma4"}')
                             if '12b-' in name else ())
                cfg = VllmConfig(model=str(model_path), port=8000, host='127.0.0.1', extra_args=overrides,
                    tool_call_parser='gemma4', reasoning_parser='gemma4', max_model_len=32768,
                    dtype='bfloat16', gpu_memory_utilization=0.90, enable_auto_tool_choice=True,
                    enable_lora=True, max_loras=8, max_lora_rank=128, tensor_parallel_size=4,
                    startup_timeout=1200)
                server_instance = VllmServer(cfg, adapter_manifest=adapters)
                try:
                    server_instance.start()
                    models = server_instance.create_model_registry(aliases=[name], model_prefix='openai/', api_key='EMPTY')
                    print('vLLM ready:', server_instance.base_url, flush=True)
                except Exception:
                    server_instance.stop()
                    raise
            else:
                print('No valid panel or insufficient session time; skipping GPU inference.', flush=True)
        '''),
        code('''
            # Paired, sequential inference with alternating arm order; no shared loaded agent.
            try:
                if models is not None:
                    consecutive_errors = 0
                    for index, task in enumerate(valid_tasks):
                        if time.monotonic() - SESSION_STARTED > EXPERIMENT['session_soft_limit_seconds'] - 1500:
                            print('Preserving time to finish the current pair; stopping new tasks.', flush=True)
                            break
                        arm_order = list(ARM_DIRS) if index % 2 == 0 else list(reversed(ARM_DIRS))
                        for arm in arm_order:
                            print('RUNNING', task.instance_id, arm, flush=True)
                            evaluator = Evaluator(config_for(ARM_DIRS[arm], OUT / 'inference' / arm, models, adapters))
                            timings = {}
                            original_phase1 = evaluator._run_agent_sandbox
                            async def measured_phase1(*args, **kwargs):
                                started = time.monotonic()
                                try:
                                    return await original_phase1(*args, **kwargs)
                                finally:
                                    timings['phase1_seconds_including_task_setup'] = time.monotonic() - started
                            evaluator._run_agent_sandbox = measured_phase1
                            try:
                                result = run_sync(evaluator.evaluate_task, task=task,
                                                  task_index=index + 1, total_tasks=len(valid_tasks))
                                save_record('inference', arm, task, result, timings=timings)
                                consecutive_errors = consecutive_errors + 1 if result.error and not result.agent_patch else 0
                            except Exception:
                                save_record('inference', arm, task, error=traceback.format_exc(), timings=timings)
                                consecutive_errors += 1
                            finally:
                                evaluator.docker.cleanup_all()
                            if consecutive_errors >= 2:
                                raise RuntimeError('Two consecutive empty-patch infrastructure/agent errors; preserve quota and inspect logs.')
            finally:
                if server_instance is not None:
                    server_instance.stop()
                summary = {'completed_at': datetime.now(timezone.utc).isoformat(),
                           'session_seconds': time.monotonic() - SESSION_STARTED,
                           'control_tasks': len(control_screen), 'valid_control_tasks': len(valid_tasks),
                           'inference_runs': sum(r['kind'] == 'inference' for r in records),
                           'note': 'Diagnostic screen, not an unbiased score or proof of improvement.'}
                (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
                print(json.dumps(summary), flush=True)
                frame = pd.DataFrame([r for r in records if r['kind'] == 'inference'])
                if not frame.empty:
                    display(frame[['arm', 'task_id', 'resolved', 'tool_calls', 'duration_seconds', 'error']])
        ''')]
    if args.src_layout_env:
        src_controls = nbformat.read(ROOT / 'notebooks/src_controls/controls.ipynb', as_version=4)
        repair = src_controls.cells[5].source
        assert 'SubprocessManager.exec = src_layout_exec' in repair
        cells.insert(5, code(repair))
    if args.shortlist:
        cells[4].source = cells[4].source.replace("WORKING_DIR / 'paired_edit_recovery'",
                                                  "WORKING_DIR / 'paired_shortlist'")
    nb = nbformat.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
    nbformat.validate(nb)
    base = ('paired_shortlist' if args.shortlist else
            'paired_edit_mechanics' if args.mechanics else
            'paired_verification' if args.verification else
            'paired_budget' if args.budget else
            'paired_' + second_name if args.prompt_file else
            'paired_edit_recovery')
    folder = ROOT / ('notebooks/' + base + suffix.replace('-', '_'))
    folder.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, folder / 'experiment.ipynb')
    (folder / 'experiment_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    kernel_base = ('gemma-4-paired-shortlist' if args.shortlist else
                   'gemma-4-paired-edit-mechanics' if args.mechanics else
                   'gemma-4-paired-verification' if args.verification else
                   'gemma-4-paired-budget' if args.budget else
                   'gemma-4-paired-' + second_name.replace('_', '-') if args.prompt_file else
                   'gemma-4-paired-edit-recovery')
    title_base = ('Gemma 4 Paired Shortlist' if args.shortlist else
                  'Gemma 4 Paired Edit Mechanics' if args.mechanics else
                  'Gemma 4 Paired Verification' if args.verification else
                  'Gemma 4 Paired Budget' if args.budget else
                  'Gemma 4 Paired ' + second_name.replace('_', ' ').title() if args.prompt_file else
                  'Gemma 4 Paired Edit Recovery')
    metadata = {'id': 'mdmobashirrahman/' + kernel_base + suffix,
                'title': title_base + suffix.replace('-', ' ').upper(), 'code_file': 'experiment.ipynb',
                'language': 'python', 'kernel_type': 'notebook', 'is_private': True,
                'enable_gpu': True, 'enable_internet': False,
                'docker_image': docker_image, 'docker_image_pinning_type': 'original',
                'competition_sources': ['gemma-4-developer-agent'],
                'dataset_sources': ['metric/gemma-4-developer-agent-wheelhouse'],
                'model_sources': [f'google/gemma-4/Other/{args.model}/2'], 'kernel_sources': []}
    (folder / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(folder / 'experiment.ipynb')


if __name__ == '__main__':
    main()
