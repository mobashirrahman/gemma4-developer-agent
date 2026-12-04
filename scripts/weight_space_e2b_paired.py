# Notebook continuation payload; uses the same config_for, run_one, start_server.
import base64
import subprocess
import litellm
from safetensors.torch import load_file, save_file
from weight_space_e2b import paired_summary

server = None
stage = 'paired_preflight'
try:
    assert STAGE in ('development', 'heldout')
    litellm.drop_params = True
    assert {n: sha256(WHEELHOUSE_DIR / n) for n in CFG['wheel_sha256']} == CFG['wheel_sha256']
    checkpoint = inspect_checkpoint(MODEL_PATH)
    write_json(OUT / 'checkpoint.json', checkpoint)
    serve = OUT / 'serve'
    edited = serve / 'adapters' / 'edited'
    edited.mkdir(parents=True)
    for name, content in ENCODED_ADAPTER.items():
        (edited / name).write_bytes(base64.b64decode(content))
    meta = json.loads((edited / 'edit_manifest.json').read_text())
    assert sha256(edited / 'adapter_model.safetensors') == meta['adapter_sha256']
    assert meta['purpose'] == 'candidate'
    assert meta['base_files'] == checkpoint['files'], 'Candidate was derived from different base bytes'
    # Reload exactly the serialized factors; zero control shares A and all metadata.
    zero = serve / 'adapters' / 'zero'
    zero.mkdir()
    tensors = load_file(str(edited / 'adapter_model.safetensors'))
    assert all(torch.isfinite(t).all() for t in tensors.values())
    save_file({k: torch.zeros_like(v) if '.lora_B.' in k else v for k, v in tensors.items()}, str(zero / 'adapter_model.safetensors'))
    (zero / 'adapter_config.json').write_bytes((edited / 'adapter_config.json').read_bytes())
    ARM_DIRS['edited'] = OUT / 'agents' / 'edited'
    for name, content in CFG['agent_files'].items():
        p = ARM_DIRS['edited'] / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content + ('\nadapter: edited\n' if name == 'agent.yaml' else ''))
    write_json(OUT / 'selection.json', SELECTION)
    candidate_tasks = [all_tasks[i] for i in SPLITS['selected'][STAGE]]
    stage = 'paired_controls'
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
    fixed_mask = [t.instance_id for t in valid_tasks]
    write_json(OUT / 'fixed_task_mask.json', fixed_mask)
    assert fixed_mask
    # Fixed before any arm is run. No outcome-based exclusions or resampling.
    stage = 'paired_inference'
    server, adapters = start_server(serve, STAGE)
    models = server.create_model_registry(aliases=[CFG['model']], model_prefix='openai/', api_key='EMPTY')
    probe_rows = {arm: probes(str(MODEL_PATH) if arm == 'unchanged' else arm) for arm in ARM_DIRS}
    write_json(OUT / 'probes.json', probe_rows)
    base_tokens = [[v['token'] for v in r['choices'][0]['logprobs']['content']] for r in probe_rows['unchanged']]
    zero_tokens = [[v['token'] for v in r['choices'][0]['logprobs']['content']] for r in probe_rows['zero']]
    assert base_tokens == zero_tokens, 'Zero adapter drift; investigate before task comparison'
    for index, task in enumerate(valid_tasks):
        # Reserve three complete 8-minute arms plus verification/cleanup.
        if time.monotonic() - SESSION_STARTED > 7200 - 1800:
            break
        order = ['unchanged', 'zero', 'edited']
        if index % 2:
            order.reverse()
        for arm in order:
            run_one(task, arm, models, adapters)
    write_json(OUT / 'comparison.json', paired_summary(records, fixed_mask))
    write_json(OUT / 'zero_comparison.json', paired_summary(records, fixed_mask, b='zero'))
    stage = 'paired_complete'
except Exception:
    write_json(OUT / 'failure.json', {'stage': stage, 'error': traceback.format_exc()})
    print(traceback.format_exc(), flush=True)
finally:
    if server is not None:
        (OUT / f'{STAGE}_vllm.log').write_text(server._read_captured_output())
        server.stop()
    write_json(OUT / 'summary.json', {'stage': stage, 'seconds': time.monotonic() - SESSION_STARTED,
        'inference_runs': sum(r['kind'] == 'inference' for r in records),
        'note': 'Private practice comparison; never a public score. Missing pairs remain unmeasured.'})
