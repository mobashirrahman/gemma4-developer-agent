"""Prepare a fixed 0.25-strength candidate after the full SFT run finishes.

This is an ablation of intervention strength, not additional training. The
source notebook version is pinned and its adapter hash is checked at runtime.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import nbformat

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from make_adapter_check_notebook import code


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / 'notebooks/e4b_weight_repair_quarter')
    args = ap.parse_args()
    source_hash = hashlib.sha256(args.adapter.read_bytes()).hexdigest()
    original = nbformat.read(ROOT / "notebooks/e4b_weight_repair/experiment.ipynb", as_version=4)
    setup = original.cells[3].source
    # The deployment setup and practice panel remain identical to the first run.
    scale = f'''
import torch
from safetensors.torch import load_file, save_file
source = next(Path('/kaggle/input').glob('**/training/candidate/adapter_model.safetensors'))
assert hashlib.sha256(source.read_bytes()).hexdigest() == {source_hash!r}, 'Source adapter changed'
original_tensors = load_file(str(source))
scaled = {{k: v * 0.25 if '.lora_B.' in k else v for k, v in original_tensors.items()}}
dest = Path('/kaggle/working/attenuated'); dest.mkdir(exist_ok=True)
save_file(scaled, str(dest / 'adapter_model.safetensors'))
(dest / 'adapter_config.json').write_bytes((source.parent / 'adapter_config.json').read_bytes())
(dest / 'edit_manifest.json').write_text(json.dumps({{'scale': 0.25, 'source_sha256': {source_hash!r},
    'operation': 'Multiply every LoRA B by 0.25, preserving all A tensors and PEFT scaling.'}}, indent=2))
assert all(torch.isfinite(t).all() for t in scaled.values())
ENCODED = {{p.name: base64.b64encode(p.read_bytes()).decode() for p in dest.iterdir()}}
Path('/kaggle/working/scripts/e4b_repair/probe_export.py').write_text({(ROOT / 'scripts/e4b_repair/probe_export.py').read_text()!r})
subprocess.run([sys.executable, '/kaggle/working/scripts/e4b_repair/probe_export.py',
    '--model', str(MODEL_PATH), '--source', str(source), '--data', '/kaggle/working/training.jsonl',
    '--out', '/kaggle/working/export_probes.json'], check=True, timeout=900)
EXPORT_PROBES = json.loads(Path('/kaggle/working/export_probes.json').read_text())
'''
    payload = original.cells[5].source.replace("TIME_CAP = 10500", "TIME_CAP = 7200")
    payload = payload.replace("max_loras=2", "max_loras=3")
    payload = payload.replace("ARM_DIRS = {}", '''# Mount the full adapter for parity probes only; task inference uses base/quarter.
import shutil
full_folder = serve / 'adapters' / 'full'
full_folder.mkdir(parents=True, exist_ok=True)
shutil.copyfile(source, full_folder / 'adapter_model.safetensors')
shutil.copyfile(source.parent / 'adapter_config.json', full_folder / 'adapter_config.json')
ARM_DIRS = {}''')
    parity = '''    # Validate ported next-token distributions on task-disjoint examples.
    import statistics
    parity_rows = []
    for case in EXPORT_PROBES['cases']:
        measured = {}
        for label, model_id in [('base', str(MODEL_PATH)), ('quarter', 'edited'), ('full', 'full')]:
            result = post('/v1/completions', {'model': model_id, 'prompt': case['prompt_ids'],
                'max_tokens': 1, 'temperature': 0, 'logprobs': 20, 'return_tokens_as_token_ids': True,
                'ignore_eos': True, 'skip_special_tokens': False})
            probabilities = result['choices'][0]['logprobs']['top_logprobs'][0]
            measured[label] = {k.removeprefix('token_id:'): v for k,v in probabilities.items()}
        common = set.intersection(*(set(x) for x in [measured['base'], measured['quarter'],
            case['hf']['base']['top20'], case['hf']['quarter']['top20']]))
        row = {'id':case['id'], 'position':case['position'], 'kind':case.get('kind'),
            'common_tokens':len(common), 'vllm':measured,
            'hf_target_lp':{a:case['hf'][a]['target_lp'] for a in ('base','quarter','full')},
            'vllm_target_lp':{a:measured[a].get(str(case['target_id'])) for a in ('base','quarter','full')}}
        if common:
            row['base_median_abs_logprob_error'] = statistics.median(abs(measured['base'][k] - case['hf']['base']['top20'][k]) for k in common)
            row['quarter_median_abs_logprob_error'] = statistics.median(abs(measured['quarter'][k] - case['hf']['quarter']['top20'][k]) for k in common)
            row['effect_median_abs_logprob_error'] = statistics.median(abs(
                (measured['quarter'][k] - measured['base'][k]) -
                (case['hf']['quarter']['top20'][k] - case['hf']['base']['top20'][k])) for k in common)
        parity_rows.append(row)
    wj(OUT / 'export_serving_parity.json', parity_rows)
    print('EXPORT_PARITY', [{k:v for k,v in r.items() if k != 'vllm'} for r in parity_rows], flush=True)
    stage = 'paired'
'''
    assert payload.count("    stage = 'paired'\n") == 1
    payload = payload.replace("    stage = 'paired'\n", parity)
    routing = '''    # Compare base/zero through the actual agent path at temperature zero.
    # Generic text probes alone cannot rule out adapter-name routing behavior.
    stage = 'routing_controls'
    routing_records = []
    import functools
    from google.adk.models.lite_llm import LiteLLMClient
    original_completion = LiteLLMClient.acompletion
    routing_request_key = None
    routing_request_seen = set()
    @functools.wraps(original_completion)
    async def record_completion_request(self, model, messages, tools, **kwargs):
        if routing_request_key is not None and routing_request_key not in routing_request_seen:
            routing_request_seen.add(routing_request_key)
            permitted = {'temperature', 'top_p', 'max_tokens', 'max_completion_tokens', 'seed',
                'extra_body', 'reasoning_effort', 'stream', 'stop', 'tool_choice', 'parallel_tool_calls', 'response_format'}
            request = {'model':model, 'messages':messages, 'tools':tools}
            request.update({k:v for k,v in kwargs.items() if k in permitted})
            wj(OUT / 'routing_requests' / (routing_request_key + '.json'), request)
        return await original_completion(self, model, messages, tools, **kwargs)
    LiteLLMClient.acompletion = record_completion_request
    for routing_task in valid[:2]:
        for routing_arm in ('base', 'zero'):
            routing_request_key = routing_task.instance_id + '_' + routing_arm
            folder = OUT / 'routing_agents' / routing_arm
            for name, contents in AGENT_FILES.items():
                if name == 'configs/sampling.yaml':
                    contents = re.sub(r'^temperature:.*$', 'temperature: 0.0', contents, flags=re.M)
                if name == 'agent.yaml' and routing_arm == 'zero':
                    contents += '\\nadapter: zero\\n'
                p = folder / name; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(contents)
            ev = Evaluator(config_for(folder, OUT / 'routing_controls' / routing_arm, models, manifest))
            try:
                routing_records.append(save_record('routing_controls', routing_arm, routing_task, run_sync(ev.evaluate_task, task=routing_task)))
            except Exception:
                routing_records.append(save_record('routing_controls', routing_arm, routing_task, error=traceback.format_exc()))
            finally:
                ev.docker.cleanup_all()
    routing_request_key = None
    LiteLLMClient.acompletion = original_completion
    routing_index = {(r['arm'], r['task_id']): r for r in routing_records}
    routing_hazard = all(
        routing_index['zero', task.instance_id].get('tool_calls') == 28 and
        routing_index['base', task.instance_id].get('tool_calls', 28) < 28
        for task in valid[:2])
    wj(OUT / 'routing_check.json', {'zero_only_budget_exhaustion_on_both_tasks':routing_hazard,
        'records':routing_records, 'scope':'Two deterministic practice agent controls; investigate routing if zero differs substantially.'})
    assert not routing_hazard, 'Zero adapter exhausted both task budgets while base did not; stop before attributing this effect to learned weights'
    stage = 'paired'
    for idx, task in enumerate(valid):
'''
    assert payload.count("    for idx, task in enumerate(valid):\n") == 1
    payload = payload.replace("    for idx, task in enumerate(valid):\n", routing)
    cells = [nbformat.v4.new_markdown_cell("# E4B adapter strength ablation\n\n"
        "Unchanged E4B versus the trained adapter with LoRA B scaled by 0.25. "
        "Same practice panel, prompt, sampling and tool limits. No new training or public submission."),
        original.cells[1], original.cells[2], code(setup), code(scale), code(payload)]
    out = args.out; out.mkdir(parents=True, exist_ok=True)
    nbformat.write(nbformat.v4.new_notebook(cells=cells, metadata=original.metadata), out / "experiment.ipynb")
    meta = json.loads((ROOT / "notebooks/e4b_weight_repair/kernel-metadata.json").read_text())
    meta.update(id="mdmobashirrahman/gemma-4-e4b-repair-quarter", title="Gemma 4 E4B Repair Quarter",
                kernel_sources=["mdmobashirrahman/gemma-4-e4b-weight-repair/3"])
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    (out / "manifest.json").write_text(json.dumps({"scale": 0.25, "source_sha256": source_hash,
        "source_kernel": meta["kernel_sources"][0], "notebook_sha256": hashlib.sha256((out / "experiment.ipynb").read_bytes()).hexdigest(),
        "rationale": "First four full-strength attempts all exhausted 28 tool calls and 80 LLM calls; separate loss improves but behavior may regress.",
        "scope": "Practice strength ablation. Does not establish a fresh heldout improvement."}, indent=2) + "\n")
    assert (out / "experiment.ipynb").stat().st_size < 1_000_000
    print(out)


if __name__ == "__main__":
    main()
