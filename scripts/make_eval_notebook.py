"""Prepare an offline Kaggle GPU evaluation notebook from the official starter."""
import json
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parents[1]
source = next((ROOT / 'research/notebooks/ryanholbrook__getting-started-gemma-4-developer-agent').glob('*.ipynb'))
nb = nbformat.read(source, as_version=4)
files = {p.relative_to(ROOT / 'agents/budget_fit').as_posix(): p.read_text()
         for p in (ROOT / 'agents/budget_fit').rglob('*') if p.is_file()}
for cell in nb.cells:
    cell.pop('outputs', None)
    if cell.cell_type == 'code':
        cell.outputs = []
        cell.execution_count = None
    if cell.cell_type != 'code':
        continue
    s = cell.source
    if '# Copy sample_submission' in s:
        start = s.index('# Copy sample_submission')
        end = s.index('# Load tasks', start)
        s = s[:start] + (
            "# Use the exact credited baseline, including its sampling and evaluation limits.\n"
            "AGENT_DIR = WORKING_DIR / 'budget_fit'\nAGENT_DIR.mkdir(parents=True, exist_ok=True)\n"
            f'FILES = {files!r}\n'
            "for name, text in FILES.items():\n    p = AGENT_DIR / name\n    p.parent.mkdir(parents=True, exist_ok=True)\n    p.write_text(text)\n\n"
        ) + s[end:]
    if 'from swegemma.models.discovery import validate_single_declared_model' in s:
        s = s.replace('from swegemma.models.discovery import validate_single_declared_model',
            'from adk_submission import discover_declared_models\n\n'
            'def validate_single_declared_model(folder):\n'
            '    names = discover_declared_models(folder)\n'
            '    if len(names) != 1:\n        raise ValueError(f"Expected one model, found: {names}")\n'
            '    return next(iter(names))')
        s = s.replace('vllm_cfg = VllmConfig(',
            "MODEL_VLLM_EXTRA_ARGS = {\n"
            "    'gemma-4-12b-it-qat-w4a16-ct': ('--hf-overrides', '{\"architectures\": [\"Gemma4ForCausalLM\"], \"model_type\": \"gemma4\"}'),\n"
            "}\n\nvllm_cfg = VllmConfig(\n    extra_args=MODEL_VLLM_EXTRA_ARGS.get(TARGET_MODEL_NAME, ()),")
    s = s.replace('SAMPLE_TASKS = tasks[:2]',
                  "# Two diagnostic cases; expand only after these execute successfully.\n"
                  "PILOT_TASK_IDS = {'rich_2725', 'requests_6592'}\n"
                  "SAMPLE_TASKS = [t for t in tasks if t.instance_id in PILOT_TASK_IDS]\n"
                  "assert len(SAMPLE_TASKS) == len(PILOT_TASK_IDS)")
    cell.source = s
nb.cells.insert(0, nbformat.v4.new_markdown_cell(
    '# Local development evaluation on Kaggle L4×4\n\n'
    'Adapted from Ryan Holbrook’s official Getting Started notebook (Apache-2.0). '
    'Uses our exact Budget-Fit archive and fixes the discovery import removed in swegemma 0.2.11. '
    'The 12B vLLM override follows the organizer’s October 11 update. '
    'Attach the competition, official wheelhouse and selected model version 2. '
    'Run with Internet disabled and L4×4. This notebook uses GPU quota; it has not been launched. '
    'Two pilot tasks are diagnostics, not a validation score. '
    'Do not compare GPU timing with a concurrently loaded inference server.'))
nb.nbformat_minor = 5
for i, cell in enumerate(nb.cells):
    cell.setdefault('id', f'cell-{i}')
nbformat.validate(nb)
folder = ROOT / 'notebooks/evaluation'
folder.mkdir(parents=True, exist_ok=True)
nbformat.write(nb, folder / 'evaluate.ipynb')
metadata = {'id': 'mdmobashirrahman/gemma-4-local-evaluation', 'title': 'Gemma 4 Local Evaluation',
            'code_file': 'evaluate.ipynb', 'language': 'python', 'kernel_type': 'notebook',
            'is_private': True, 'enable_gpu': True, 'enable_internet': False,
            'machine_shape': 'NvidiaL4', 'competition_sources': ['gemma-4-developer-agent'],
            'docker_image': json.loads((source.parent / 'api_metadata.json').read_text())['dockerImage'],
            'docker_image_pinning_type': 'original',
            'dataset_sources': ['metric/gemma-4-developer-agent-wheelhouse'],
            'model_sources': ['google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2'], 'kernel_sources': []}
(folder / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
print(folder / 'evaluate.ipynb')
