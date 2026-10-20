"""Build credited public baseline without executing downloaded notebook code."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import zipfile

import nbformat
from adk_submission import ModelRegistry, ToolRegistry, compile_submission, discover_declared_models

ROOT = Path(__file__).resolve().parents[1]
SOURCE_REF = 'verracodeguacas/gemma-4-agent-budget-fit-single-agent'
EXPECTED_SHA = 'eb3d5ebf21ce39b186d42937de593e3be62bc329024d59e8693e6c5ce1b20c63'
TOOLS = {'run_command', 'read_file', 'edit_file', 'write_file', 'get_status', 'submit_patch',
         'get_code_neighbors', 'search_similar_code', 'get_code_subgraph'}
MODELS = {'gemma-4-31b-it-qat-w4a16-ct', 'gemma-4-12b-it-qat-w4a16-ct',
          'gemma-4-e4b-it-qat-w4a16-ct', 'gemma-4-e2b-it-qat-w4a16-ct'}


def baseline_files():
    path = ROOT / 'research/notebooks' / SOURCE_REF.replace('/', '__')
    notebook = next(path.glob('*.ipynb'))
    data = json.loads(notebook.read_text())
    for cell in data['cells']:
        if cell['cell_type'] != 'code':
            continue
        tree = ast.parse(''.join(cell['source']))
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'FILES' for t in node.targets):
                files = ast.literal_eval(node.value)
                assert all(isinstance(k, str) and isinstance(v, str) for k, v in files.items())
                return files
    raise ValueError('No literal FILES dictionary in the credited public notebook')


def validate(folder):
    models = discover_declared_models(folder)
    assert len(models) == 1 and set(models) <= MODELS, models
    registry = ModelRegistry()
    for model in models:
        registry.register(model, model)
    tools = ToolRegistry()
    def compile_only_tool(**kwargs):
        """Offline placeholder; compilation never executes tools or requests inference."""
        raise RuntimeError('Compile-only tool must not be executed')
    for name in TOOLS:
        tools.register(name, compile_only_tool)
    agent = compile_submission(folder, tool_registry=tools, model_registry=registry)
    return {'compiled_agent': agent.name, 'models': list(models),
            'compiler': 'adk-submission 0.2.13', 'google_adk': '1.36.1',
            'scope': 'Official schema/compiler with placeholder host tools; no model inference or score measured'}


def package(files, variant):
    folder = ROOT / 'agents' / variant
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    report = validate(folder)
    out = ROOT / 'submissions' / variant
    out.mkdir(parents=True, exist_ok=True)
    archive = out / 'submission.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o644 << 16
            z.writestr(info, files[name].encode(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert z.namelist().count('agent.yaml') == 1
        assert sum(i.file_size for i in z.infolist()) < 3 * 1024**3
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if variant == 'budget_fit':
        assert digest == EXPECTED_SHA, (digest, EXPECTED_SHA)
    report.update({'sha256': digest, 'bytes': archive.stat().st_size, 'source': SOURCE_REF,
                   'variant': variant, 'public_score_evidence': 'Own submission 57085975 scored 0.18 public on Kaggle; matches the independently reported 0.18 for this exact archive'})
    (out / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    (out / 'CREDITS.md').write_text(
        f'Adapted from [{SOURCE_REF}](https://www.kaggle.com/code/{SOURCE_REF}), Apache-2.0.\n'
        'Exact archive SHA independently published by dmitriigluzdov/gemma-4-measure-before-you-tune.\n'
        'Development variants are unscored experiments.\n')
    return archive, report


def make_notebook(files, variant, username):
    folder = ROOT / 'notebooks' / variant
    folder.mkdir(parents=True, exist_ok=True)
    code = ('import hashlib, zipfile\nfrom pathlib import Path\n'
            f'FILES = {files!r}\n'
            "out = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path.cwd()\n"
            "with zipfile.ZipFile(out / 'submission.zip', 'w') as z:\n"
            "    for name in sorted(FILES):\n"
            "        info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))\n"
            "        info.create_system = 3\n        info.external_attr = 0o644 << 16\n"
            "        z.writestr(info, FILES[name].encode(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)\n"
            "with zipfile.ZipFile(out / 'submission.zip') as z:\n"
            "    assert z.testzip() is None and z.namelist().count('agent.yaml') == 1\n"
            "print('SHA256:', hashlib.sha256((out / 'submission.zip').read_bytes()).hexdigest())\n"
            "print('Created:', out / 'submission.zip')\n")
    nb = nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_markdown_cell(
            f'# Gemma 4 {variant}\n\nBuilds the credited agent archive on CPU with Internet disabled. '
            f'Source: https://www.kaggle.com/code/{SOURCE_REF} (Apache-2.0). '
            'This packages the agent; Kaggle performs model inference during scoring. '
            'The reference and this account\'s submission 57085975 scored 0.18 public.'),
        nbformat.v4.new_code_cell(code)], metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
    nbformat.validate(nb)
    nbformat.write(nb, folder / 'baseline.ipynb')
    metadata = {'id': f'{username}/gemma-4-{variant.replace("_", "-")}-baseline',
                'title': f'Gemma 4 {variant.replace("_", " ").title()} Baseline',
                'code_file': 'baseline.ipynb', 'language': 'python', 'kernel_type': 'notebook',
                'is_private': True, 'enable_gpu': False, 'enable_internet': False,
                'competition_sources': ['gemma-4-developer-agent'], 'dataset_sources': [],
                'kernel_sources': [], 'model_sources': []}
    (folder / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--username', default='mdmobashirrahman')
    args = parser.parse_args()
    files = baseline_files()
    archive, report = package(files, 'budget_fit')
    make_notebook(files, 'budget_fit', args.username)
    print(archive, json.dumps(report))
    development = files.copy()
    development['prompts/system.md'] = (ROOT / 'configs/development_prompt.md').read_text()
    development['eval_config.yaml'] = 'evaluation:\n  timeout_seconds: 240\n  max_tool_calls: 28\n  max_time_minutes: 5\n  max_turns: 80\n'
    archive, report = package(development, 'development')
    make_notebook(development, 'development', args.username)
    print(archive, json.dumps(report))


if __name__ == '__main__':
    main()
