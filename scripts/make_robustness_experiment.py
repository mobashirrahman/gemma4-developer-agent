"""Generate the paired robustness notebook; generation never launches a job."""
import ast, base64, gzip, hashlib, io, json, re, sys, tarfile
from datetime import datetime, timezone
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from make_adapter_check_notebook import CELLS, code

MANIFEST_PATH = ROOT / 'experiments/robustness_20261111/manifest.json'
BASELINE_PATH = ROOT / 'experiments/rich_arms/baseline.json'
RANKER_PATH = ROOT / 'agent_tools/localize.py'
OUT = ROOT / 'notebooks/robustness_20261111'


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def pygments_bundle():
    proof = json.loads((ROOT / 'research/analysis/robustness_controls_repaired_20261111.json').read_text())
    by_task = {iid: r['pygments'] for iid, r in proof['environment_repairs'].items()}
    bundles = {}
    for version in sorted(set(by_task.values())):
        pkg = next((ROOT / 'data/task_envs' / ('robustness_rich_pygments_' + version)).glob('venv/lib/python*/site-packages/pygments'))
        raw = io.BytesIO()
        with gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode='w') as tf:
                tf.add(pkg, arcname='pygments', filter=lambda ti: None if '__pycache__' in ti.name else ti)
        bundles[version] = base64.b64encode(raw.getvalue()).decode()
    return bundles, by_task


def uncapped(files):
    files = dict(files)
    prompt = files['prompts/system.md']
    section = re.search(r'^## Budget:.*?(?=^## )', prompt, flags=re.M | re.S)
    assert section, 'baseline Budget section not found'
    files['prompts/system.md'] = prompt[:section.start()] + prompt[section.end():]
    files['eval_config.yaml'] = (files['eval_config.yaml']
                                 .replace('max_tool_calls: 28', 'max_tool_calls: null')
                                 .replace('max_time_minutes: 8', 'max_time_minutes: 6')
                                 .replace('max_turns: 80', 'max_turns: null'))
    assert 'max_tool_calls: null' in files['eval_config.yaml'] and 'max_turns: null' in files['eval_config.yaml']
    assert 'max_time_minutes: 6' in files['eval_config.yaml'] and '## Budget:' not in files['prompts/system.md']
    return files


manifest = json.loads(MANIFEST_PATH.read_text())
baseline = json.loads(BASELINE_PATH.read_text())
files = {'baseline': dict(baseline['files']),
         'localization_prepass': dict(baseline['files']),
         'uncapped_calls': uncapped(baseline['files'])}
limits = {'baseline': dict(baseline['limits']),
          'localization_prepass': dict(baseline['limits']),
          'uncapped_calls': {**baseline['limits'], 'max_tool_calls': None, 'max_time_minutes': 6, 'max_turns': None}}
ranker_source = RANKER_PATH.read_text()
pygments_bundles, pygments_by_task = pygments_bundle()
experiment = {
    'experiment': 'robustness-20261111-paired-screen',
    'created_at': datetime.now(timezone.utc).isoformat(),
    'panel': manifest['panel'],
    'panel_arms': manifest['arms'],
    'manifest_path': 'experiments/robustness_20261111/manifest.json',
    'manifest_sha256': sha(MANIFEST_PATH.read_bytes()),
    'baseline_source': 'experiments/rich_arms/baseline.json',
    'baseline_source_sha256': sha(BASELINE_PATH.read_bytes()),
    'ranker_source': 'agent_tools/localize.py',
    'ranker_source_sha256': sha(ranker_source),
    'arms': {name: {'file_hashes': {rel: sha(text) for rel, text in content.items()},
                    'limits': limits[name]} for name, content in files.items()},
    'limits': {'global_cap_seconds': 3 * 3600, 'control_runs': 2, 'gpu_quota_hours': 0,
               'control_preflight': 'gold resolved/exit0 and empty exit1 with a behavioral test failure, twice per label, for all 12; any failure aborts',
               'time_budget': 'uncapped_calls has max_tool_calls/max_turns null and six minutes; baseline 8 minutes/28 calls',
               'environment': 'workspace/src before workspace on PYTHONPATH for every control and arm; Rich Pygments pinned to per-task poetry.lock',
               'arm_block': 'rotate arm order per task and require the full three-arm block time before starting'},
    'control_runs': 2,
    'global_cap_seconds': 3 * 3600,
    'gpu_quota_hours': 0,
    'scope': 'Private paired GPU screen; generation does not launch. Recheck account quota before push.',
    'labels': ['host-side mechanism screen', 'localization_prepass is not submission-ready'],
    'dependencies': 'Only the pinned Rich Pygments repair is implemented. Any unresolved repository dependency or invalid control is an explicit abort blocker; 127/129 repaired parity is not claimed.',
}
settings = ('EXPERIMENT = %r\nARM_FILES = %r\nRANKER_SOURCE = %r\n'
            'PYGMENTS_BUNDLES = %r\nPYGMENTS_BY_TASK = %r\n'
            % (experiment, files, ranker_source, pygments_bundles, pygments_by_task))
payload = (ROOT / 'scripts/robustness_remote.py').read_text()
intro = (
    '# Paired robustness screen (2026-11-11)\n\n'
    f'Panel: `{MANIFEST_PATH.name}` ({len(manifest["panel"])} fixed tasks). Arms: '
    '`baseline` (exact `experiments/rich_arms/baseline.json`), `localization_prepass` '
    '(same prompt/budgets; deterministic lexical ranker on the clean snapshot, top-10 paths appended '
    'before the agent starts; host-side mechanism screen, not submission-ready), and `uncapped_calls` '
    '(six-minute cap, no tool-call or turn budget, baseline Budget section removed). '
    'Gold/empty controls run twice for all 12 with `workspace/src` on `PYTHONPATH` and Rich Pygments '
    'pinned to each source `poetry.lock`. Any invalid control or unresolved dependency aborts '
    'before model load. Generation does not launch; live GPU quota must be checked before pushing. The global cap is three hours.')
cells = [nbformat.v4.new_markdown_cell(intro), code(CELLS['env']), code(CELLS['install']),
         code(settings), code(payload)]
for cell in cells:
    if cell.cell_type == 'code':
        ast.parse(cell.source)
nb = nbformat.v4.new_notebook(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
nbformat.validate(nb)
OUT.mkdir(parents=True, exist_ok=True)
nbformat.write(nb, OUT / 'experiment.ipynb')
metadata = json.loads((ROOT / 'notebooks/opus_ws_31b-base/kernel-metadata.json').read_text())
metadata.update(id='mdmobashirrahman/gemma-4-robustness-20261111',
                title='Gemma 4 Robustness 2026-11-11 Paired Screen',
                code_file='experiment.ipynb', enable_gpu=True, enable_internet=False)
(OUT / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
(OUT / 'manifest.json').write_text(json.dumps(experiment, indent=2) + '\n')
print(OUT, len(manifest['panel']), 'tasks', 'pygments', pygments_by_task)
