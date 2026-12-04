"""Generate the Opus E2B weight-edit paired notebook (unchanged vs edited, official vLLM + LoRA)."""
import argparse, ast, base64, json, random, sys
from pathlib import Path
import nbformat
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from make_adapter_check_notebook import CELLS, code

ap = argparse.ArgumentParser(); ap.add_argument('--adapter', type=Path, default=None)
ap.add_argument('--n', type=int, default=24); ap.add_argument('--model', default='gemma-4-e2b-it-qat-w4a16-ct'); ap.add_argument('--time-cap', type=int, default=4 * 3600)
ap.add_argument('--max-calls', type=int, default=28); ap.add_argument('--max-minutes', type=int, default=8)
ap.add_argument('--config', type=Path, default=ROOT / 'configs/weight_space_e2b.json')
ap.add_argument('--tag', default=None, help='notebook/kernel tag override')
a = ap.parse_args()
cfg = json.loads(a.config.read_text())
splits = json.loads((ROOT / 'research/weight_space_e2b/splits.json').read_text())
pool = sorted(t['task_id'] for t in splits['tasks'] if t['previously_control_valid'] and t['task_id'] != 'rich_2725')
random.Random(20261104).shuffle(pool)
panel = pool[:a.n]
enc = None if a.adapter is None else {n: base64.b64encode((a.adapter / n).read_bytes()).decode() for n in ('adapter_config.json', 'adapter_model.safetensors', 'edit_manifest.json')}
probe = None if a.adapter is None else json.loads((a.adapter / 'probe.json').read_text())
files = {k: v.replace(cfg['model'], a.model) for k, v in cfg['agent_files'].items()}
setup = (f"PANEL = {panel!r}\nAGENT_FILES = {files!r}\nAGENT_MODEL = {a.model!r}\nMODEL_NAME = {a.model!r}\n"
         f"ENCODED = {enc!r}\nPROBE = {probe!r}\n")
payload = ((Path(__file__).parent / 'remote_paired.py').read_text()
           .replace('TIME_CAP_SECONDS', str(a.time_cap))
           .replace('MAX_TOOL_CALLS', str(a.max_calls))
           .replace('MAX_TIME_MINUTES', str(a.max_minutes)))
cells = [nbformat.v4.new_markdown_cell('# Gemma 4 E2B gradient-free weight edit: paired eval\n\nUnchanged vs rank-1 LoRA (L34 down_proj escape-quote correction). Private practice run, no submission.'),
         code(CELLS['env']), code(CELLS['install']), code(setup), code(payload)]
for c in cells:
    if c.cell_type == 'code': ast.parse(c.source)
nb = nbformat.v4.new_notebook(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
tag = a.tag or (('e4b' if 'e4b' in a.model else 'e2b') + ('' if a.adapter else '-base'))
out = ROOT / f'notebooks/opus_ws_{tag}'; out.mkdir(exist_ok=True)
nbformat.write(nb, out / 'experiment.ipynb')
meta = json.loads((ROOT / 'notebooks/weight_space_e2b/kernel-metadata.json').read_text())
meta.update(id=f'mdmobashirrahman/gemma-4-opus-ws-{tag}', title=f'Gemma 4 Opus WS {tag.upper()}',
            model_sources=[f'google/gemma-4/Other/{a.model}/2'])
(out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
json.dump({'panel': panel, 'adapter': str(a.adapter)}, open(out / 'panel.json', 'w'), indent=1)
print(out, panel)
