"""Generate a multi-arm prompt panel notebook for the 31B model (no adapter).

Usage:
  python scripts/opus_ws/make_multiarm_notebook.py --tag rich-a \
      --arms baseline,davis_v19 --panel-file data/competition/panel_rich12.json
"""
import argparse, ast, json, sys
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from make_adapter_check_notebook import CELLS, code

ap = argparse.ArgumentParser()
ap.add_argument('--tag', required=True)
ap.add_argument('--arms', required=True, help='comma-separated arm names from experiments/rich_arms/')
ap.add_argument('--panel-file', type=Path, required=True)
ap.add_argument('--time-cap', type=int, default=4 * 3600)
ap.add_argument('--model', default='gemma-4-31b-it-qat-w4a16-ct')
a = ap.parse_args()

names = [n.strip() for n in a.arms.split(',') if n.strip()]
arms, limits = {}, {}
for n in names:
    d = json.loads((ROOT / 'experiments/rich_arms' / f'{n}.json').read_text())
    arms[n] = d['files']
    limits[n] = d['limits']
panel = json.loads(a.panel_file.read_text())

setup = (f"PANEL = {panel!r}\n"
         f"ARMS = {arms!r}\n"
         f"ARM_LIMITS = {limits!r}\n"
         f"ARM_ORDER = {names!r}\n"
         f"MODEL_NAME = {a.model!r}\n"
         f"AGENT_MODEL = {a.model!r}\n")
payload = ((Path(__file__).parent / 'remote_multiarm.py').read_text()
           .replace('TIME_CAP_SECONDS', str(a.time_cap)))

arm_desc = ', '.join(f"{n} ({len(arms[n]['prompts/system.md'])} chars)" for n in names)
cells = [
    nbformat.v4.new_markdown_cell(
        f"# Gemma 4 31B multi-arm prompt panel: {', '.join(names)}\n\n"
        f"Private practice run. Panel: `{a.panel_file.name}` ({len(panel)} live-solvable tasks). "
        f"Arms: {arm_desc}. Controls are gold/empty per task; only discriminating tasks are run."),
    code(CELLS['env']), code(CELLS['install']), code(setup), code(payload),
]
for c in cells:
    if c.cell_type == 'code':
        ast.parse(c.source)

nb = nbformat.v4.new_notebook(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
out = ROOT / f'notebooks/opus_ws_{a.tag}'
out.mkdir(exist_ok=True)
nbformat.write(nb, out / 'experiment.ipynb')
meta = json.loads((ROOT / 'notebooks/opus_ws_31b-base/kernel-metadata.json').read_text())
meta.update(id=f'mdmobashirrahman/gemma-4-opus-ws-{a.tag}', title=f'Gemma 4 Opus WS {a.tag.upper()}',
            machine_shape='NvidiaL4',
            model_sources=[f'google/gemma-4/Other/{a.model}/2'])
(out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
json.dump({'panel': panel, 'arms': names}, open(out / 'panel.json', 'w'), indent=1)
print(out, names, len(panel), 'tasks')
