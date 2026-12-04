"""Generate the bounded official-serving E2B calibration/adapter-transport notebook.

Reuses the existing paired evaluator and environment repair. Does not push a kernel.
"""
import ast
import argparse
import base64
import hashlib
import json
from pathlib import Path

import nbformat
from make_adapter_check_notebook import CELLS, code

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--stage', choices=['calibration', 'development', 'heldout'], default='calibration')
    parser.add_argument('--candidate', type=Path, help='Exported adapter directory (required for paired stages)')
    parser.add_argument('--selection', type=Path, help='Frozen selection JSON, required for heldout')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/weight_space_e2b.json',
                        help='Experiment config; use configs/weight_space_e2b_v2.json for the v2 prompt')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    splits = json.loads((ROOT / 'research/weight_space_e2b/splits.json').read_text())
    existing = nbformat.read(ROOT / 'notebooks/paired_edit_recovery/experiment.ipynb', 4)
    helper = next(c.source for c in existing.cells if 'def config_for(' in c.source)
    helper = helper[helper.index('def run_sync('):]
    # The archived paired notebook predates phase-1 timing in its generator.
    helper = helper.replace('result=None, error=None):', 'result=None, error=None, timings=None):')
    helper = helper.replace('    records.append(rec)', '    if timings:\n        rec.update(timings)\n    records.append(rec)')
    # Keep raw evaluator results and trace files with the same API as prior screens.
    repair = nbformat.read(ROOT / 'notebooks/src_controls/controls.ipynb', 4).cells[5].source
    repair = repair.replace("task.instance_id", "str(sandbox_id)")
    runner = (ROOT / 'scripts/weight_space_e2b_remote.py').read_text()
    core = (ROOT / 'scripts/weight_space_e2b.py').read_text()
    setup = f"CFG = {cfg!r}\nSPLITS = {splits!r}\nSTAGE = {args.stage!r}\n"
    payload = runner[runner.index('# REUSED_HELPERS'):]
    if args.stage != 'calibration':
        assert args.candidate is not None, '--candidate is required'
        edit = json.loads((args.candidate / 'edit_manifest.json').read_text())
        assert edit['purpose'] == 'candidate' and edit['strength'] != 0, 'Transport/zero controls are not candidates'
        adapter_sha = hashlib.sha256((args.candidate / 'adapter_model.safetensors').read_bytes()).hexdigest()
        assert adapter_sha == edit['adapter_sha256']
        assert edit['base_id'] == cfg['model_source']
        selection = None
        if args.stage == 'heldout':
            assert args.selection is not None, 'Freeze the candidate before heldout'
            selection = json.loads(args.selection.read_text())
            assert selection['adapter_sha256'] == adapter_sha
            assert selection['config_sha256'] == hashlib.sha256(args.config.read_bytes()).hexdigest()
            assert selection['splits_sha256'] == cfg['splits_sha256']
            assert selection['development_comparison']['complete'] and selection['mechanism_evidence']
        # Track unique nonzero candidates before any execution; cap at six.
        ledger_path = ROOT / 'research/weight_space_e2b/candidate_ledger.json'
        ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else []
        if adapter_sha not in [x['sha256'] for x in ledger]:
            assert len(ledger) < cfg['budget']['max_nonzero_candidates'], 'Candidate budget exhausted'
            ledger.append({'sha256': adapter_sha, 'evidence': edit['evidence'], 'path': str(args.candidate)})
            ledger_path.write_text(json.dumps(ledger, indent=2) + '\n')
        encoded = {n: base64.b64encode((args.candidate / n).read_bytes()).decode() for n in
                   ('adapter_config.json', 'adapter_model.safetensors', 'edit_manifest.json')}
        setup += f"ENCODED_ADAPTER = {encoded!r}\nSELECTION = {selection!r}\n"
        payload = payload[:payload.index("server = None\nstage = 'preflight'")]
        payload += (ROOT / 'scripts/weight_space_e2b_paired.py').read_text()
    cells = [nbformat.v4.new_markdown_cell(
        '# E2B weight-space experiment: calibration and deployment gate\n\n'
        'Private, offline, QAT version 2; at most one hour on 4×L4. '
        'Unchanged Budget-Fit settings. Synthetic transport adapters are controls, '
        'not candidate improvements. Gold/empty controls run before inference. '
        'No training, automatic candidate selection, or leaderboard submission.\n\n'
        'Reuses Ryan Holbrook’s official starter and the credited Budget-Fit agent.'),
        code(CELLS['env']), code(CELLS['install']),
        code(setup +
             f"Path('/kaggle/working/weight_space_e2b.py').write_text({core!r})\n"
             "import sys\nsys.path.insert(0, '/kaggle/working')"),
        code(runner[:runner.index('# REUSED_HELPERS')]),
        code(helper), code(repair), code(payload)]
    for c in cells:
        if c.cell_type == 'code':
            ast.parse(c.source)
    nb = nbformat.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
    nbformat.validate(nb)
    suffix = '' if args.stage == 'calibration' else '_' + args.stage
    out = ROOT / ('notebooks/weight_space_e2b' + suffix)
    out.mkdir(exist_ok=True)
    nbformat.write(nb, out / 'experiment.ipynb')
    meta = json.loads((ROOT / 'notebooks/adapter_serving_check/kernel-metadata.json').read_text())
    meta.update(id='mdmobashirrahman/gemma-4-weight-space-e2b' + suffix.replace('_', '-'), title='Gemma 4 Weight Space E2B' + suffix.replace('_', ' '),
                code_file='experiment.ipynb', model_sources=[cfg['model_source'].replace('/other/', '/Other/')])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(out)


if __name__ == '__main__':
    main()
