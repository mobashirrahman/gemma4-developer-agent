"""Test a local src-layout environment repair on CPU, retaining the official verifier."""
import ast
import json
from pathlib import Path
import textwrap

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT / 'notebooks/control_screen'
    nb = nbformat.read(source / 'controls.ipynb', as_version=4)
    values = {}
    for node in ast.parse(nb.cells[3].source).body:
        if isinstance(node, ast.Assign):
            values[node.targets[0].id] = ast.literal_eval(node.value)
    manifest = values['EXPERIMENT']
    manifest.update(experiment='cpu-src-layout-controls-v1',
                    candidate_task_ids=['httpx_3672', 'requests_7315', 'requests_6644', 'requests_7427'],
                    environment_change='Prefix sandbox PYTHONPATH with workspace/src, then workspace. Same for gold and empty. No tests, assertions, patches or verifier changed.')
    nb.cells[3].source = f"EXPERIMENT = {manifest!r}\nARM_FILES = {values['ARM_FILES']!r}"
    nb.cells[0].source = ('# CPU src-layout environment diagnostic\n\n'
                          'Repeats four gold/empty controls with workspace/src before workspace on PYTHONPATH. '
                          'The official subprocess harness skips editable installs. '
                          'This is a documented local environment repair, not a claim of unchanged scoring equivalence. '
                          'No test or source patch is modified; both controls receive the same environment. '
                          'Package origins are recorded before verification.')
    repair = textwrap.dedent('''
        import shlex
        from swegemma.sandbox import SubprocessManager
        original_exec = SubprocessManager.exec
        origin_records = []

        def src_layout_exec(self, sandbox_id, command, *args, **kwargs):
            workspace = self.sandboxes[sandbox_id]['workspace']
            pythonpath = str(workspace / 'src') + ':' + str(workspace)
            prefix = 'export PYTHONPATH=' + shlex.quote(pythonpath) + '\\n'
            if '-m pytest ' in command:
                probe = 'import importlib.util,json; print(json.dumps({m: getattr(importlib.util.find_spec(m), "origin", None) for m in ["requests", "httpx", "fastapi", "rich"]}))'
                observed = original_exec(self, sandbox_id, prefix + 'python3 -s -c ' + shlex.quote(probe))
                origin_records.append({'task_id': task.instance_id, 'sandbox_id': sandbox_id,
                                       'module_origins': observed.stdout, 'probe_error': observed.stderr})
                (OUT / 'import_origins.json').write_text(json.dumps(origin_records, indent=2))
            return original_exec(self, sandbox_id, prefix + command, *args, **kwargs)

        SubprocessManager.exec = src_layout_exec
        print('Local development environment repair enabled; verification and labels unchanged.', flush=True)
    ''').strip()
    nb.cells.insert(5, nbformat.v4.new_code_cell(repair))
    for cell in nb.cells:
        if cell.cell_type == 'code':
            ast.parse(cell.source)
    nbformat.validate(nb)
    folder = ROOT / 'notebooks/src_controls'
    folder.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, folder / 'controls.ipynb')
    metadata = json.loads((source / 'kernel-metadata.json').read_text())
    metadata.update(id='mdmobashirrahman/gemma-4-src-layout-controls', title='Gemma 4 Src Layout Controls')
    (folder / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(folder)


if __name__ == '__main__':
    main()
