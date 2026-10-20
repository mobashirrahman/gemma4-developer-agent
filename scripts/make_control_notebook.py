"""Generate a CPU-only task-control screen notebook (no inference).

Selects candidates by fixed-seed repository strata from a published soundness mask,
then builds a Kaggle CPU notebook that runs gold and empty patches through the
unchanged official verifier. Optionally includes the local src/-layout sandbox
repair when the source notebook carries it (paired_edit_recovery_12b does).

Never changes tests or source patches; exclusions are retained in full.
"""
import argparse
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import random

import nbformat
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def used_task_ids():
    used = set(json.loads((ROOT / 'research/analysis/pilot_task_ids.json').read_text()))
    for manifest in (ROOT / 'notebooks').glob('*/experiment_manifest.json'):
        data = json.loads(manifest.read_text())
        used.update(data.get('candidate_task_ids', []))
    for manifest in (ROOT / 'notebooks').glob('*/manifest.json'):
        data = json.loads(manifest.read_text())
        used.update(data.get('candidate_task_ids', []))
    return used


def select_panel(per_repo, seed):
    tasks = [json.loads(l) for l in (ROOT / 'data/competition/tasks.jsonl').read_text().splitlines() if l.strip()]
    mask = pd.read_csv(ROOT / 'data/public/dmitriigluzdov__gemma-4-task-soundness-and-local-results/task_soundness.csv')
    sound = set(mask.loc[mask.sound == 1, 'task_id'])
    used = used_task_ids()
    rng = random.Random(seed)
    panel = []
    for repo in sorted({t['repo'] for t in tasks}):
        pool = sorted(t['instance_id'] for t in tasks
                      if t['repo'] == repo and t['instance_id'] in sound and t['instance_id'] not in used)
        rng.shuffle(pool)
        panel.extend(pool[:per_repo])
    return panel, used


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', default='notebooks/paired_edit_recovery_12b/experiment.ipynb')
    parser.add_argument('--cells', type=int, default=7, help='number of leading cells to reuse (7 keeps the src repair in the 12b source)')
    parser.add_argument('--out', default='notebooks/panel_screen')
    parser.add_argument('--kernel-id', default='mdmobashirrahman/gemma-4-panel-controls')
    parser.add_argument('--title', default='Gemma 4 Panel Controls')
    parser.add_argument('--label', default='cpu-panel-screen-v1')
    parser.add_argument('--per-repo', type=int, default=4)
    parser.add_argument('--seed', type=int, default=20261015)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    panel, used = select_panel(args.per_repo, args.seed)
    print('excluded used ids:', len(used))
    print('panel:', panel)
    if args.dry_run:
        return

    parent = nbformat.read(ROOT / args.source, as_version=4)
    cells = parent.cells[:args.cells]
    assignment = ast.parse(cells[3].source)
    values = {}
    for node in assignment.body:
        if isinstance(node, ast.Assign):
            values[node.targets[0].id] = ast.literal_eval(node.value)
    manifest = values['EXPERIMENT']
    manifest.update(experiment=args.label, created_at=datetime.now(timezone.utc).isoformat(),
                    candidate_task_ids=panel, maximum_gpu_quota_hours=0,
                    session_hard_limit_seconds=5400, session_soft_limit_seconds=2400)
    cells[3].source = f"EXPERIMENT = {manifest!r}\nARM_FILES = {values['ARM_FILES']!r}"
    output_name = Path(args.out).name
    cells[4].source = cells[4].source.replace("WORKING_DIR / 'paired_edit_recovery'", f"WORKING_DIR / '{output_name}'")
    cells[0] = nbformat.v4.new_markdown_cell(
        '# CPU-only task environment controls (panel screen)\n\n'
        f'{len(panel)} candidates selected by fixed-seed repository strata from a published mask, '
        'with the local src/-layout import repair applied to the sandbox. Gold and empty patches run '
        'through the unchanged official verifier; no agent inference and no GPU. '
        'Public mask validity is not assumed to transfer: every exclusion and full test output is retained. '
        'Gold labels are used only in the verifier and never enter agent prompts.')
    cells.append(nbformat.v4.new_code_cell(
        "summary = {'valid_task_ids': [t.instance_id for t in valid_tasks], 'records': len(records), "
        "'seconds': time.monotonic() - SESSION_STARTED, 'gpu_used': False}\n"
        "(OUT / 'summary.json').write_text(json.dumps(summary, indent=2))\nprint(json.dumps(summary), flush=True)"))
    repair = 'SubprocessManager.exec = src_layout_exec' in '\n'.join(c.source or '' for c in cells)
    nb = nbformat.v4.new_notebook(cells=cells, metadata=parent.metadata)
    for cell in nb.cells:
        if cell.cell_type == 'code':
            ast.parse(cell.source)
    nbformat.validate(nb)
    folder = ROOT / args.out
    folder.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, folder / 'controls.ipynb')
    source_meta = json.loads((ROOT / 'notebooks/control_screen/kernel-metadata.json').read_text())
    source_meta.update(id=args.kernel_id, title=args.title, code_file='controls.ipynb',
                       enable_gpu=False, model_sources=[], enable_internet=False)
    (folder / 'kernel-metadata.json').write_text(json.dumps(source_meta, indent=2) + '\n')
    (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (folder / 'selection.json').write_text(json.dumps({'panel': panel, 'excluded_count': len(used),
        'seed': args.seed, 'per_repo': args.per_repo, 'repair': repair,
        'source': args.source, 'selected_at': datetime.now(timezone.utc).isoformat()}, indent=2) + '\n')
    print(folder, '| repair included:', repair)


if __name__ == '__main__':
    main()
