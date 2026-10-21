"""Build N CPU control notebooks covering every task not yet validated/excluded under the src/ repair."""
import ast, json, random
from datetime import datetime, timezone
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parents[1]
N = 3
SCREENED = ['gemma-4-panel-controls/panel_screen', 'gemma-4-confirmation-controls/panel_screen',
            'gemma-4-src-layout-controls/control_screen']
VALID_ASSUMED = ['rich_2725', 'rich_3278']  # paired-edit-recovery, accepted by status doc


def main():
    tasks = [json.loads(l) for l in (ROOT / 'data/competition/tasks.jsonl').read_text().splitlines() if l.strip()]
    done = set(VALID_ASSUMED)
    for s in SCREENED:
        for r in json.loads((ROOT / 'outputs/experiments' / s / 'control_screen.json').read_text()):
            done.add(r['task_id'])
    cand = [t for t in tasks if t['instance_id'] not in done]
    print(len(tasks), 'tasks;', len(done), 'screened with repair;', len(cand), 'candidates')
    rng = random.Random(20261020)
    by = {}
    for t in cand:
        by.setdefault(t['repo'], []).append(t['instance_id'])
    parts = [[] for _ in range(N)]
    for repo in sorted(by):  # stratified round-robin so every kernel gets each repo
        ids = sorted(by[repo]); rng.shuffle(ids)
        for i, x in enumerate(ids):
            parts[i % N].append(x)
    parent = nbformat.read(ROOT / 'notebooks/panel_screen/controls.ipynb', as_version=4)
    meta0 = json.loads((ROOT / 'notebooks/panel_screen/kernel-metadata.json').read_text())
    for k, ids in enumerate(parts):
        suffix = 'abc'[k]; name = f'panel_expansion_{suffix}'
        nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(c.source) if c.cell_type == 'markdown'
                                             else nbformat.v4.new_code_cell(c.source) for c in parent.cells],
                                      metadata=parent.metadata)
        values = {}
        for node in ast.parse(nb.cells[3].source).body:
            if isinstance(node, ast.Assign):
                values[node.targets[0].id] = ast.literal_eval(node.value)
        m = values['EXPERIMENT']
        m.update(experiment=f'cpu-panel-expansion-{suffix}', created_at=datetime.now(timezone.utc).isoformat(),
                 candidate_task_ids=ids, session_hard_limit_seconds=9000, session_soft_limit_seconds=7200)
        nb.cells[3].source = f"EXPERIMENT = {m!r}\nARM_FILES = {values['ARM_FILES']!r}"
        nb.cells[4].source = nb.cells[4].source.replace("WORKING_DIR / 'panel_screen'", f"WORKING_DIR / '{name}'")
        assert name in nb.cells[4].source
        nb.cells[6].source = nb.cells[6].source.replace('> 2400', '> 7200').replace('at 40 minutes', 'at 2 hours')
        nb.cells[0].source = (f'# CPU-only task controls (panel expansion {suffix})\n\n{len(ids)} not-yet-screened tasks; '
            'src/-layout repair; gold and empty through the unchanged verifier; no inference, no GPU.')
        for c in nb.cells:
            if c.cell_type == 'code': ast.parse(c.source)
        nbformat.validate(nb)
        f = ROOT / 'notebooks' / name; f.mkdir(exist_ok=True)
        nbformat.write(nb, f / 'controls.ipynb')
        meta = dict(meta0, id=f'mdmobashirrahman/gemma-4-panel-expansion-{suffix}',
                    title=f'Gemma 4 Panel Expansion {suffix.upper()}', enable_gpu=False, is_private=True)
        (f / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
        (f / 'manifest.json').write_text(json.dumps(m, indent=2) + '\n')
        print(name, len(ids))

if __name__ == '__main__':
    main()
