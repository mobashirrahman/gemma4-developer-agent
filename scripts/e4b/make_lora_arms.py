"""Arm folders and task lists for the E4B LoRA eval (docs/e4b_lora_plan_20261128.md s5).

  .venv/bin/python scripts/e4b/make_lora_arms.py tls_lines testloop_shell
For each arm: agents/e4b_<arm>_lora_<ad> = the arm + `adapter: <ad>` (ad in fA, fB, fA_mix, all, zero).
Task lists: scripts/e4b/tasks_fastapi.json (fastapi + httpx, fA/fA_mix held out), tasks_rich.json (fB held out),
tasks_lora_eval.json (their union, the control's list).
"""
from __future__ import annotations

import json, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ADAPTERS = ['fA', 'fB', 'fA_mix', 'all', 'zero']


def main(arms):
    valid = json.loads((ROOT / 'outputs/e4b/valid_tasks.json').read_text())
    fa = sorted(t for t in valid if t.split('_')[0] in ('fastapi', 'httpx'))
    fb = sorted(t for t in valid if t.split('_')[0] == 'rich')
    for name, ids in [('tasks_fastapi', fa), ('tasks_rich', fb), ('tasks_lora_eval', sorted(fa + fb))]:
        (ROOT / f'scripts/e4b/{name}.json').write_text(json.dumps(ids) + '\n')
    print('fastapi+httpx', len(fa), 'rich', len(fb))
    for arm in arms:
        src = ROOT / f'agents/e4b_{arm}'
        assert (src / 'agent.yaml').exists(), src
        for ad in ADAPTERS:
            d = ROOT / f'agents/e4b_{arm}_lora_{ad}'
            if d.exists():
                shutil.rmtree(d)
            shutil.copytree(src, d)
            y = (d / 'agent.yaml').read_text()
            assert 'adapter:' not in y and y.count('\nmodel: ') == 1
            y = y.replace('\nmodel: gemma-4-e4b-it-qat-w4a16-ct\n', f'\nmodel: gemma-4-e4b-it-qat-w4a16-ct\nadapter: {ad}\n')
            assert f'adapter: {ad}\n' in y
            (d / 'agent.yaml').write_text(y)
        print('made', arm, ADAPTERS)


if __name__ == '__main__':
    main(sys.argv[1:])
