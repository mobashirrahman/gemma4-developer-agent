"""Revalidate the fixed all-repo panel, using Rich's source lockfile for Pygments."""
import json
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tomllib

import build_task_envs as b

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', type=Path, default=ROOT / 'experiments/robustness_20261111/manifest.json')
    ap.add_argument('--out', type=Path, default=ROOT / 'research/analysis/robustness_controls_repaired_20261111.json')
    args = ap.parse_args()
    manifest = json.loads(args.manifest.read_text())
    tasks = {t['instance_id']: t for t in map(json.loads, open(b.c.COMP_TASKS))}
    original_build = b.build_env
    envs = {}
    provenance = {}
    for iid in manifest['panel']:
        task = tasks[iid]
        rc = b.recipe(task)
        base = original_build(rc)
        envs[iid] = base
        if b.c.repo_short(task) != 'rich':
            continue
        lock = subprocess.check_output(['git', '-C', str(b.c.REPOS / 'rich'),
                                        'show', task['base_commit'] + ':poetry.lock'], text=True)
        version = next(p['version'] for p in tomllib.loads(lock)['package'] if p['name'] == 'pygments')
        folder = ROOT / 'data/task_envs' / ('robustness_rich_pygments_' + version)
        env = folder / 'venv'
        requirements = (base.parent / 'freeze.txt').read_text()
        requirements = '\n'.join('pygments==' + version if l.startswith('pygments==') else l
                                 for l in requirements.splitlines()) + '\n'
        if not env.exists():
            subprocess.run(['uv', 'venv', '--python', str(base / 'bin/python'), str(env)], check=True)
        (folder / 'requirements.txt').write_text(requirements)
        subprocess.run(['uv', 'pip', 'install', '--python', str(env / 'bin/python'),
                        '-r', str(folder / 'requirements.txt')], check=True)
        envs[iid] = env
        provenance[iid] = {'base_commit': task['base_commit'], 'source': 'poetry.lock',
                           'pygments': version, 'requirements': requirements}

    def run(iid):
        # screen() obtains its environment by recipe; each thread receives a
        # task-specific recipe key without mutating a shared environment.
        task = tasks[iid]
        rc = b.recipe(task)
        rc['_robustness_instance_id'] = iid
        return rc

    recipes = {iid: run(iid) for iid in manifest['panel']}
    original_recipe = b.recipe
    b.recipe = lambda task: recipes[task['instance_id']]
    b.build_env = lambda rc: envs[rc['_robustness_instance_id']]
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = list(pool.map(lambda iid: b.screen(tasks[iid], runs=2), manifest['panel']))
    finally:
        b.recipe = original_recipe
        b.build_env = original_build
    output = {'panel': manifest['panel'], 'controls': rows, 'environment_repairs': provenance,
              'valid': all(r.get('valid') for r in rows),
              'scope': 'CPU development controls, not GPU inference or leaderboard scoring'}
    target = args.out
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(output, indent=2) + '\n')
    print(f"valid {sum(bool(r.get('valid')) for r in rows)}/{len(rows)}; {target}")
    if not output['valid']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
