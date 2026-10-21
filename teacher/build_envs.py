#!/usr/bin/env python3
"""Build per-repo Python envs offline from the competition dependency wheels.

Mirrors data/competition/sandbox/setup.py's slow path: collect dependency names
from the repo's pyproject.toml and requirements*.txt, keep those that exist in
the wheel directory (highest compatible version), install with --no-index. The
repo itself is never installed; tests import it through the PYTHONPATH repair
(workspace/src before workspace) that the CPU-control notebooks use.

  python teacher/build_envs.py [--repos fastapi httpx requests rich]
"""
import argparse
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WHEELS = REPO / 'data' / 'competition' / 'wheels'
OUT = REPO / 'data' / 'teacher_envs'
MINED = REPO / 'data' / 'mined' / 'repos'
SELF = {'fastapi': {'fastapi'}, 'httpx': {'httpx'}, 'requests': {'requests'}, 'rich': {'rich'}}
EXTRA = OUT / '_extra_wheels'   # PyPI supplements for deps the competition wheelhouse lacks
EXTRA_NAMES = ['typing_inspection', 'h11', 'dirty_equals', 'inline_snapshot', 'trustme', 'uvicorn', 'chardet',
               'pytest_asyncio', 'pytest_timeout', 'h2', 'socksio', 'brotli', 'zstandard', 'pyyaml',
               'python_multipart', 'email_validator', 'cryptography', 'trio', 'annotated_doc', 'pytest_httpbin', 'httpbin']
REQUIRED = {'requests': ['urllib3', 'certifi', 'charset_normalizer', 'idna'], 'httpx': ['httpcore', 'anyio', 'sniffio', 'certifi', 'idna'],
            'fastapi': ['starlette', 'pydantic', 'httpx'], 'rich': ['markdown_it_py', 'pygments']}
BASE = ['pytest', 'pluggy', 'iniconfig', 'packaging', 'pygments', 'colorama', 'typing_extensions']


def load_setup():
    spec = importlib.util.spec_from_file_location('swe_setup', REPO / 'data/competition/sandbox/setup.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def newest_base(repo):
    rows = [json.loads(l) for l in open(REPO / 'data/mined/tasks_candidates.jsonl')]
    rows = [r for r in rows if r['repo'].split('/')[1].lower() == repo]
    return max(rows, key=lambda r: r['created_at'])['base_commit']


def build(repo, setup):
    # mined checkouts sit on old HEADs; take dependency files from the newest task's base commit
    import tempfile
    ws = Path(tempfile.mkdtemp(prefix=f'dep_{repo}_'))
    subprocess.run(f'git -C {MINED / repo} archive {newest_base(repo)} | tar -x -C {ws}', shell=True, check=True)
    deps = setup.collect_from_pyproject(ws / 'pyproject.toml') + setup.collect_from_requirements_files(ws)
    avail = {}
    for w in WHEELS.glob('*.whl'):
        avail.setdefault(setup.normalize_pkg_name(w.name.split('-')[0]), w.name.split('-')[0])
    names = {setup.normalize_pkg_name(d) for d in deps + BASE + REQUIRED[repo]}
    names -= {setup.normalize_pkg_name(s) for s in SELF[repo]}
    names = sorted(n for n in names if n in avail)
    use_extra = EXTRA.exists() and not NO_EXTRA and repo != 'rich'   # rich's own tests need none; inline-snapshot clashes with workspace rich
    if use_extra:
        names = sorted(set(names) | {setup.normalize_pkg_name(n) for n in EXTRA_NAMES})
    env = OUT / repo / 'venv'
    if env.exists():
        shutil.rmtree(env)
    env.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['uv', 'venv', '--python', '/usr/bin/python3.12', '--seed', str(env)], check=True)
    cmd = ['uv', 'pip', 'install', '--python', str(env / 'bin/python'), '--offline', '--no-index',
           '--find-links', str(WHEELS), *(['--find-links', str(EXTRA)] if use_extra else []), *names]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        # fall back to one-by-one so a single conflicting wheel does not sink the env
        print(r.stderr[-1500:], file=sys.stderr)
        for n in names:
            subprocess.run(cmd[:-len(names)] + [n], capture_output=True, text=True)
    freeze = subprocess.run(['uv', 'pip', 'freeze', '--python', str(env / 'bin/python')],
                            capture_output=True, text=True).stdout.splitlines()
    (OUT / repo / 'freeze.txt').write_text('\n'.join(freeze) + '\n')
    shutil.rmtree(ws, ignore_errors=True)
    return {'repo': repo, 'requested': names, 'installed': freeze}


NO_EXTRA = False

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--repos', nargs='*', default=list(SELF))
    ap.add_argument('--no-extra-wheels', action='store_true', help='competition wheels only')
    a = ap.parse_args()
    NO_EXTRA = a.no_extra_wheels
    setup = load_setup()
    res = [build(r, setup) for r in a.repos]
    (OUT / 'manifest.json').write_text(json.dumps(res, indent=1))
    for r in res:
        print(r['repo'], len(r['installed']), 'pkgs')
