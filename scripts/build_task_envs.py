#!/usr/bin/env python3
"""Per-task Python 3.13 envs approximating the official scorer sandbox, plus re-validation of broken tasks.

Official sandbox (data/competition/docker/Dockerfile.sandbox): python:3.13-slim, deps from /wheels (data/competition/wheels),
workspace + its subdirs on sys.path via workspace_paths.pth, pytest.ini/conftest from sandbox/setup.py, tests run with
`python -s -m pytest <test files> -p no:anyio -o timeout=0 -o python_classes="Test* *Test"`, PYTHONSAFEPATH=1.
No container runtime is available here (no docker/podman/apptainer; bwrap fails), so we replicate with uv python 3.13 venvs.

Recipe per task = {repo, starlette pin (highest official wheel satisfying the repo's pyproject at base_commit), pydantic major,
extras from PyPI (pinned+recorded in data/task_envs/<key>/freeze.txt)}.  Envs are shared by identical recipe.

  python scripts/build_task_envs.py diagnose            # recipes for all excluded tasks
  python scripts/build_task_envs.py validate --jobs 10  # build envs + gold/empty x2 for the 56 excluded tasks
"""
import argparse, hashlib, json, os, re, resource, subprocess, sys, shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from teacher import common as c  # noqa: E402
from packaging.specifiers import SpecifierSet  # noqa: E402
from packaging.version import Version  # noqa: E402

WHEELS = ROOT / 'data/competition/wheels'
ENVS = ROOT / 'data/task_envs'
PANEL = ROOT / 'research/analysis/validated_panel.json'
PY = subprocess.run(['uv', 'python', 'find', '3.13'], capture_output=True, text=True).stdout.strip()
PYROOT = str(Path(PY).resolve().parents[1])
SHIMS = ROOT / 'data/competition/docker'     # imp.py, telnetlib.py copied into site-packages by the Dockerfile

BASE = ['pytest', 'pluggy', 'iniconfig', 'packaging', 'pygments', 'colorama', 'typing_extensions']
PYPI_EXTRAS = {
    'fastapi': ['typing_inspection', 'h11', 'dirty_equals', 'inline_snapshot', 'trio', 'python_multipart', 'email_validator',
                'pyyaml', 'orjson', 'ujson', 'typer', 'pwdlib', 'passlib', 'pyjwt', 'pydantic_settings', 'pydantic_extra_types',
                'sqlalchemy', 'annotated_doc', 'uvicorn', 'cryptography', 'trustme', 'zstandard', 'brotli'],
    'requests': ['pytest_httpbin', 'httpbin', 'trustme', 'chardet', 'pysocks', 'h11'],
    'httpx': ['h11', 'trustme', 'uvicorn', 'chardet', 'h2', 'socksio', 'brotli', 'zstandard', 'typing_inspection', 'cryptography', 'trio'],
    'rich': [],
}
OFFICIAL = {   # packages taken from the official wheelhouse, no PyPI
    'fastapi': ['annotated_types', 'anyio', 'sniffio', 'idna', 'certifi', 'httpx', 'httpcore', 'jinja2', 'markupsafe', 'itsdangerous',
                'sqlmodel', 'pydantic_core', 'typing_extensions'],
    'requests': ['urllib3', 'certifi', 'charset_normalizer', 'idna', 'flask', 'werkzeug', 'jinja2', 'markupsafe', 'itsdangerous', 'click'],
    'httpx': ['httpcore', 'anyio', 'sniffio', 'certifi', 'idna'],
    'rich': ['markdown_it_py', 'mdurl'],
}


def wheel_versions(name):
    out = []
    for w in WHEELS.glob('*.whl'):
        n, v = w.name.split('-')[:2]
        if re.sub(r'[-_.]+', '-', n).lower() == name:
            out.append(Version(v))
    return sorted(set(out))


def pyproject_at(task):
    r = subprocess.run(['git', '-C', str(c.REPOS / c.repo_short(task)), 'show', f"{task['base_commit']}:pyproject.toml"],
                       capture_output=True, text=True)
    return r.stdout


def recipe(task):
    repo = c.repo_short(task)
    rc = {'repo': repo, 'python': '3.13', 'pins': {}}
    if repo == 'fastapi':
        pp = pyproject_at(task)
        m = re.search(r'"starlette\s*([^"]*)"', pp)
        spec = SpecifierSet(m.group(1).replace(' ', '')) if m and m.group(1).strip() else SpecifierSet('')
        ok = [v for v in wheel_versions('starlette') if v in spec]
        rc['starlette_spec'] = str(spec)
        rc['pins']['starlette'] = str(ok[-1]) if ok else None
        pm = re.search(r'"pydantic\s*([^"]*)"', pp)
        pspec = SpecifierSet(pm.group(1).replace(' ', '')) if pm and pm.group(1).strip() else SpecifierSet('')
        rc['pydantic_spec'] = str(pspec)
        rc['pins']['pydantic'] = '2.13.4' if Version('2.13.4') in pspec else '1.10.15'
    return rc


def key(rc):
    return rc['repo'] + '_' + hashlib.sha1(json.dumps(rc['pins'], sort_keys=True).encode()).hexdigest()[:8]


def build_env(rc):
    d = ENVS / key(rc)
    if (d / 'ok').exists():
        return d / 'venv'
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    env = d / 'venv'
    subprocess.run(['uv', 'venv', '--python', PY, '--seed', str(env)], check=True, capture_output=True)
    py = str(env / 'bin/python')
    repo = rc['repo']
    names = set(BASE + OFFICIAL.get(repo, [])) - set(rc['pins'])
    avail = {re.sub(r'[-_.]+', '-', w.name.split('-')[0]).lower() for w in WHEELS.glob('*.whl')}
    names = sorted(n for n in names if re.sub(r'[-_.]+', '-', n).lower() in avail)
    # setup.py semantics: highest official wheel per dist (cp313 wheels preferred by the resolver); transitive deps missing
    # from the wheelhouse (typing-inspection, ...) come from PyPI
    reqs = [f'{n}=={wheel_versions(re.sub(r"[-_.]+", "-", n).lower())[-1]}' for n in names] + [f'{k}=={v}' for k, v in rc['pins'].items() if v]
    r = subprocess.run(['uv', 'pip', 'install', '--python', py, '--find-links', str(WHEELS), *reqs],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError('official install failed ' + r.stderr[-800:])
    freeze = subprocess.run(['uv', 'pip', 'freeze', '--python', py], capture_output=True, text=True).stdout
    (d / 'constraints.txt').write_text(freeze)
    ex = PYPI_EXTRAS.get(repo, [])
    if ex:
        r = subprocess.run(['uv', 'pip', 'install', '--python', py, '-c', str(d / 'constraints.txt'), *ex], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError('pypi extras failed ' + r.stderr[-800:])
    sp = subprocess.run([py, '-c', 'import site;print(site.getsitepackages()[0])'], capture_output=True, text=True).stdout.strip()
    for s in ('imp.py', 'telnetlib.py'):
        shutil.copy(SHIMS / s, sp)
    (d / 'freeze.txt').write_text(subprocess.run(['uv', 'pip', 'freeze', '--python', py], capture_output=True, text=True).stdout)
    (d / 'recipe.json').write_text(json.dumps({**rc, 'pypi_extras': ex}, indent=1))
    (d / 'ok').write_text('1')
    return env


def run_pytest(workdir, env, targets, timeout=400):
    """Same as teacher.common.run_pytest but: python 3.13 root readable, no proxy env, 6GB address-space cap (hang guard)."""
    ws = str(workdir); tmp = ws + '.tmp'; os.makedirs(tmp, exist_ok=True)
    junit = Path(tmp) / 'junit.xml'; junit.unlink(missing_ok=True)
    penv = {'PATH': f'{env}/bin:/usr/bin:/bin', 'VIRTUAL_ENV': str(env), 'PYTHONPATH': f'{ws}/src:{ws}',
            'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONSAFEPATH': '1', 'PYTHONNOUSERSITE': '1', 'HOME': tmp, 'TMPDIR': tmp, 'LANG': 'C.UTF-8'}
    cmd = [sys.executable, str(c.SANDBOX), '--rw', ws, '--rw', tmp, '--rw', '/dev', '--net-ok',
           '--ro', '/usr', '--ro', '/lib', '--ro', '/lib64', '--ro', '/bin', '--ro', '/etc', '--ro', '/proc',
           '--ro', str(env), '--ro', PYROOT, '--', str(env / 'bin/python'), '-s', '-m', 'pytest', *targets,
           f'--junitxml={junit}', '-p', 'no:anyio', '-p', 'no:cacheprovider', '-o', 'timeout=0',
           '-o', 'python_classes=Test* *Test', '-q', '--no-header', '-rfE']
    lim = lambda: resource.setrlimit(resource.RLIMIT_AS, (6 << 30, 6 << 30))  # noqa: E731
    try:
        r = subprocess.run(cmd, cwd=ws, env=penv, capture_output=True, text=True, timeout=timeout, errors='replace',
                           stdin=subprocess.DEVNULL, start_new_session=True, preexec_fn=lim)
        return r.returncode, (r.stdout + r.stderr)[-3000:], c.parse_junit(junit)
    except subprocess.TimeoutExpired:
        return -9, 'timeout', {}


def verify(task, patch, scratch, env):
    wd = c.make_workdir(task, scratch)
    ok, how = c.apply_patch(wd, patch, 'agent')
    if not ok:
        return {'exit_code': None, 'output': how, 'results': {}}
    tfs = c.test_files(task['test_patch'])
    for tf in tfs:
        c.sh(['git', 'checkout', 'HEAD', '--', tf], cwd=wd)
    ok2, how2 = c.apply_patch(wd, task['test_patch'], 'test')
    if not ok2:
        return {'exit_code': None, 'output': how2, 'results': {}}
    code, out, res = run_pytest(wd, env, tfs)
    shutil.rmtree(wd, ignore_errors=True); shutil.rmtree(str(wd) + '.tmp', ignore_errors=True)
    return {'exit_code': code, 'output': out, 'results': res}


def classify(out):
    if re.search(r'ModuleNotFoundError: No module named \'?([\w.]+)', out):
        return 'missing_module:' + re.search(r"No module named '?([\w.]+)", out).group(1)
    if 'on_startup' in out: return 'starlette_version'
    if 'async def functions are not natively supported' in out: return 'async_tests_need_anyio_plugin(disabled by harness)'
    if out == 'timeout': return 'timeout'
    return 'other'


def screen(task, runs=2):
    iid = task['instance_id']; rc = recipe(task)
    res = {'instance_id': iid, 'recipe_key': None, 'recipe': rc}
    try:
        env = build_env(rc); res['recipe_key'] = key(rc)
        gold, empty = [], []
        for n in range(runs):
            g = verify(task, task['patch'], c.WORK / 'v2' / f'{iid}.g{n}', env)
            e = verify(task, '', c.WORK / 'v2' / f'{iid}.e{n}', env)
            gold.append(g); empty.append(e)
        f2p = c.f2p_from_controls(gold[0], empty[0])
        gx = [g['exit_code'] for g in gold]; ex = [e['exit_code'] for e in empty]
        res.update(gold_exits=gx, empty_exits=ex, f2p=f2p, gold_tail=gold[0]['output'][-1200:], empty_tail=empty[0]['output'][-600:],
                   cause=classify(gold[0]['output']) if any(gx) else None)
        res['valid'] = all(x == 0 for x in gx) and all(x == 1 for x in ex) and bool(f2p)
        res['empty_hang'] = all(x in (-9, -15) for x in ex) and all(x == 0 for x in gx)
    except Exception as x:  # noqa: BLE001
        res.update(valid=False, error=repr(x)[:500])
    print(iid, res.get('valid'), res.get('gold_exits'), res.get('empty_exits'), res.get('cause'), res.get('error', ''), flush=True)
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['diagnose', 'validate'])
    ap.add_argument('--jobs', type=int, default=10)
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--out', default='research/analysis/v2_screen.json')
    a = ap.parse_args()
    tasks = {json.loads(l)['instance_id']: json.loads(l) for l in open(c.COMP_TASKS)}
    ids = a.only or list(json.load(open(PANEL))['excluded'])
    if a.cmd == 'diagnose':
        for i in ids: print(i, key(recipe(tasks[i])), recipe(tasks[i])['pins'])
    else:
        ENVS.mkdir(parents=True, exist_ok=True)
        for i in ids: build_env(recipe(tasks[i]))   # serial env builds (shared by recipe)
        with ThreadPoolExecutor(a.jobs) as ex:
            out = list(ex.map(lambda i: screen(tasks[i]), ids))
        Path(a.out).write_text(json.dumps(out, indent=1))
        print('valid', sum(bool(o.get('valid')) for o in out), '/', len(out))
