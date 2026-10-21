"""Shared helpers: workdir setup from the mined repo clones, and hermetic verification."""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENVS = ROOT / 'data/teacher_envs'
REPOS = ROOT / 'data/mined/repos'
TASKS = ROOT / 'data/mined/tasks_candidates.jsonl'
# working copies live OUTSIDE the repo tree: OpenCode otherwise treats the parent git repo as the project root
WORK = Path(os.environ.get('TEACHER_WORK') or os.path.join(os.environ.get('TMPDIR', '/tmp'), 'gemma4_teacher_work'))
GIT_ENV = {'GIT_CONFIG_GLOBAL': '/dev/null', 'GIT_AUTHOR_NAME': 'harness', 'GIT_AUTHOR_EMAIL': 'h@x',
           'GIT_COMMITTER_NAME': 'harness', 'GIT_COMMITTER_EMAIL': 'h@x'}


def load_tasks():
    return {json.loads(l)['instance_id']: json.loads(l) for l in open(TASKS)}


PANEL = ROOT / 'research/analysis/validated_panel.json'
COMP_TASKS = ROOT / 'data/competition/tasks.jsonl'


def heldout_ids():
    return set(json.load(open(PANEL))['split']['heldout_eval'])


def load_dev_tasks():
    """The DEV competition tasks (snapshots/graphs/embeddings in data/competition). Held-out ids are asserted absent."""
    split = json.load(open(PANEL))['split']
    dev, ho = set(split['dev']), set(split['heldout_eval'])
    assert not dev & ho, 'dev/heldout overlap'
    out = {}
    for l in open(COMP_TASKS):
        t = json.loads(l)
        if t['instance_id'] in dev:
            t['_dev'] = True
            out[t['instance_id']] = t
    assert len(out) == len(dev) and not set(out) & ho
    return out


def graph_key(task):
    """Competition graph/embedding key if both files exist for this task, else None (no graph data)."""
    k = f"{repo_short(task)}_{task['base_commit']}"
    if (ROOT / 'data/competition/graphs' / f'{k}.json').exists() and (ROOT / 'data/competition/embeddings' / f'{k}.npz').exists() \
            and task['instance_id'] not in heldout_ids():
        return k
    return None


def task_f2p(task):
    v = task['FAIL_TO_PASS_candidates']
    return ast.literal_eval(v) if isinstance(v, str) else list(v)


def repo_short(task):
    return task['repo'].split('/')[1].lower()


def env_dir(task):
    return ENVS / repo_short(task) / 'venv'


def sh(cmd, cwd=None, timeout=300, env=None, input=None):
    e = {**os.environ, **GIT_ENV, **(env or {})}
    return subprocess.run(cmd, cwd=cwd, env=e, capture_output=True, text=True, timeout=timeout,
                          shell=isinstance(cmd, str), input=input, errors='replace')


def _sandbox_setup():
    spec = importlib.util.spec_from_file_location('sandbox_setup', ROOT / 'data/competition/sandbox/setup.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_workdir(task, dest: Path) -> Path:
    """Fresh snapshot at base_commit with zero future history, harness pytest.ini/conftest, baseline commit."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    clone = REPOS / repo_short(task)
    arc = subprocess.run(['git', '-C', str(clone), 'archive', task['base_commit']], capture_output=True)
    if arc.returncode:
        raise RuntimeError('git archive failed: ' + arc.stderr.decode()[:300])
    subprocess.run(['tar', '-x', '-C', str(dest)], input=arc.stdout, check=True)
    sh('git init -q -b main', cwd=dest)
    setup = _sandbox_setup()
    setup.setup_git_exclude(dest)
    setup.configure_workspace_pytest_ini(dest)
    setup.configure_workspace_conftest(dest)
    if task.get('bug_patch'):    # synthetic task: buggy tree = base_commit + bug_patch, baked into the baseline
        ok, how = apply_patch(dest, task['bug_patch'], 'bug')
        if not ok:
            raise RuntimeError('bug_patch failed to apply: ' + how)
    sh('git add -A && git commit -q -m baseline --allow-empty && git tag -f _swegemma_baseline', cwd=dest)
    return dest


def apply_patch(workdir: Path, patch: str, name: str) -> tuple[bool, str]:
    """Resilient apply: git apply, then 3-way, then patch -p1 (approximates the harness's 4-pass apply)."""
    if not patch.strip():
        return True, 'empty'
    pf = workdir.parent / f'{workdir.name}.{name}.patch'
    pf.write_text(patch if patch.endswith('\n') else patch + '\n')
    for cmd in (f'git apply --whitespace=nowarn {pf}', f'git apply --3way --whitespace=nowarn {pf}',
                f'git apply --ignore-whitespace --whitespace=nowarn {pf}', f'patch -p1 -f < {pf}'):
        r = sh(cmd, cwd=workdir)
        if r.returncode == 0:
            return True, cmd.split()[0] + ' ' + cmd.split()[1]
    return False, (r.stderr or r.stdout)[-400:]


SANDBOX = ROOT / 'teacher' / 'sandbox.py'


def test_files(test_patch: str):
    return sorted({l[6:].strip() for l in test_patch.splitlines()
                   if l.startswith('+++ b/') and l.strip().endswith('.py')})


def parse_junit(path: Path) -> dict[str, str]:
    import xml.etree.ElementTree as ET
    out = {}
    try:
        for tc in ET.parse(path).getroot().iter('testcase'):
            key = f"{tc.get('classname')}::{tc.get('name')}"
            st = 'passed'
            for ch in tc:
                if ch.tag in ('failure', 'error'):
                    st = 'failed'
                elif ch.tag == 'skipped' and st == 'passed':
                    st = 'skipped'
            out[key] = st
    except Exception:  # noqa: BLE001
        pass
    return out


def run_pytest(workdir: Path, env: Path, targets: list[str], timeout=900):
    """Harness-style pytest invocation, Landlock-confined to the workdir (TCP left open for local test servers)."""
    ws = str(workdir)
    tmp = ws + '.tmp'
    os.makedirs(tmp, exist_ok=True)
    junit = Path(tmp) / 'junit.xml'
    junit.unlink(missing_ok=True)
    penv = {'PATH': f'{env}/bin:/usr/bin:/bin', 'VIRTUAL_ENV': str(env), 'PYTHONPATH': f'{ws}/src:{ws}',
            'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONSAFEPATH': '1', 'PYTHONNOUSERSITE': '1',
            'HOME': tmp, 'TMPDIR': tmp, 'LANG': 'C.UTF-8',
            'HTTP_PROXY': 'http://127.0.0.1:9', 'HTTPS_PROXY': 'http://127.0.0.1:9', 'NO_PROXY': '127.0.0.1,localhost'}
    cmd = [sys.executable, str(SANDBOX), '--rw', ws, '--rw', tmp, '--rw', '/dev', '--net-ok',
           '--ro', '/usr', '--ro', '/lib', '--ro', '/lib64', '--ro', '/bin', '--ro', '/etc', '--ro', '/proc',
           '--ro', str(env), '--', str(env / 'bin/python'), '-s', '-m', 'pytest', *targets,
           f'--junitxml={junit}', '-p', 'no:anyio', '-p', 'no:cacheprovider', '-o', 'timeout=0',
           '-o', 'python_classes=Test* *Test', '-q', '--no-header', '-rfE']
    try:
        r = subprocess.run(cmd, cwd=ws, env=penv, capture_output=True, text=True, timeout=timeout, errors='replace',
                           stdin=subprocess.DEVNULL, start_new_session=True)
        return r.returncode, (r.stdout + r.stderr)[-3000:], parse_junit(junit)
    except subprocess.TimeoutExpired:
        return -9, 'timeout', {}


def _ids(task, key):
    v = task.get(key) or []
    return ast.literal_eval(v) if isinstance(v, str) else list(v)


def junit_id(nid: str) -> str:
    f, *rest = nid.split('::')
    return f"{f[:-3].replace('/', '.')}{''.join('.' + r for r in rest[:-1])}::{rest[-1]}" if rest else nid


def synth_f2p(task) -> list[str]:
    return [junit_id(i) for i in _ids(task, 'FAIL_TO_PASS')]


def verify_patch(task, agent_patch: str, scratch: Path):
    """Phase-2 style verification in a fresh copy: apply agent patch, restore test files, apply test_patch, run the
    test files touched by test_patch. Returns per-test junit statuses."""
    wd = make_workdir(task, scratch)
    ok, how = apply_patch(wd, agent_patch, 'agent')
    if not ok:
        return {'applied': False, 'apply_error': how, 'exit_code': None, 'output': '', 'results': {}}
    if task.get('bug_patch'):    # synthetic: no test_patch; run the task's own F2P + P2P node ids
        f2p, p2p = _ids(task, 'FAIL_TO_PASS'), _ids(task, 'PASS_TO_PASS')
        code, out, res = run_pytest(wd, env_dir(task), f2p + p2p)
        norm = {}
        for i in f2p + p2p:     # junit classnames drop the package prefix when tests/ has no __init__.py: match by suffix
            jid = junit_id(i)
            norm[jid] = next((st for k, st in res.items() if k == jid or jid.endswith('.' + k) or k.endswith('.' + jid)), None)
        res = {**res, **{k: v for k, v in norm.items() if v is not None}}
        return {'applied': True, 'test_patch_applied': True, 'exit_code': code, 'output': out, 'results': res,
                'p2p': [junit_id(i) for i in p2p]}
    tfs = test_files(task['test_patch'])
    for tf in tfs:  # harness: reset target test files before applying test_patch
        sh(['git', 'checkout', 'HEAD', '--', tf], cwd=wd)
    ok2, how2 = apply_patch(wd, task['test_patch'], 'test')
    if not ok2:
        return {'applied': True, 'test_patch_applied': False, 'apply_error': how2, 'exit_code': None,
                'output': '', 'results': {}}
    code, out, res = run_pytest(wd, env_dir(task), tfs)
    return {'applied': True, 'test_patch_applied': True, 'exit_code': code, 'output': out, 'results': res}


def f2p_from_controls(gold: dict, empty: dict) -> list[str]:
    """Tests that fail (or are missing) without the patch and pass with it."""
    return sorted(k for k, v in gold.get('results', {}).items()
                  if v == 'passed' and empty.get('results', {}).get(k) != 'passed')
