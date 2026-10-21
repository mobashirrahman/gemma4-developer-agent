#!/usr/bin/env python3
"""Harness-equivalent tools as a dependency-free MCP stdio server.

Mirrors the swegemma 0.2.11 tool surface (names, argument schemas, JSON output
formats, read_file caps, edit_file 3-tier matching, submit_patch) on a per-task
working copy. `run_command` runs under Landlock (teacher/sandbox.py; bwrap cannot make a netns
here): only the task workdir is writable, no TCP, per-call timeout. Graph tools read the competition graph/embedding
files when they exist for the task (mined tasks have none and get an error
response, the way the harness reports a missing graph).

Usage (normally launched by OpenCode via teacher/run_task.py):
  mcp_tools.py --workdir W [--venv V] [--task-key repo_commit] [--state S]
               [--max-tool-calls 40] [--max-minutes 20] [--cmd-timeout 300]
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import types
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WHEELHOUSE = REPO / 'data' / 'wheelhouse'
MAX_STDOUT = 5000
MAX_FILE_LINES = 150
MAX_FILE_CHARS = 10000

# OpenCode's own project files live in the workdir (git-excluded files are ignored by OpenCode's config loader)
DIFF_EXCLUDE = ['.', ':(exclude)opencode.json', ':(exclude)AGENTS.md', ':(exclude).opencode']
PROTECTED_NAMES = {
    'conftest.py', 'pytest.ini', 'pyproject.toml', 'tox.ini', 'setup.cfg',
    '.pytest.ini', 'sitecustomize.py', 'usercustomize.py', '_swegemma_stubs.py',
}


# ----------------------------------------------------------------- responses
def ok(**kw) -> str:
    d = {'status': 'ok'}
    d.update(kw)
    return json.dumps(d, ensure_ascii=False)


def err(error_type: str, error_message: str, details: dict | None = None) -> str:
    d = {'status': 'error', 'error_type': error_type, 'error_message': error_message}
    if details is not None:
        d['details'] = details
    return json.dumps(d, ensure_ascii=False)


def _load_core_editing():
    """Load adk_eval_core's editing engine straight from the competition wheel.

    The package __init__ pulls in pydantic/google-adk, so stub the package and
    exec just errors.py and editing/edit.py (both stdlib-only).
    """
    if 'adk_eval_core.editing.edit' in sys.modules:
        return sys.modules['adk_eval_core.editing.edit']
    wheel = next(WHEELHOUSE.glob('adk_eval_core-*.whl'))
    pkg = types.ModuleType('adk_eval_core')
    pkg.__path__ = []
    sys.modules['adk_eval_core'] = pkg
    with zipfile.ZipFile(wheel) as z:
        for name, path in (('adk_eval_core.errors', 'adk_eval_core/errors.py'),
                           ('adk_eval_core.editing.edit', 'adk_eval_core/editing/edit.py')):
            mod = types.ModuleType(name)
            mod.__file__ = path
            sys.modules[name] = mod
            exec(compile(z.read(path).decode(), path, 'exec'), mod.__dict__)
    return sys.modules['adk_eval_core.editing.edit']


def apply_replacement(content, old, new, filepath, allow_multiple):
    """swegemma.edit.apply_replacement semantics."""
    core = _load_core_editing()
    if not old:
        raise ValueError('old_string cannot be empty.')
    res = core.apply_replacement(content, old, new, allow_multiple=allow_multiple)
    if res.error_message:
        if res.occurrences > 1:
            if res.strategy == 'flexible':
                raise ValueError(
                    f'Target string flexibly matches {res.occurrences} locations in {filepath}. '
                    'Please provide more surrounding context.')
            raise ValueError(
                f'Target string occurs {res.occurrences} times in {filepath}. '
                'Please provide more surrounding context.')
        raise ValueError(res.error_message)
    diff = core.make_diff(content, res.new_content, filepath)
    return res.new_content, diff, res.occurrences, res.strategy


# --------------------------------------------------------------------- state
class Ctx:
    def __init__(self, a):
        self.workdir = Path(a.workdir).resolve()
        self.venv = Path(a.venv).resolve() if a.venv else None
        self.tmpdir = self.workdir.parent / (self.workdir.name + '.tmp')
        self.tmpdir.mkdir(exist_ok=True)
        self.shims = None
        self.task_key = a.task_key
        self.graph_dir = Path(a.graph_dir)
        self.emb_dir = Path(a.embeddings_dir)
        self.max_calls = a.max_tool_calls
        self.max_minutes = a.max_minutes
        self.cmd_timeout = a.cmd_timeout
        self.mask_pytest = a.mask_pytest
        self.state_path = Path(a.state) if a.state else None
        self.start = time.time()
        self.calls = 0
        self.patch = None
        self.lock = threading.RLock()
        self.log: list[dict] = []
        self.protected_extra = [p for p in (a.protect or [])]
        self._graph = None

    @property
    def elapsed(self):
        return time.time() - self.start

    @property
    def remaining(self):
        return None if self.max_minutes is None else self.max_minutes * 60 - self.elapsed

    def save(self):
        if not self.state_path:
            return
        tmp = self.state_path.with_suffix('.tmp')
        tmp.write_text(json.dumps({
            'tool_calls_used': self.calls, 'max_tool_calls': self.max_calls,
            'elapsed_seconds': round(self.elapsed, 1),
            'patch_submitted': self.patch is not None,
            'patch': self.patch, 'log': self.log}))
        tmp.replace(self.state_path)

    def check_budget(self, count: bool) -> str | None:
        if count and self.max_calls is not None and self.calls >= self.max_calls:
            return err('BudgetExceeded', f'Tool call budget exhausted ({self.max_calls} calls)')
        if self.max_minutes is not None and self.elapsed / 60.0 > self.max_minutes:
            return err('TimeoutExceeded', f'Session time budget exhausted ({self.max_minutes} minutes)')
        if count:
            self.calls += 1
        return None


def gated(count=True):
    def deco(fn):
        def wrapper(ctx: Ctx, **kw):
            with ctx.lock:
                e = ctx.check_budget(count)
                res = e if e else fn(ctx, **kw)
                if count and ctx.max_calls and ctx.max_calls >= 20:
                    remaining = max(0, ctx.max_calls - ctx.calls)
                    if remaining <= 10:
                        try:
                            p = json.loads(res)
                            if isinstance(p, dict) and 'budget_warning' not in p:
                                p['budget_warning'] = (
                                    f'Only {remaining} tool call(s) remaining ({ctx.calls}/{ctx.max_calls} used). '
                                    'Finalize your edits and call submit_patch soon.')
                                res = json.dumps(p, ensure_ascii=False)
                        except Exception:
                            pass
                ctx.log.append({'t': round(ctx.elapsed, 1), 'tool': fn.__name__,
                                'status': (json.loads(res).get('status') if res.startswith('{') else None)})
                ctx.save()
                return res
        wrapper.__name__ = fn.__name__
        return wrapper
    return deco


# ------------------------------------------------------------------- helpers
def resolve_path(ctx: Ctx, filepath: str, allow_root=False) -> Path:
    root = ctx.workdir
    n = filepath
    if n == '/workspace':
        n = ''
    elif n.startswith('/workspace/'):
        n = n[len('/workspace/'):]
    elif n == str(root):
        n = ''
    elif n.startswith(str(root) + '/'):
        n = n[len(str(root)) + 1:]
    if n.startswith('/'):
        raise ValueError(f"Path traversal detected: '{filepath}' escapes workspace root.")
    resolved = (root / n).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Path traversal detected: '{filepath}' escapes workspace root.")
    if not allow_root and resolved == root:
        raise ValueError(f"Invalid file path '{filepath}': refers to workspace root directory, not a file.")
    return resolved


def coerce_int(val, name, default=None):
    if val is None:
        return default
    if isinstance(val, bool):
        raise TypeError(f'{name} must be an integer, got boolean {val}')
    if isinstance(val, (int, float)):
        return int(val)
    if isinstance(val, str):
        s = val.strip()
        if not s or s.lower() in ('none', 'null', 'nil'):
            return default
        try:
            return int(s)
        except ValueError:
            try:
                f = float(s)
                if f.is_integer():
                    return int(f)
            except ValueError:
                pass
            raise ValueError(f'Invalid integer for {name}: {val!r}') from None
    raise ValueError(f'Invalid integer for {name}: {val!r}')


PYTEST_MSG = ('pytest is disabled in this environment to prevent slow full-repo test runs and '
              'pre-existing environment failures. Please verify your implementation directly '
              'using python3 -c or targeted test assertions.')
UNITTEST_MSG = ('unittest test discovery is disabled in this environment to prevent full-repo '
                'test discovery loops and pre-existing test breakages. Please verify your '
                'implementation by running targeted test files or methods directly '
                '(e.g. python3 path/to/test.py).')
SANDBOX = Path(__file__).resolve().parent / 'sandbox.py'


def make_shims(ctx: Ctx) -> Path:
    """PATH wrappers that mimic the Docker agent sandbox masking pytest / unittest discovery."""
    d = ctx.workdir.parent / (ctx.workdir.name + '.shims')
    d.mkdir(exist_ok=True)
    real = str(ctx.venv / 'bin' / 'python') if ctx.venv else '/usr/bin/python3'
    for b in ('pytest', 'py.test'):
        (d / b).write_text(f'#!/bin/sh\necho "{PYTEST_MSG}" >&2\nexit 1\n')
    py = ('#!/bin/bash\n'
          'args=("$@")\n'
          'for i in "${!args[@]}"; do\n'
          '  if [ "${args[$i]}" = "-m" ]; then\n'
          '    m="${args[$((i+1))]}"; n="${args[$((i+2))]}"\n'
          f'    if [ "$m" = "pytest" ]; then echo "{PYTEST_MSG}" >&2; exit 1; fi\n'
          f'    if [ "$m" = "unittest" ] && {{ [ -z "$n" ] || [ "$n" = "discover" ]; }}; then echo "{UNITTEST_MSG}" >&2; exit 1; fi\n'
          '    break\n'
          '  fi\n'
          'done\n'
          f'exec {real} "$@"\n')
    for b in ('python', 'python3', 'python3.12'):
        (d / b).write_text(py)
    for f in d.iterdir():
        f.chmod(0o755)
    return d


def sandbox_argv(ctx: Ctx, command: str) -> tuple[list[str], dict]:
    """Landlock-confined bash. /workspace and /tmp in the command map to the task dirs."""
    ws, tmp = str(ctx.workdir), str(ctx.tmpdir)
    # one pass: the task dirs themselves may live under /tmp, so a second /tmp rewrite would corrupt them
    # (OpenCode also shows the teacher the real task path; real paths are kept as-is, i.e. aliases of /workspace)
    pat = re.compile(f'({re.escape(tmp)}|{re.escape(ws)})' + r'|(?<![\w.-])/(workspace|tmp)(?![\w.-])')
    command = pat.sub(lambda m: m.group(1) or (ws if m.group(2) == 'workspace' else tmp), command)
    path = '/usr/local/bin:/usr/bin:/bin'
    if ctx.venv:
        path = f'{ctx.venv}/bin:' + path
    if ctx.mask_pytest:
        ctx.shims = make_shims(ctx)
        path = f'{ctx.shims}:' + path
    env = {
        'PATH': path, 'HOME': tmp, 'TMPDIR': tmp, 'LANG': 'C.UTF-8', 'PYTHONPATH': f'{ws}/src:{ws}',
        'PYTHONDONTWRITEBYTECODE': '1', 'GIT_TERMINAL_PROMPT': '0',
        'GIT_CONFIG_COUNT': '1', 'GIT_CONFIG_KEY_0': 'safe.directory', 'GIT_CONFIG_VALUE_0': '*',
        'GIT_AUTHOR_NAME': 'agent', 'GIT_AUTHOR_EMAIL': 'agent@localhost',
        'GIT_COMMITTER_NAME': 'agent', 'GIT_COMMITTER_EMAIL': 'agent@localhost',
        'VIRTUAL_ENV': str(ctx.venv or ''),
    }
    ro = ['/usr', '/lib', '/lib64', '/bin', '/sbin', '/etc', '/proc', '/sys/devices/system/cpu',
          str(ctx.shims or '/nonexistent')]
    if ctx.venv:
        ro.append(str(ctx.venv))
    argv = [sys.executable, str(SANDBOX), '--rw', ws, '--rw', tmp, '--rw', '/dev']
    for r in ro:
        argv += ['--ro', r]
    argv += ['--', '/bin/bash', '-c', command]
    return argv, env


def run_sandboxed(argv, env, timeout, cwd):
    p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors='replace',
                         start_new_session=True, env=env, cwd=cwd, stdin=subprocess.DEVNULL)
    try:
        out, e = p.communicate(timeout=timeout)
        return p.returncode, out, e, False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except Exception:
            p.kill()
        out, e = p.communicate()
        return -9, out or '', e or '', True


def host_git(ctx: Ctx, *args, timeout=60):
    env = dict(os.environ, GIT_TERMINAL_PROMPT='0')
    r = subprocess.run(['git', '-c', 'safe.directory=*', *args], cwd=ctx.workdir, capture_output=True,
                       text=True, errors='replace', timeout=timeout, env=env)
    return r.returncode, r.stdout, r.stderr


# --------------------------------------------------------------------- tools
@gated()
def run_command(ctx: Ctx, command: str) -> str:
    t = ctx.cmd_timeout
    rem = ctx.remaining
    if rem is not None:
        eff_rem = max(5, int(rem))
        t = min(t, eff_rem) if t is not None else eff_rem
    argv, env = sandbox_argv(ctx, command)
    code, out, e, timed_out = run_sandboxed(argv, env, t, str(ctx.workdir))
    if timed_out:
        return err('TimeoutExceeded', f'Command timed out after {t} seconds')
    hide = re.compile(r'^.*(opencode\.json|AGENTS\.md|\.opencode\b).*\n?', re.M)  # teacher-only files, absent in the real harness
    back = lambda x: hide.sub('', x.replace(str(ctx.tmpdir), '/tmp').replace(str(ctx.workdir), '/workspace'))  # noqa: E731
    out, e = back(out)[:MAX_STDOUT], back(e)[:MAX_STDOUT]
    if code != 0:
        return err('CommandError', e if e else out, {'stdout': out, 'stderr': e, 'exit_code': code})
    return ok(stdout=out, stderr=e, exit_code=0)


def _strip_protected(diff: str, extra) -> str:
    def prot(p):
        if p in extra:
            return True
        pp = Path(p)
        n = pp.name
        if n in PROTECTED_NAMES or n.endswith('.pth'):
            return True
        if (n.startswith('test_') and n.endswith('.py')) or n.endswith('_test.py'):
            return True
        parts = {x.lower() for x in pp.parts[:-1]}
        return bool({'tests', 'test', 'testing'} & parts and n.endswith('.py'))
    secs = re.split(r'(?m)^(?=diff --git )', diff)
    keep = []
    for s in secs:
        m = re.match(r'diff --git a/(.*?) b/(.*)', s)
        if m and (prot(m.group(1)) or prot(m.group(2))):
            continue
        keep.append(s)
    return ''.join(keep)


@gated(count=False)
def submit_patch(ctx: Ctx) -> str:
    host_git(ctx, 'add', '-N', '.')
    code, diff, e = host_git(ctx, 'diff', '--binary', '_swegemma_baseline', '--', *DIFF_EXCLUDE)
    if code != 0:
        code, diff, e = host_git(ctx, 'diff', '--binary', 'HEAD', '--', *DIFF_EXCLUDE)
    if code != 0:
        return err('GitDiffError', f'git diff failed with exit code {code}: {e}')
    if diff.strip():
        diff = _strip_protected(diff, ctx.protected_extra)
    ctx.patch = diff
    return ok(patch_size=len(diff), files_changed=diff.count('diff --git'))


@gated(count=False)
def get_status(ctx: Ctx) -> str:
    d = {'status': 'ok', 'tool_calls_used': ctx.calls, 'patch_submitted': ctx.patch is not None,
         'patch_size': len(ctx.patch) if ctx.patch else 0}
    if ctx.max_calls is not None:
        d['tool_calls_remaining'] = max(0, ctx.max_calls - ctx.calls)
        d['max_tool_calls'] = ctx.max_calls
    if ctx.max_minutes is not None:
        d['time_seconds_remaining'] = ctx.remaining
        d['max_time_minutes'] = float(ctx.max_minutes)
        d['agent_elapsed_seconds'] = ctx.elapsed
    d['command_timeout_seconds'] = ctx.cmd_timeout
    return json.dumps(d, ensure_ascii=False)


@gated()
def read_file(ctx: Ctx, filepath: str, start_line=None, end_line=None) -> str:
    try:
        cs, ce = coerce_int(start_line, 'start_line'), coerce_int(end_line, 'end_line')
        p = resolve_path(ctx, filepath)
        if not p.exists():
            raise FileNotFoundError(f"File '{filepath}' not found in workspace.")
        if p.is_dir():
            raise IsADirectoryError(f"'{filepath}' is a directory.")
        lines = p.read_text(encoding='utf-8', errors='replace').splitlines()
        total = len(lines)
        if total == 0:
            return ok(filepath=filepath, content='', start_line=1, end_line=0, total_lines=0,
                      is_truncated=False)
        start = max(cs if cs is not None else 1, 1)
        end = min(ce if ce is not None else total, total)
        if start > end:
            return err('ValueError', f'start_line ({start}) cannot be greater than end_line ({end})', {})
        trunc = False
        if (end - start + 1) > MAX_FILE_LINES:
            end = start + MAX_FILE_LINES - 1
            trunc = True
        snippet = '\n'.join(lines[start - 1:end])
        if len(snippet) > MAX_FILE_CHARS:
            snippet = snippet[:MAX_FILE_CHARS]
            trunc = True
        return ok(filepath=filepath, content=snippet, start_line=start, end_line=end,
                  total_lines=total, is_truncated=trunc)
    except Exception as e:
        return err('FileReadError', str(e))


@gated()
def write_file(ctx: Ctx, filepath: str, content: str) -> str:
    try:
        p = resolve_path(ctx, filepath)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding='utf-8')
        return ok(filepath=filepath, size=len(content))
    except Exception as e:
        return err('FileWriteError', str(e))


@gated()
def edit_file(ctx: Ctx, filepath: str, old_string: str, new_string: str, allow_multiple=False) -> str:
    try:
        p = resolve_path(ctx, filepath)
        if not p.exists():
            raise FileNotFoundError(f"File '{filepath}' not found in workspace.")
        with open(p, encoding='utf-8', errors='replace', newline='') as f:
            content = f.read()
        if len(content) == 0:
            raise ValueError(f"File '{filepath}' is empty. Use write_file to populate an empty or newly created file.")
        am = (allow_multiple.strip().lower() in ('true', '1', 'yes')
              if isinstance(allow_multiple, str) else bool(allow_multiple))
        new_content, diff, occ, strat = apply_replacement(content, old_string, new_string, filepath, am)
        with open(p, 'w', encoding='utf-8', newline='') as f:
            f.write(new_content)
        trunc = len(diff) > MAX_STDOUT
        return ok(filepath=filepath, occurrences=occ, strategy=strat, diff=diff[:MAX_STDOUT],
                  is_truncated=trunc)
    except Exception as e:
        return err('FileEditError', str(e))


# ---------------------------------------------------------------- graph tools
def _graph(ctx: Ctx):
    if ctx._graph is not None:
        return ctx._graph
    if not ctx.task_key:
        raise FileNotFoundError('No repository graph is available for this task.')
    gp, ep = ctx.graph_dir / f'{ctx.task_key}.json', ctx.emb_dir / f'{ctx.task_key}.npz'
    if not gp.exists():
        raise FileNotFoundError(f'No graph found for {ctx.task_key}.')
    g = json.loads(gp.read_text())
    nodes = {n['name']: n for n in g['nodes']}
    emb = {}
    if ep.exists():
        import numpy as np
        z = np.load(ep, allow_pickle=True)
        emb = {k: z[k].astype('float32') for k in z.files}
    ctx._graph = (nodes, g['edges'], emb)
    return ctx._graph


def resolve_node_name(q: str, names: list[str]) -> str | None:
    """Same precedence as swegemma.graph.graph_utils.resolve_node_name."""
    q = q.strip()
    if not q:
        return None
    q = q.split(';', 1)[1] if ';' in q else q
    s = set(names)
    if q in s:
        return q
    key = lambda x: (len(x.split('.')), len(x), x)  # noqa: E731
    c = [n for n in names if n.endswith('.' + q) or n.endswith(';' + q) or n.endswith('/' + q)]
    if c:
        return min(c, key=key)
    lq = q.lower()
    c = [n for n in names if n.lower() == lq]
    if c:
        return min(c, key=key)
    c = [n for n in names if n.lower().endswith('.' + lq) or n.lower().endswith('/' + lq)]
    if c:
        return min(c, key=key)
    if not any(ch.isspace() for ch in q):
        c = [n for n in names if q in n or lq in n.lower()]
        if c:
            return min(c, key=key)
    return None


def _trunc_list(items, max_chars):
    kept, used, trunc = [], 0, False
    for i, s in enumerate(items):
        if i > 0 and used + len(s) > max_chars:
            trunc = True
            break
        if i == 0 and len(s) > max_chars:
            kept.append(s[:max_chars])
            trunc = True
            break
        kept.append(s)
        used += len(s)
    return kept, trunc


@gated()
def get_code_neighbors(ctx: Ctx, node: str, edge_type=None, max_neighbors=50) -> str:
    try:
        nodes, edges, _ = _graph(ctx)
        mx = coerce_int(max_neighbors, 'max_neighbors', 50)
        et = edge_type.strip().lower() if isinstance(edge_type, str) else None
        if et in ('', 'none', 'null', 'nil'):
            et = None
        r = resolve_node_name(node, list(nodes))
        if r is None:
            return err('GraphLookupError', f"Node '{node}' not found in graph.")
        out, seen = [], set()
        for e in edges:
            if et and str(e.get('type', '')).lower() != et:
                continue
            for a, b in ((e['source'], e['target']), (e['target'], e['source'])):
                if a == r and b not in seen:
                    seen.add(b)
                    out.append(b)
        out = out[:mx]
        kept, trunc = _trunc_list(out, MAX_STDOUT)
        return ok(node=node, neighbors=kept, count=len(kept), is_truncated=trunc)
    except Exception as e:
        return err('GraphLookupError', str(e))


@gated()
def search_similar_code(ctx: Ctx, query: str, k=10) -> str:
    try:
        import numpy as np
        nodes, _, emb = _graph(ctx)
        kk = coerce_int(k, 'k', 10)
        names = [n for n in nodes if n in emb]
        r = resolve_node_name(query, names)
        if r is None:
            # lexical fallback on node name tokens
            toks = set(re.findall(r'\w+', query.lower()))
            scored = sorted(((len(toks & set(re.findall(r'\w+', n.lower()))), n) for n in nodes), reverse=True)
            res = [(n, 0.0) for s, n in scored[:kk] if s > 0]
        else:
            M = np.stack([emb[n] for n in names])
            v = emb[r]
            sims = (M @ v) / (np.linalg.norm(M, axis=1) * np.linalg.norm(v) + 1e-9)
            order = [i for i in np.argsort(-sims) if names[i] != r][:kk]
            res = [(names[i], float(sims[i])) for i in order]
        codes = [str(nodes[n].get('text') or '') for n, _ in res]
        lens = [len(c) for c in codes]
        trunc = sum(lens) > MAX_STDOUT
        budgets = _allocate(lens, MAX_STDOUT) if trunc else lens
        out = [{'node_name': n, 'code': codes[i][:budgets[i]], 'similarity': round(s, 4)}
               for i, (n, s) in enumerate(res)]
        return ok(query=query, results=out, count=len(out), is_truncated=trunc)
    except Exception as e:
        return err('SimilaritySearchError', str(e))


def _allocate(lengths, max_chars):
    rem, un, b = max_chars, list(range(len(lengths))), [0] * len(lengths)
    while un:
        share = rem // len(un)
        fit = [i for i in un if lengths[i] <= share]
        if fit:
            for i in fit:
                b[i] = lengths[i]
                rem -= lengths[i]
            un = [i for i in un if i not in set(fit)]
        else:
            extra = rem % len(un)
            for j, i in enumerate(un):
                b[i] = share + (1 if j < extra else 0)
            break
    return b


@gated()
def get_code_subgraph(ctx: Ctx, nodes) -> str:
    try:
        allnodes, edges, _ = _graph(ctx)
        if isinstance(nodes, str):
            s = nodes.strip()
            try:
                nodes = [str(x) for x in json.loads(s)] if s.startswith('[') else None
            except Exception:
                nodes = None
            if nodes is None:
                nodes = [p.strip().strip('"\'') for p in s.strip('[]').split(',') if p.strip().strip('"\'')]
        res = []
        for n in nodes:
            r = resolve_node_name(str(n), list(allnodes))
            if r and r not in res:
                res.append(r)
        rs = set(res)
        el = [{'from': e['source'], 'to': e['target'], 'type': e.get('type') or 'connected'}
              for e in edges if e['source'] in rs and e['target'] in rs]
        nc, ec = len(res), len(el)
        nb = MAX_STDOUT // 2 if el else MAX_STDOUT
        kept, trunc = _trunc_list(res, nb)
        used = sum(len(x) for x in kept)
        eb, ke, ue = max(0, MAX_STDOUT - used), [], 0
        for e in el:
            n = len(e['from']) + len(e['to']) + len(str(e['type']))
            if ue + n > eb:
                trunc = True
                break
            ke.append(e)
            ue += n
        return ok(nodes=kept, edges=ke, node_count=nc, edge_count=ec, is_truncated=trunc)
    except Exception as e:
        return err('SubgraphExtractionError', str(e))


# ------------------------------------------------------------------ MCP layer
S = lambda d, **kw: {'type': 'object', 'properties': d, 'required': kw.get('req', [])}  # noqa: E731

TOOLS = {
    'run_command': (run_command, 'Execute a shell command inside the repository sandbox.\n\nYou can run any shell command (Python scripts, tests, git commands, etc.).\nThe command runs in the repository workspace. No network access.',
                    S({'command': {'type': 'string', 'description': 'Shell command to execute (e.g., "pytest tests/", "python3 script.py").'}}, req=['command'])),
    'submit_patch': (submit_patch, 'Capture the current working tree modifications as the agent\'s submission.\n\nThis generates a unified git diff against the baseline commit. The agent can submit multiple times; only the final submission is evaluated.',
                     S({})),
    'get_status': (get_status, 'Check active budget details (time, tool calls) and active patch details.', S({})),
    'read_file': (read_file, 'Read the contents of a file from the repository workspace.\n\nSupports reading specific line ranges using start_line and end_line (1-indexed).\nTo avoid overwhelming the context window, large files are automatically truncated\nto a maximum number of lines (default: 150 lines).',
                  S({'filepath': {'type': 'string', 'description': 'Relative path within the workspace directory (e.g., "fastapi/main.py", "pyproject.toml").'},
                     'start_line': {'type': ['integer', 'null'], 'description': 'Optional starting line number (1-indexed, inclusive).'},
                     'end_line': {'type': ['integer', 'null'], 'description': 'Optional ending line number (1-indexed, inclusive).'}}, req=['filepath'])),
    'edit_file': (edit_file, 'Replace a contiguous block of text in an existing file.\n\nMore token-efficient than write_file for targeted changes. Provide 2-4 lines of unique\nsurrounding context in old_string to ensure an unambiguous match.',
                  S({'filepath': {'type': 'string', 'description': 'Relative path to the target file.'},
                     'old_string': {'type': 'string', 'description': 'Text block to replace.'},
                     'new_string': {'type': 'string', 'description': 'Replacement text block.'},
                     'allow_multiple': {'type': 'boolean', 'description': 'Replace all occurrences of old_string if True.'}},
                    req=['filepath', 'old_string', 'new_string'])),
    'write_file': (write_file, 'Create or overwrite a file in the workspace.',
                   S({'filepath': {'type': 'string', 'description': 'Relative path to the file to create or overwrite.'},
                      'content': {'type': 'string', 'description': 'Full content of the file.'}}, req=['filepath', 'content'])),
    'get_code_neighbors': (get_code_neighbors, 'Discover structural code graph neighbors (callers and callees) for a given code node.',
                           S({'node': {'type': 'string', 'description': "Dotted symbol path or suffix of the function, method, or class node (e.g. 'pkg.module.Class.method', 'Class.method', or 'parse_request')."},
                              'edge_type': {'type': ['string', 'null'], 'description': "Optional edge relation filter (e.g. 'calls', case-insensitive)."},
                              'max_neighbors': {'type': 'integer', 'description': 'Maximum number of neighbor nodes to return (default: 50).'}}, req=['node'])),
    'search_similar_code': (search_similar_code, 'Find semantically similar code functions and classes using precomputed graph embeddings.',
                            S({'query': {'type': 'string', 'description': "Dotted symbol path or suffix of a function/method/class in the repository (e.g. 'pkg.module.Class.method', 'Class.method', or 'func_name') to find similar code for. Falls back to lexical keyword matching if no symbol matches."},
                               'k': {'type': 'integer', 'description': 'Number of most similar code nodes to return (default: 10).'}}, req=['query'])),
    'get_code_subgraph': (get_code_subgraph, 'Extract the relationship graph (nodes and connecting edges) for a focal set of code elements.',
                          S({'nodes': {'type': 'array', 'items': {'type': 'string'}, 'description': "List of dotted symbol paths or suffix names (e.g. ['pkg.mod.Class.method', 'helper_fn']) to include in the induced subgraph."}}, req=['nodes'])),
}


GRAPH_TOOLS = ('search_similar_code', 'get_code_subgraph', 'get_code_neighbors')


def handle(ctx: Ctx, msg: dict):
    m, mid = msg.get('method'), msg.get('id')
    if m == 'initialize':
        pv = (msg.get('params') or {}).get('protocolVersion', '2025-06-18')
        return {'jsonrpc': '2.0', 'id': mid, 'result': {
            'protocolVersion': pv, 'capabilities': {'tools': {'listChanged': False}},
            'serverInfo': {'name': 'swegemma_tools', 'version': '0.1.0'}}}
    if m == 'tools/list':
        return {'jsonrpc': '2.0', 'id': mid, 'result': {'tools': [
            {'name': n, 'description': d, 'inputSchema': s} for n, (_, d, s) in TOOLS.items()]}}
    if m == 'tools/call':
        p = msg.get('params') or {}
        name, args = p.get('name'), p.get('arguments') or {}
        if name not in TOOLS:
            return {'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32602, 'message': f'unknown tool {name}'}}
        try:
            text = TOOLS[name][0](ctx, **args)
        except TypeError as e:
            text = err('ValidationError', str(e))
        except Exception as e:  # never kill the server
            text = err(type(e).__name__, str(e))
        return {'jsonrpc': '2.0', 'id': mid, 'result': {'content': [{'type': 'text', 'text': text}], 'isError': False}}
    if m == 'ping':
        return {'jsonrpc': '2.0', 'id': mid, 'result': {}}
    if mid is not None:
        return {'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32601, 'message': f'method not found: {m}'}}
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workdir', required=True)
    ap.add_argument('--venv')
    ap.add_argument('--task-key', help='graph/embedding key, e.g. requests_<base_commit>')
    ap.add_argument('--graph-dir', default=str(REPO / 'data/competition/graphs'))
    ap.add_argument('--embeddings-dir', default=str(REPO / 'data/competition/embeddings'))
    ap.add_argument('--no-graph', action='store_true', help='hide search_similar_code/get_code_subgraph/get_code_neighbors (task has no graph data)')
    ap.add_argument('--state')
    ap.add_argument('--max-tool-calls', type=int, default=40)
    ap.add_argument('--max-minutes', type=float, default=20)
    ap.add_argument('--cmd-timeout', type=int, default=300)
    ap.add_argument('--mask-pytest', action='store_true', help='mask pytest/unittest discovery like the harness Docker agent sandbox')
    ap.add_argument('--protect', action='append', help='extra protected paths (task test files)')
    a = ap.parse_args()
    ctx = Ctx(a)
    if a.no_graph:
        for n in GRAPH_TOOLS:
            TOOLS.pop(n, None)
    ctx.save()
    pool = []
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            continue

        def work(msg=msg):
            r = handle(ctx, msg)
            if r is not None:
                with write_lock:
                    sys.stdout.write(json.dumps(r, ensure_ascii=False) + '\n')
                    sys.stdout.flush()
        if msg.get('method') == 'tools/call':
            t = threading.Thread(target=work, daemon=True)
            t.start()
            pool.append(t)
        else:
            work()
    for t in pool:
        t.join()


write_lock = threading.Lock()

if __name__ == '__main__':
    main()
