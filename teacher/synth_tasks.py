#!/usr/bin/env python3
"""Synthetic (SWE-smith style) bug tasks with NO public fix, built on the competition DEV snapshots.

  python teacher/synth_tasks.py --stage all [--repos rich requests] [--quota 40] [--jobs 8]

Stages: cov (baseline coverage run) -> mutate (AST mutation + test verification) -> issues (opencode issue text)
-> write (data/synth/tasks.jsonl + research/analysis/synth_report.json).

Task convention: `base_commit` is the real snapshot commit; the buggy tree is `base_commit + bug_patch`
(use materialize(task, dest)). `patch` is the reverse diff (the fix), `test_patch` is empty because the tests already
exist in-repo; FAIL_TO_PASS / PASS_TO_PASS are for verification only and are not part of the issue text.
Held-out task ids are never used: only DEV tasks supply snapshots (common.load_dev_tasks asserts disjointness).
"""
from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from teacher import common as c  # noqa: E402

ROOT = c.ROOT
SYN = ROOT / 'data/synth'
SW = c.WORK / 'synth'
PLUGIN = ROOT / 'teacher/synth_plugin.py'
SNAP = {'fastapi': 'fastapi_15800', 'httpx': 'httpx_3672', 'requests': 'requests_7427', 'rich': 'rich_4077'}  # newest DEV task per repo
PKG = {'fastapi': 'fastapi', 'httpx': 'src/httpx', 'requests': 'src/requests', 'rich': 'rich'}
SKIP_FILES = ('__main__.py', '_emoji_codes.py', '_emoji_replace.py', 'default_styles.py', '_extension.py')
SEED = 20261020
MAX_F2P, MAX_P2P, CENTRAL = 10, 15, 80
OPENCODE = os.environ.get('OPENCODE_BIN', str(Path.home() / '.opencode/bin/opencode'))
MODEL = 'opencode/deepseek-v4.1-flash-free'


# ---------------------------------------------------------------- test running
def run_tests(wd: Path, repo: str, targets: list[str], tag: str, cov=False, timeout=240, per_test=15):
    ws = str(wd)
    tmp = f'{ws}.tmp.{tag}'
    os.makedirs(tmp, exist_ok=True)
    shutil.copy(PLUGIN, tmp)
    out = Path(tmp) / 'out.json'
    out.unlink(missing_ok=True)
    env = c.ENVS / repo / 'venv'
    penv = {'PATH': f'{env}/bin:/usr/bin:/bin', 'VIRTUAL_ENV': str(env), 'PYTHONPATH': f'{ws}/src:{ws}:{tmp}',
            'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONSAFEPATH': '1', 'PYTHONNOUSERSITE': '1', 'HOME': tmp, 'TMPDIR': tmp,
            'LANG': 'C.UTF-8', 'HTTP_PROXY': 'http://127.0.0.1:9', 'HTTPS_PROXY': 'http://127.0.0.1:9',
            'NO_PROXY': '127.0.0.1,localhost', 'SYNTH_OUT': str(out), 'SYNTH_COV': '1' if cov else '0',
            'SYNTH_SRC': f'{ws}/{PKG[repo]}',
            'SYNTH_TIMEOUT': str(per_test)}
    cmd = [sys.executable, str(c.SANDBOX), '--rw', ws, '--rw', tmp, '--rw', '/dev', '--net-ok', '--ro', '/usr', '--ro', '/lib',
           '--ro', '/lib64', '--ro', '/bin', '--ro', '/etc', '--ro', '/proc', '--ro', str(env), '--',
           str(env / 'bin/python'), '-s', '-m', 'pytest', *targets, '-p', 'synth_plugin', '-p', 'no:anyio',
           '-p', 'no:cacheprovider', '-p', 'no:randomly', '-o', 'timeout=0', '-o', 'python_classes=Test* *Test', '-q', '--no-header',
           '-x' if False else '-q']
    try:
        r = subprocess.run(cmd, cwd=ws, env=penv, capture_output=True, text=True, timeout=timeout, errors='replace',
                           stdin=subprocess.DEVNULL, start_new_session=True)
    except subprocess.TimeoutExpired:
        return {'results': {}, 'cov': {}, 'error': 'subprocess_timeout'}
    try:
        d = json.load(open(out))
    except Exception:  # noqa: BLE001
        return {'results': {}, 'cov': {}, 'error': 'no_output: ' + (r.stdout + r.stderr)[-300:]}
    d['error'] = None
    return d


# ---------------------------------------------------------------- mutations
CMP = {'==': '!=', '!=': '==', '<': '<=', '<=': '<', '>': '>=', '>=': '>', 'is': 'is not', 'is not': 'is',
       'in': 'not in', 'not in': 'in'}
NOSWAP = {'isinstance', 'issubclass', 'getattr', 'setattr', 'hasattr', 'super', 'print', 'range', 'slice', 'sorted'}


class Src:
    def __init__(self, text: str):
        self.b = text.encode()
        self.starts = [0]
        for ln in self.b.split(b'\n')[:-1]:
            self.starts.append(self.starts[-1] + len(ln) + 1)

    def off(self, lineno, col):
        return self.starts[lineno - 1] + col

    def span(self, n):
        return self.off(n.lineno, n.col_offset), self.off(n.end_lineno, n.end_col_offset)

    def txt(self, s, e):
        return self.b[s:e].decode()


def sites_for(fn: ast.AST, S: Src):
    out = []

    def add(t, s, e, r, ln):
        out.append({'type': t, 'start': s, 'end': e, 'repl': r, 'line': ln})
    doc = None
    if fn.body and isinstance(fn.body[0], ast.Expr) and isinstance(getattr(fn.body[0], 'value', None), ast.Constant):
        doc = fn.body[0]
    in_f = set()
    for n in ast.walk(fn):
        if isinstance(n, ast.JoinedStr):
            in_f |= {id(x) for x in ast.walk(n)}
    parent = {}
    for n in ast.walk(fn):
        for ch in ast.iter_child_nodes(n):
            parent[id(ch)] = n
    for n in ast.walk(fn):
        if n is doc or not hasattr(n, 'lineno'):
            continue
        ln = n.lineno
        if isinstance(n, ast.Compare) and len(n.ops) == 1:
            s, e = S.off(n.left.end_lineno, n.left.end_col_offset), S.span(n.comparators[0])[0]
            seg = S.txt(s, e)
            m = re.fullmatch(r'(\s*)(==|!=|<=|>=|<|>|is not|is|not in|in)(\s*)', seg)
            if m and 'if TYPE_CHECKING' not in S.txt(*S.span(n)):
                add('flip_comparison', s + len(m.group(1)), s + len(m.group(1)) + len(m.group(2)), CMP[m.group(2)], ln)
        elif isinstance(n, ast.BoolOp) and len(n.values) == 2:
            s, e = S.off(n.values[0].end_lineno, n.values[0].end_col_offset), S.span(n.values[1])[0]
            m = re.fullmatch(r'(\s*)(and|or)(\s*)', S.txt(s, e))
            if m:
                add('flip_boolean', s + len(m.group(1)), s + len(m.group(1)) + len(m.group(2)), 'or' if m.group(2) == 'and' else 'and', ln)
        elif isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Slice):
            for side, op in (('upper', ' - 1'), ('lower', ' + 1')):
                v = getattr(n.slice, side)
                if v is None or isinstance(v, (ast.IfExp, ast.Lambda, ast.BoolOp, ast.Compare, ast.NamedExpr)):
                    continue
                s, e = S.span(v)
                if isinstance(v, ast.Constant) and type(v.value) is int:
                    add('off_by_one', s, e, str(v.value + (1 if side == 'upper' else 1)), ln)
                else:
                    add('off_by_one', e, e, op, ln)
        elif isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant) and type(n.slice.value) is int:
            s, e = S.span(n.slice)
            add('off_by_one', s, e, str(n.slice.value + 1 if n.slice.value >= 0 else n.slice.value - 1), ln)
        elif isinstance(n, ast.Call):
            fname = n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, 'attr', '')
            if fname == 'range' and n.args and not n.keywords and not any(isinstance(a, ast.Starred) for a in n.args):
                s, e = S.span(n.args[-1])
                add('off_by_one', e, e, ' + 1' if len(n.args) > 1 else ' - 1', ln)
            a = n.args
            if (len(a) >= 2 and fname not in NOSWAP and not any(isinstance(x, ast.Starred) for x in a[:2])
                    and all(isinstance(x, (ast.Name, ast.Attribute, ast.Constant, ast.Subscript)) for x in a[:2])):
                s0, e0 = S.span(a[0])
                s1, e1 = S.span(a[1])
                t0, t1 = S.txt(s0, e0), S.txt(s1, e1)
                if t0 != t1 and e0 <= s1 and n.lineno == n.end_lineno:
                    add('swap_arguments', s0, e1, t1 + S.txt(e0, s1) + t0, ln)
        elif isinstance(n, ast.If):
            t = S.txt(*S.span(n.test))
            if not re.search(r'TYPE_CHECKING|version_info|__name__', t):
                add('drop_branch', *S.span(n.test), 'False', ln)
            if len(n.body) == 1 and isinstance(n.body[0], ast.Return) and not n.orelse:
                add('remove_early_return', *S.span(n.body[0]), 'pass', n.body[0].lineno)
        elif isinstance(n, ast.arguments):
            ds = list(zip(n.args[len(n.args) - len(n.defaults):], n.defaults)) + [(a, d) for a, d in zip(n.kwonlyargs, n.kw_defaults) if d]
            for _, d in ds:
                if isinstance(d, ast.Constant) and d.lineno == d.end_lineno:
                    v = d.value
                    if v is True or v is False:
                        add('wrong_default', *S.span(d), 'False' if v else 'True', d.lineno)
                    elif type(v) is int:
                        add('wrong_default', *S.span(d), str(v + 1), d.lineno)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in in_f:
            p = parent.get(id(n))
            if not isinstance(p, (ast.Return, ast.Call, ast.keyword, ast.Dict, ast.Assign)) or isinstance(p, ast.Assign) and False:
                continue
            if isinstance(p, ast.Call) and isinstance(p.func, ast.Name) and p.func.id in NOSWAP:
                continue
            if n.lineno != n.end_lineno or not (3 <= len(n.value) <= 60) or re.search(r'[{}%\\]', n.value):
                continue
            s, e = S.span(n)
            lit = S.txt(s, e)
            if lit[0] not in '"\'' or lit[:3] in ('"""', "'''"):
                continue
            m = re.search(r'[A-Za-z]', lit[1:])
            if m:
                i = s + 1 + m.start()
                add('change_string', i, i + 1, S.txt(i, i + 1).swapcase(), ln)
    return out


def functions(tree: ast.Module):
    """(qualname, node) for top-level functions and methods of (nested) classes."""
    def rec(body, pre):
        for n in body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                yield pre + n.name, n
            elif isinstance(n, ast.ClassDef):
                yield from rec(n.body, pre + n.name + '.')
    yield from rec(tree.body, '')


def udiff(a: str, b: str, path: str) -> str:
    return ''.join(difflib.unified_diff(a.splitlines(True), b.splitlines(True), f'a/{path}', f'b/{path}', n=3))


def signature(fn) -> str:
    ret = f' -> {ast.unparse(fn.returns)}' if fn.returns else ''
    return f"{'async ' if isinstance(fn, ast.AsyncFunctionDef) else ''}def {fn.name}({ast.unparse(fn.args)}){ret}"


def to_junit(nid: str) -> str:
    f, *rest = nid.split('::')
    return f"{f[:-3].replace('/', '.')}{''.join('.' + r for r in rest[:-1])}::{rest[-1]}" if rest else nid


def materialize(task: dict, dest: Path) -> Path:
    """Fresh snapshot at base_commit with the bug applied (bug_patch)."""
    base = {'repo': task['repo'], 'base_commit': task['base_commit']}
    wd = c.make_workdir(base, dest)
    ok, how = c.apply_patch(wd, task['bug_patch'], 'bug')
    assert ok, how
    return wd


# ---------------------------------------------------------------- stage: coverage baseline
def baseline(repo: str, jobs: int):
    cache = SW / f'{repo}_baseline.json'
    if cache.exists():
        return json.load(open(cache))
    snap = c.load_dev_tasks()[SNAP[repo]]
    base = SW / f'{repo}_base'
    c.make_workdir(snap, base)
    files = sorted(str(p.relative_to(base)) for p in (base / 'tests').rglob('test_*.py'))
    files.sort(key=lambda f: -(base / f).stat().st_size)
    shards = [files[i::jobs] for i in range(jobs)]
    wds = []
    for i in range(jobs):
        w = SW / f'{repo}_b{i}'
        if w.exists():
            shutil.rmtree(w)
        shutil.copytree(base, w, symlinks=True)
        wds.append(w)
    t0 = time.time()
    with ThreadPoolExecutor(jobs) as ex:
        outs = list(ex.map(lambda i: run_tests(wds[i], repo, shards[i], f'bl{i}', cov=True, timeout=1500), range(jobs)))
    results, cov = {}, defaultdict(set)
    for i, o in enumerate(outs):
        if o.get('error'):
            print(repo, 'shard', i, o['error'][:200])
        results.update({k: v for k, v in o['results'].items()})
        pre = str(wds[i]) + '/'
        for t, lst in o['cov'].items():
            for fn, q in lst:
                cov[t].add((fn[len(pre):] if fn.startswith(pre) else fn, q))
    # coverage keys are relative to the workdir (src/ prefix kept)
    d = {'results': results, 'cov': {t: sorted(v) for t, v in cov.items()}, 'secs': time.time() - t0}
    SW.mkdir(parents=True, exist_ok=True)
    json.dump(d, open(cache, 'w'))
    print(repo, 'baseline', Counter(v['outcome'] for v in results.values()), f"{d['secs']:.0f}s", flush=True)
    return d


# ---------------------------------------------------------------- stage: mutate
def mutate_repo(repo: str, quota: int, jobs: int, rej: Counter, bl: dict):
    snap = c.load_dev_tasks()[SNAP[repo]]
    base = SW / f'{repo}_base'
    passed = {t for t, v in bl['results'].items() if v['outcome'] == 'passed'}
    by_func = defaultdict(list)     # (file, qualname) -> tests covering it (baseline-passing)
    for t, lst in bl['cov'].items():
        if t in passed:
            for fn, q in lst:
                by_func[(fn, q)].append(t)
    tests_by_file = defaultdict(list)
    for t in passed:
        tests_by_file[t.split('::')[0]].append(t)
    pkg = PKG[repo] if PKG[repo].startswith('src') else PKG[repo]
    cands = []
    for (fn, q), ts in by_func.items():
        if not fn.startswith(pkg + '/') or fn.endswith(SKIP_FILES) or q.startswith('<') or '<locals>' in q or not (fn.endswith('.py')):
            continue
        cands.append((fn, q))
    rnd = random.Random(SEED)
    cands.sort()
    rnd.shuffle(cands)
    wds = []
    for i in range(jobs):
        w = SW / f'{repo}_m{i}'
        if w.exists():
            shutil.rmtree(w)
        shutil.copytree(base, w, symlinks=True)
        wds.append(w)
    free = list(range(jobs))
    import threading
    lock = threading.Lock()
    acc, type_ct, file_ct = [], Counter(), Counter()
    type_cap, file_cap = max(4, int(quota * 0.3)), max(4, quota // 6)
    trees = {}

    def work(item):
        fn, q = item
        with lock:
            if len(acc) >= quota:
                return
            k = free.pop()
        wd = wds[k]
        try:
            trial_func(repo, wd, k, fn, q, by_func[(fn, q)], tests_by_file, bl, trees, rnd_seed=f'{fn}:{q}', lock=lock,
                       acc=acc, type_ct=type_ct, file_ct=file_ct, type_cap=type_cap, file_cap=file_cap, quota=quota, rej=rej, snap=snap)
        except Exception as ex:  # noqa: BLE001
            with lock:
                rej['exception:' + type(ex).__name__] += 1
            subprocess.run(['git', 'checkout', '-q', '--', '.'], cwd=wd)
        finally:
            with lock:
                free.append(k)

    with ThreadPoolExecutor(jobs) as ex:
        list(ex.map(work, cands))
    print(repo, 'accepted', len(acc), flush=True)
    return acc


def trial_func(repo, wd, k, fn, q, cov_tests, tests_by_file, bl, trees, rnd_seed, lock, acc, type_ct, file_ct, type_cap, file_cap, quota, rej, snap):
    if len(cov_tests) > CENTRAL:
        with lock:
            rej['too_central(>%d covering tests)' % CENTRAL] += 1
        return
    orig = (wd / fn).read_text()
    S = Src(orig)
    tree = ast.parse(orig)
    node = dict(functions(tree)).get(q)
    if node is None:
        with lock:
            rej['function_not_found'] += 1
        return
    sites = sites_for(node, S)
    if not sites:
        with lock:
            rej['no_mutation_sites'] += 1
        return
    r = random.Random(rnd_seed)
    r.shuffle(sites)
    # round-robin over types so one function does not only get one kind
    bytype = defaultdict(list)
    for s in sites:
        bytype[s['type']].append(s)
    order = []
    while any(bytype.values()):
        for t in sorted(bytype, key=lambda _: r.random()):
            if bytype[t]:
                order.append(bytype[t].pop())
    got, tried, used_lines = [], 0, set()
    cov_set = set(cov_tests)
    for s in order:
        if len(got) >= 2 or tried >= 6:
            break
        with lock:
            if len(acc) >= quota:
                return
            if type_ct[s['type']] >= type_cap:
                rej['type_cap'] += 1
                continue
            if file_ct[fn] >= file_cap:
                rej['per_file_cap'] += 1
                return
        if s['line'] in used_lines:
            continue
        mb = S.b[:s['start']] + s['repl'].encode() + S.b[s['end']:]
        try:
            mut = mb.decode()
            ast.parse(mut)
        except Exception:  # noqa: BLE001
            with lock:
                rej['mutant_syntax_error'] += 1
            continue
        if mut == orig:
            continue
        tried += 1
        files = sorted({t.split('::')[0] for t in cov_tests})
        pool = sorted(t for f in files for t in tests_by_file[f] if t not in cov_set)
        random.Random(rnd_seed + s['type']).shuffle(pool)
        targets = sorted(cov_tests) + pool[:MAX_P2P]
        (wd / fn).write_text(mut)
        try:
            o1 = run_tests(wd, repo, targets, f'm{k}', timeout=300)
            res = o1['results']
            if o1.get('error') or not res:
                with lock:
                    rej['test_run_failed'] += 1
                continue
            f2p = sorted(t for t in cov_tests if res.get(t, {}).get('outcome') == 'failed')
            bad = [t for t in targets if res.get(t, {}).get('outcome') in ('timeout',)]
            errs = [t for t in targets if res.get(t, {}).get('outcome') == 'error']
            if bad:
                with lock:
                    rej['mutant_timeout(infinite loop)'] += 1
                continue
            if errs:
                with lock:
                    rej['setup_or_collection_error'] += 1
                continue
            if not f2p:
                with lock:
                    rej['no_covering_test_fails(equivalent/untested)'] += 1
                continue
            if len(f2p) > MAX_F2P:
                with lock:
                    rej['too_many_failures(>%d)' % MAX_F2P] += 1
                continue
            p2p = [t for t in targets if t not in f2p and res.get(t, {}).get('outcome') == 'passed']
            if not p2p:
                with lock:
                    rej['no_pass_to_pass'] += 1
                continue
            if any(res[t]['outcome'] == 'failed' for t in pool[:MAX_P2P] if t in res):
                with lock:
                    rej['non_covering_tests_in_file_fail'] += 1
                continue
            # flake check on the mutant, then confirm the reverse diff (the fix) turns F2P green
            o2 = run_tests(wd, repo, f2p + p2p, f'm{k}', timeout=300)
            r2 = o2['results']
            if not all(r2.get(t, {}).get('outcome') == 'failed' for t in f2p) or not all(r2.get(t, {}).get('outcome') == 'passed' for t in p2p):
                with lock:
                    rej['flaky_on_rerun'] += 1
                continue
        finally:
            (wd / fn).write_text(orig)
        rel_fix = udiff(mut, orig, fn)
        bug = udiff(orig, mut, fn)
        # fix check: apply the fix to the mutated tree, run F2P+P2P
        (wd / fn).write_text(mut)
        ok, how = c.apply_patch(wd, rel_fix, f'fix{k}')
        o3 = run_tests(wd, repo, f2p + p2p, f'm{k}', timeout=300) if ok else {'results': {}}
        st = subprocess.run(['git', 'status', '--porcelain', '--', fn], cwd=wd, capture_output=True, text=True).stdout.strip()
        (wd / fn).write_text(orig)
        subprocess.run(['git', 'checkout', '-q', '--', fn], cwd=wd)
        r3 = o3['results']
        if not ok or st or not all(r3.get(t, {}).get('outcome') == 'passed' for t in f2p + p2p):
            with lock:
                rej['fix_does_not_restore'] += 1
            continue
        used_lines.add(s['line'])
        rec = {'repo': repo, 'file': fn, 'qualname': q, 'mutation_type': s['type'], 'line': s['line'],
               'bug_patch': bug, 'patch': rel_fix, 'FAIL_TO_PASS': f2p, 'PASS_TO_PASS': p2p[:MAX_P2P],
               'f2p_messages': {t: res[t]['msg'] for t in f2p}, 'signature': signature(node),
               'n_covering_tests': len(cov_tests), 'base': snap['instance_id'], 'base_commit': snap['base_commit'],
               'license': snap.get('license', '')}
        with lock:
            if len(acc) >= quota:
                return
            acc.append(rec)
            type_ct[s['type']] += 1
            file_ct[fn] += 1
            got.append(rec)
            print(f"[{repo}] {len(acc)}/{quota} {fn}:{q} {s['type']} f2p={len(f2p)}", flush=True)
    if not got:
        with lock:
            rej['function_yielded_nothing'] += 1


# ---------------------------------------------------------------- stage: issue text
def test_source(base: Path, nid: str) -> str:
    f, *rest = nid.split('::')
    try:
        tree = ast.parse((base / f).read_text())
        want = re.sub(r'\[.*$', '', rest[-1])
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == want:
                return '\n'.join((base / f).read_text().splitlines()[n.lineno - 1:n.end_lineno][:35])
    except Exception:  # noqa: BLE001
        pass
    return ''


BREAKER: list = []
ANSI = re.compile(r'\x1b\[[0-9;]*[A-Za-z]')


def llm_issue(prompt: str, log: Counter):
    cwd = SW / 'oc_cwd'
    cwd.mkdir(parents=True, exist_ok=True)
    delay = 15
    if BREAKER:   # an earlier call failed: free tier is throttling, use templates, no retries
        return None
    for attempt in range(1):   # single try, no backoff loop
        try:
            r = subprocess.run([OPENCODE, 'run', '--standalone', '-m', MODEL, prompt], cwd=cwd, capture_output=True,
                               text=True, timeout=240, stdin=subprocess.DEVNULL, errors='replace')
        except subprocess.TimeoutExpired:
            log['timeout'] += 1
            BREAKER.append(1)
            continue
        txt = ANSI.sub('', r.stdout)
        if r.returncode == 0 and len(txt.strip()) > 60 and not re.search(r'rate.?limit|too many requests|429', txt[:400], re.I):
            lines = [l for l in txt.splitlines() if not l.startswith('> build') and l.strip() != '']
            return '\n'.join(lines).strip()
        log['throttled_or_error'] += 1
        BREAKER.append(1)
    return None


def template_issue(rec: dict, base: Path) -> str:
    """Leak-free symptom + public-API repro (see teacher/synth_issues.py); never names file/test/private function."""
    from teacher import synth_issues
    return synth_issues.build(rec['repo'], rec['base_commit'], rec['file'], rec['qualname'], rec['FAIL_TO_PASS'],
                              rec.get('f2p_messages', {}))


def make_issue(rec: dict, log: Counter):
    base = SW / f"{rec['repo']}_base"
    shown = rec['FAIL_TO_PASS'][:3]
    parts = []
    for t in shown:
        parts.append(f"### Failing test: {t}\n```python\n{test_source(base, t)}\n```\nFailure message: {rec['f2p_messages'][t]}")
    prompt = (f"You are a user of the Python library {rec['repo']} ({'github.com/' + REPO_NAME[rec['repo']]}). While using it you hit "
              f"a bug. Write the bug report you would file on the project's issue tracker. Public function involved:\n\n"
              f"`{rec['file']}`: `{rec['signature']}` (qualified name `{rec['qualname']}`)\n\n"
              "The library's own test-suite now fails like this:\n\n" + '\n\n'.join(parts) + "\n\n"
              "Rules: first line is a short issue title, then a blank line, then the body. Describe the observed symptom "
              "(wrong behaviour, the assertion/exception message) and give a minimal self-contained reproduction through the public API "
              "plus expected vs actual output. Do NOT guess the root cause, do NOT mention line numbers, do NOT propose or write a fix or diff, "
              "do not use any tools or read any files. Output only the issue text.")
    txt = llm_issue(prompt, log)
    if txt:
        changed = [l[1:].strip() for l in (rec['bug_patch'] + rec['patch']).splitlines() if l[:1] in '+-' and not l.startswith(('+++', '---'))]
        leak = any(len(l) > 14 and l in txt for l in changed)
        if leak or re.search(r'```diff|^@@ ', txt, re.M):
            log['leaked_diff_rejected'] += 1
            txt = None
    if txt:
        log['llm'] += 1
        return txt, 'llm'
    log['template'] += 1
    return template_issue(rec, base), 'template'


REPO_NAME = {'fastapi': 'fastapi/fastapi', 'httpx': 'encode/httpx', 'requests': 'psf/requests', 'rich': 'Textualize/rich'}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all', choices=['cov', 'mutate', 'issues', 'write', 'all'])
    ap.add_argument('--repos', nargs='*', default=['fastapi', 'httpx', 'requests', 'rich'])
    ap.add_argument('--quota', type=int, default=42)
    ap.add_argument('--target', type=int, default=150)
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--issue-jobs', type=int, default=2)
    ap.add_argument('--no-llm', action='store_true')
    a = ap.parse_args()
    SW.mkdir(parents=True, exist_ok=True)
    SYN.mkdir(parents=True, exist_ok=True)
    c.load_dev_tasks()  # asserts dev/held-out disjoint
    st = a.stage
    rejf = SW / 'rejections.json'
    rej_all = json.load(open(rejf)) if rejf.exists() else {}
    if st in ('cov', 'mutate', 'all'):
        for repo in a.repos:
            jobs = 1 if repo == 'httpx' else a.jobs   # httpx tests bind fixed local ports: no parallel workers
            bl = baseline(repo, 1 if repo == 'httpx' else min(16, a.jobs * 2))
            if st == 'cov':
                continue
            rej = Counter()
            acc = mutate_repo(repo, a.quota, jobs, rej, bl)
            json.dump(acc, open(SW / f'accepted_{repo}.json', 'w'), indent=1)
            rej_all[repo] = dict(rej)
            json.dump(rej_all, open(rejf, 'w'), indent=1)
    if st in ('issues', 'write', 'all'):
        recs = []
        for repo in ['fastapi', 'httpx', 'requests', 'rich']:
            p = SW / f'accepted_{repo}.json'
            if p.exists():
                recs += json.load(open(p))
        # dedup by function (<=2) and trim to target keeping >=25/repo
        recs = dedup_trim(recs, a.target)
        ic = SW / 'issues_cache.json'
        cache = json.load(open(ic)) if ic.exists() else {}
        log = Counter()

        def do(rec):
            key = rec_id(rec)
            if key in cache:
                return
            if a.no_llm:
                cache[key] = [template_issue(rec, SW / f"{rec['repo']}_base"), 'template']
            else:
                cache[key] = list(make_issue(rec, log))
            json.dump(cache, open(ic, 'w'))
        if st in ('issues', 'all'):
            with ThreadPoolExecutor(a.issue_jobs) as ex:
                list(ex.map(do, recs))
            print('issue gen', dict(log), flush=True)
        write(recs, cache, rej_all, log)


def rec_id(r):
    return 'synth_%s_%s' % (r['repo'], hashlib.sha1(f"{r['file']}:{r['qualname']}:{r['mutation_type']}:{r['line']}".encode()).hexdigest()[:8])


def dedup_trim(recs, target):
    seen, out = Counter(), []
    for r in sorted(recs, key=rec_id):
        k = (r['repo'], r['file'], r['qualname'])
        if seen[k] < 2:
            seen[k] += 1
            out.append(r)
    rnd = random.Random(SEED)
    while len(out) > target:
        cnt = Counter(r['repo'] for r in out)
        big = max(cnt, key=cnt.get)
        if cnt[big] <= 25:
            break
        cands = [r for r in out if r['repo'] == big]
        out.remove(rnd.choice(cands))
    return out


def write(recs, cache, rej_all, log):
    snaps = c.load_dev_tasks()
    rows = []
    for r in recs:
        key = rec_id(r)
        issue, how = cache.get(key, [template_issue(r, SW / f"{r['repo']}_base"), 'template'])
        sn = snaps[r['base']]
        rows.append({'instance_id': key, 'repo': REPO_NAME[r['repo']], 'base_commit': r['base_commit'], 'patch': r['patch'],
                     'test_patch': '', 'problem_statement': issue, 'hints_text': '', 'created_at': sn['created_at'],
                     'pr_number': '', 'issue_number': '', 'FAIL_TO_PASS_candidates': str(r['FAIL_TO_PASS']),
                     'validated': True, 'license': r['license'], 'f2p_validated': str([to_junit(t) for t in r['FAIL_TO_PASS']]),
                     'FAIL_TO_PASS': r['FAIL_TO_PASS'], 'PASS_TO_PASS': r['PASS_TO_PASS'], 'mutation_type': r['mutation_type'],
                     'source': 'synthetic', 'bug_patch': r['bug_patch'], 'mutated_file': r['file'], 'mutated_function': r['qualname'],
                     'snapshot_task': r['base'], 'issue_source': how})
    with open(SYN / 'tasks.jsonl', 'w') as f:
        for x in rows:
            f.write(json.dumps(x) + '\n')
    rep = {'created': time.strftime('%Y-%m-%d'), 'n_tasks': len(rows),
           'by_repo': dict(Counter(x['repo'] for x in rows)),
           'by_mutation_type': dict(Counter(x['mutation_type'] for x in rows)),
           'by_repo_and_type': {r: dict(Counter(x['mutation_type'] for x in rows if x['repo'] == r)) for r in REPO_NAME.values()},
           'issue_source': dict(Counter(x['issue_source'] for x in rows)),
           'max_tasks_per_function': max(Counter((x['repo'], x['mutated_file'], x['mutated_function']) for x in rows).values()),
           'snapshots': {r: SNAP[r] for r in SNAP}, 'heldout_ids_used': 0,
           'rejection_reasons_by_repo': rej_all,
           'rejection_reasons_total': dict(sum((Counter(v) for v in rej_all.values()), Counter())),
           'schema_note': 'base_commit is the real snapshot; buggy tree = base_commit + bug_patch (synth_tasks.materialize); patch = fix; test_patch empty'}
    Path(ROOT / 'research/analysis/synth_report.json').write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ('n_tasks', 'by_repo', 'by_mutation_type', 'issue_source')}))


if __name__ == '__main__':
    main()
