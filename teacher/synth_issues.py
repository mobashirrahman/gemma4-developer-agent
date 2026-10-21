#!/usr/bin/env python3
"""Leak-free issue text for synthetic tasks.

Issue = user-visible symptom + minimal repro derived from the failing test BODY (public imports only) + expected vs actual.
Never contains: mutated file path, private (underscore) function/module names, test file path/name, test id, line numbers.
  python teacher/synth_issues.py            # regenerate problem_statement of data/synth/tasks.jsonl in place (keeps _v0)
"""
from __future__ import annotations

import ast
import builtins
import json
import re
import subprocess
import sys
import textwrap
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPOS = ROOT / 'data/mined/repos'
PUBLIC_ROOTS = {'fastapi', 'httpx', 'requests', 'rich', 'starlette', 'pydantic', 'typing', 'typing_extensions', 'io', 'json',
                'os', 'sys', 'datetime', 'decimal', 'enum', 'collections', 'pytest', 'dataclasses', 'uuid', 'asyncio',
                're', 'ssl', 'math', 'pathlib', 'tempfile', 'time', 'itertools', 'functools', 'base64', 'urllib', 'http',
                'email', 'types', 'inspect', 'textwrap', 'string', 'zlib', 'gzip', 'threading', 'contextlib', 'logging',
                'unittest', 'warnings', 'platform', 'socket', 'copy', 'datetime'}


def git_show(repo, commit, path):
    r = subprocess.run(['git', '-C', str(REPOS / repo), 'show', f'{commit}:{path}'], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def find_test(src: str, nid_tail: str):
    want = re.sub(r'\[.*$', '', nid_tail)
    tree = ast.parse(src)
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == want:
            return tree, n
    return tree, None


def _names(node, ctx=ast.Load):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ctx)}


def _bound(fn) -> set:
    out = set()
    for n in ast.walk(fn):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            out.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n is not fn:
            out.add(n.name)
        elif isinstance(n, ast.arg):
            out.add(n.arg)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            out.add(n.name)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                out.add((a.asname or a.name).split('.')[0])
    return out


def _bad_module(mod: str | None, level: int) -> bool:
    if level or not mod:
        return True
    parts = mod.split('.')
    return parts[0] not in PUBLIC_ROOTS or any(p.startswith('_') for p in parts)


def build_repro(tree: ast.Module, fn, src: str, repo: str):
    """Return (code, None) or (None, reason)."""
    if fn.args.args or fn.args.kwonlyargs or fn.args.vararg:
        return None, 'fixture_params'
    if any(isinstance(d, ast.Call) and 'parametrize' in ast.unparse(d) for d in fn.decorator_list):
        return None, 'parametrized'
    if isinstance(fn, ast.AsyncFunctionDef):
        return None, 'async'
    body_mod = ast.Module(body=fn.body, type_ignores=[])
    # drop private imports inside the body
    new_body = []
    for st in fn.body:
        if isinstance(st, (ast.Import, ast.ImportFrom)):
            mod = getattr(st, 'module', None) if isinstance(st, ast.ImportFrom) else st.names[0].name
            if _bad_module(mod, getattr(st, 'level', 0)) or any(a.name.startswith('_') for a in st.names):
                continue
        new_body.append(st)
    if not new_body:
        return None, 'empty'
    wrapper = ast.Module(body=new_body, type_ignores=[])
    used = _names(wrapper)
    bound = _bound(ast.FunctionDef(name='f', args=ast.arguments([], [], None, [], [], None, []), body=new_body,
                                   decorator_list=[], lineno=0))
    # public module-level imports of the test file
    imports = []
    for st in tree.body:
        if isinstance(st, ast.Import):
            ks = [a for a in st.names if not _bad_module(a.name, 0)]
            ks = [a for a in ks if (a.asname or a.name).split('.')[0] in used]
            if ks:
                imports.append(ast.Import(names=ks))
        elif isinstance(st, ast.ImportFrom):
            if _bad_module(st.module, st.level):
                continue
            ks = [a for a in st.names if not a.name.startswith('_') and (a.asname or a.name) in used]
            if ks:
                imports.append(ast.ImportFrom(module=st.module, names=ks, level=0))
    have = set()
    for im in imports:
        for a in im.names:
            have.add((a.asname or a.name).split('.')[0])
    undefined = {n for n in used if n not in bound and n not in have and not hasattr(builtins, n)}
    if undefined:
        return None, 'undefined:' + ','.join(sorted(undefined))[:60]
    mod = ast.Module(body=imports + new_body, type_ignores=[])
    ast.fix_missing_locations(mod)
    code = ast.unparse(mod)
    if len(code.splitlines()) > 40:
        return None, 'too_long'
    return code, None


def clean_message(msg: str) -> str:
    out = []
    for l in (msg or '').splitlines():
        l = l.rstrip()
        if not l.strip() or re.search(r'tests?/|\.py\b|^\s*(E\s+)?Omitting|use -vv|^_{3,}|^>', l):
            continue
        l = re.sub(r'(/[\w.\-]+){3,}', '<path>', l)
        out.append(l[:400])
    return '\n'.join(out[:8])


def _title(code: str | None, repo: str, kind: str) -> str:
    api = None
    if code:
        t = ast.parse(code)
        imported = {(a.asname or a.name).split('.')[0] for n in t.body if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        for n in ast.walk(t):
            if isinstance(n, ast.Call):
                f = n.func
                nm = f.attr if isinstance(f, ast.Attribute) else getattr(f, 'id', None)
                root = f
                while isinstance(root, ast.Attribute):
                    root = root.value
                if nm and not nm.startswith('_') and not nm[0].isupper() and getattr(root, 'id', None) in imported | {'client', 'console'}:
                    api = nm
                    break
    pre = {'AssertionError': 'Wrong result', }.get(kind, kind)
    return f"{pre} from `{api}()` after upgrading {repo}" if api else f"Unexpected behaviour in {repo} after upgrading"


def build(repo: str, base_commit: str, file: str, qualname: str, f2p: list[str], messages: dict, stats: Counter | None = None):
    short = repo
    nid = f2p[0]
    code = reason = None
    for nid_try in f2p:
        tf, *rest = nid_try.split('::')
        src = git_show(short, base_commit, tf)
        if not src:
            continue
        tree, fn = find_test(src, rest[-1])
        if fn is None:
            reason = 'test_not_found'
            continue
        code, reason = build_repro(tree, fn, src, short)
        if code:
            nid = nid_try
            break
    msg = clean_message(messages.get(nid, '') if messages else '')
    kind = (re.match(r'\s*(\w+(?:Error|Exception))', msg) or [None, 'AssertionError'])[1]
    if stats is not None:
        stats['repro' if code else 'prose:' + str(reason).split(':')[0]] += 1
    title = _title(code, short, kind)
    pub = not any(p.startswith('_') for p in qualname.split('.'))
    parts = [title, '']
    parts.append(f"After upgrading to the latest {short} snapshot, a piece of the public API that used to work now gives a wrong result. "
                 "Existing behaviour that I rely on has silently changed; other parts of the library seem unaffected.")
    if code:
        parts += ['', 'Minimal reproduction:', '', '```python', code, '```']
    if msg:
        parts += ['', 'What I get (abridged):', '', '```', msg, '```']
    if code:
        parts += ['', 'I expect the code above to run without error and produce the result it did in previous versions.']
    else:
        parts += ['', "I couldn't reduce this to a short standalone script, but the failure above reproduces consistently "
                      "with the library's documented usage. I expect the previous behaviour back."]
    return '\n'.join(parts)


def leak_check(text: str, t: dict) -> list[str]:
    bad = []
    f = t['mutated_file']
    if f in text:
        bad.append('file_path')
    if Path(f).stem.lstrip('_') and re.search(r'(?<![\w])' + re.escape(Path(f).name), text):
        bad.append('file_name')
    parts = t['mutated_function'].split('.')
    for p in parts:
        if p.startswith('_') and not (p.startswith('__') and p.endswith('__')) and re.search(r'(?<!\w)' + re.escape(p) + r'(?!\w)', text):
            bad.append('private_func')
    for nid in t['FAIL_TO_PASS']:
        tf = nid.split('::')[0]
        if nid in text or tf in text or Path(tf).name in text or re.search(r'(?<!\w)' + re.escape(nid.split('::')[-1].split('[')[0]) + r'(?!\w)', text):
            bad.append('test_ref')
    if re.search(r'\bline \d+|\.py:\d+', text):
        bad.append('line_no')
    if re.search(r'\b[\w/]+\.py\b', text):
        bad.append('py_path')
    if re.search(r'\b\w+\._\w+', text) or re.search(r'import _\w', text):
        bad.append('private_module')
    return bad


def main():
    p = ROOT / 'data/synth/tasks.jsonl'
    rows = [json.loads(l) for l in open(p)]
    stats, fails, kept = Counter(), Counter(), []
    dropped = []
    for t in rows:
        v0 = t.get('problem_statement_v0') or t['problem_statement']
        m = re.search(r'now fails with:\n\n```\n(.*?)\n```', v0, re.S)
        short = t['repo'].split('/')[1].lower()
        text = build(short, t['base_commit'], t['mutated_file'], t['mutated_function'], t['FAIL_TO_PASS'],
                     {t['FAIL_TO_PASS'][0]: m.group(1) if m else ''}, stats)
        t['problem_statement_v0'] = v0
        t['problem_statement'] = text
        bad = leak_check(text, t)
        t['issue_source'] = 'template_v1'
        t['issue_leak_flags'] = bad
        for b in set(bad):
            fails[b] += 1
        (dropped if bad else kept).append(t)
    out = ROOT / 'data/synth/tasks.jsonl'
    out.write_text(''.join(json.dumps(t) + '\n' for t in kept))
    (ROOT / 'data/synth/dropped_leaky.jsonl').write_text(''.join(json.dumps(t) + '\n' for t in dropped))
    print(json.dumps({'total': len(rows), 'kept': len(kept), 'dropped_leak': len(dropped), 'leak_flags': dict(fails),
                      'repro_stats': dict(stats)}, indent=1))


if __name__ == '__main__':
    main()
