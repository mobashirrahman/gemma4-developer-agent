#!/usr/bin/env python3
"""Run one OpenCode teacher episode per (task, model), verify the patch, save raw events.

Per job: fresh workdir at base_commit -> OpenCode (`run --standalone --format json --thinking`) with only the
swegemma_* MCP tools (teacher/mcp_tools.py) -> git diff -> apply test_patch and run the tests touched by it.
Throttling (HTTP 429 / rate-limit / 5xx) is retried with exponential backoff and recorded. Nothing rotates
identity; a 403 from the free tier is recorded as `auth_403` and not retried.

  python teacher/run_task.py --tasks data/teacher_envs/validated.json --models opencode/glm-5.3-flash-free \
      --shard 0/1 --concurrency 2 --out data/teacher_runs/pilot
Only the repo, the data/ dirs it references and the `opencode` CLI are needed on another machine.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from teacher import common as c  # noqa: E402
from teacher.mcp_tools import _strip_protected  # noqa: E402

ROOT = c.ROOT
OPENCODE = os.environ.get('OPENCODE_BIN', str(Path.home() / '.opencode/bin/opencode'))
SYSTEM_MD = ROOT / 'agents/budget_fit/prompts/system.md'
THROTTLE_RE = re.compile(r'rate.?limit|too many requests|throttl|quota|overloaded|capacity|429|50[0234]\b', re.I)
BUILTIN_OK = set()          # no built-in tool is expected to be used


def system_prompt(max_calls: int, max_minutes: float) -> str:
    s = SYSTEM_MD.read_text()
    s = s.replace('## Budget: 28 tool calls, 8 minutes', f'## Budget: {max_calls} tool calls, {int(max_minutes)} minutes')
    s = s.replace('at most 28 tool calls and 8 minutes', f'at most {max_calls} tool calls and {int(max_minutes)} minutes')
    s = s.replace('## Budget:', '## Tool names\n- Your tools are exposed with a `swegemma_` prefix (for example `swegemma_read_file`, '
                  '`swegemma_edit_file`, `swegemma_run_command`, `swegemma_submit_patch`). Use only those. '
                  'Never use the built-in `read` tool.\n\n## Budget:', 1)
    s = s.rstrip('\n') + ('\n\n## No upstream knowledge\n- You have no knowledge of how this issue was fixed upstream. Do not recall or reference upstream PRs, '
                         'commits, or releases; derive the fix only from the code, tests and issue text you observe.\n')
    return s


def task_prompt(task: dict, max_calls: int, max_minutes: float) -> str:
    """Mirrors swegemma.harness.agent_runner's user prompt (sandbox testing enabled variant)."""
    parts = [f"You are evaluating a software engineering task for repository {task['repo']}.\n\n"
             f"Problem Statement:\n{task['problem_statement']}\n"]
    if (task.get('hints_text') or '').strip():
        parts.append(f"## Hints:\n{task['hints_text'].strip()}\n")
    parts.append('## Task Budget (Session terminates when any budget is exhausted)\n'
                 f'- Time allowance: {max_minutes} minutes\n- Tool calls allowance: {max_calls} calls\n')
    parts.append('## Execution Environment Rules\n- Single command timeout: 300 seconds (commands exceeding this fail without ending the session)\n'
                 '- Command output limit: 5000 characters\n- File view limit: 150 lines per read_file call\n'
                 '- File character limit: 10000 characters per read_file call\n'
                 '- Environment is offline (no network/PyPI access). All repository and test dependencies are ALREADY '
                 'pre-installed. Do NOT attempt to run pip install or download packages.\n')
    parts.append('\n'.join([
        '## Instructions:',
        '0. All source code is under `/workspace`. Do NOT search outside `/workspace` (e.g. `/usr/`, `/wheels/`, system site-packages). '
        'If imports fail, the issue is in the source code under `/workspace`, not in missing system packages.',
        '1. Analyze the problem statement and any provided hints carefully to identify all requested script paths, CLI subcommands, or Python modules.',
        '2. Inspect existing codebase conventions and test files before making edits.',
        '3. Verify your implementation using targeted tests or inline assertions before submitting.',
        '4. Call submit_patch only after your implementation is complete and verified.',
        '5. As your final action, you must return a text-only response reporting your completion to terminate the session.']))
    return '\n'.join(parts)


def RULES(wd: Path):
    return [{'action': '*', 'resource': '*', 'effect': 'deny'},
            {'action': 'swegemma_*', 'resource': '*', 'effect': 'allow'},
            {'action': 'read', 'resource': f'{wd}/*', 'effect': 'allow'}]


def write_config(wd: Path, task: dict, args, state: Path):
    mcp_cmd = [sys.executable, str(ROOT / 'teacher/mcp_tools.py'), '--workdir', str(wd),
               '--venv', str(c.env_dir(task)), '--state', str(state.resolve()),
               '--max-tool-calls', str(args.max_tool_calls), '--max-minutes', str(args.max_minutes)]
    for tf in c.test_files(task['test_patch']):
        mcp_cmd += ['--protect', tf]
    gk = c.graph_key(task)
    mcp_cmd += ['--task-key', gk] if gk else ['--no-graph']
    if args.mask_pytest:
        mcp_cmd.append('--mask-pytest')
    cfg = {
        '$schema': 'https://opencode.ai/config.json',
        'mcp': {'servers': {
            'swegemma': {'type': 'local', 'command': mcp_cmd, 'codemode': False,
                         'timeout': {'startup': 30000, 'catalog': 30000, 'execution': 420000}},
            # the user's global MCP servers are overridden off so only our tools exist
            **{k: {'type': 'local', 'command': ['true'], 'disabled': True} for k in ('arxiv', 'molecule', 'pubchem')}}},
        # deny everything, allow only our MCP tools. A blanket deny of the built-in `read` makes the free tier answer
        # 403 ("only within OpenCode"), so `read` stays enabled but only inside the task workdir; the prompt forbids
        # it and any trajectory that uses it is flagged (used_builtin) and excluded by convert.py.
        'permissions': RULES(wd),
        'agents': {'build': {'permissions': RULES(wd)}},
    }
    (wd / 'opencode.json').write_text(json.dumps(cfg, indent=1))
    (wd / 'AGENTS.md').write_text(system_prompt(args.max_tool_calls, args.max_minutes))
    with open(wd / '.git/info/exclude', 'a') as f:  # keep OpenCode files out of `git status` the teacher sees
        f.write('\nopencode.json\nAGENTS.md\n.opencode/\n')


def kill_group(p: subprocess.Popen):
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except Exception:  # noqa: BLE001
        p.kill()


def landlocked(cmd, wd: Path, jobdir: Path):
    """Run OpenCode itself under Landlock: whatever the permission rules do, the process (and the built-in tools it
    might still expose) can only read the task workdir, the tool/venv code and its own state dirs, and only write the
    workdir, its tmp, the job dir and OpenCode's own data dirs. data/mined (gold patches) is invisible."""
    home = Path.home()
    xdg = lambda k, d: os.environ.get(k) or str(home / d)  # noqa: E731
    rw = [str(wd), str(wd) + '.tmp', str(jobdir), '/dev', '/tmp', '/var/tmp', xdg('XDG_DATA_HOME', '.local/share'),
          xdg('XDG_STATE_HOME', '.local/state'), xdg('XDG_CACHE_HOME', '.cache'), str(home / '.opencode'),
          str(home / '.cache'), str(home / '.local')]
    ro = ['/usr', '/lib', '/lib64', '/bin', '/sbin', '/etc', '/proc', '/sys', '/run', xdg('XDG_CONFIG_HOME', '.config'),
          str(home / '.config'), str(home / '.gitconfig'), str(ROOT / 'teacher'), str(ROOT / 'data/teacher_envs'),
          str(ROOT / 'data/wheelhouse'), str(ROOT / 'data/competition/graphs'), str(ROOT / 'data/competition/embeddings'),
          os.environ.get('TMPDIR', '/tmp') + '/opencode']
    (wd.parent / (wd.name + '.tmp')).mkdir(exist_ok=True)
    argv = [sys.executable, str(ROOT / 'teacher/sandbox.py'), '--net-ok']
    for r in rw:
        argv += ['--rw', r]
    for r in ro:
        argv += ['--ro', r]
    return argv + ['--'] + cmd


def run_opencode(wd: Path, model: str, prompt: str, events_path: Path, args) -> dict:
    """One attempt. Streams events to events_path; returns summary incl. kill reasons and throttle markers."""
    env = dict(os.environ, OPENCODE_DISABLE_AUTOUPDATE='1', OPENCODE_DISABLE_CLAUDE_CODE='1', PWD=str(wd), INIT_CWD=str(wd))
    cmd = [OPENCODE, 'run', '--standalone', '--auto', '-m', model, '--format', 'json', '--thinking', prompt]
    cmd = landlocked(cmd, wd, events_path.parent)
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=wd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         errors='replace', start_new_session=True, stdin=subprocess.DEVNULL)
    err_buf: list[str] = []
    threading.Thread(target=lambda: err_buf.extend(p.stderr), daemon=True).start()
    info = {'killed': None, 'tool_use': 0, 'errors': []}
    done = threading.Event()

    def watchdog():
        while not done.wait(2):
            if time.time() - t0 > args.max_minutes * 60 + 30:
                info['killed'] = 'wall'
                kill_group(p)
                return
            if info['tool_use'] > args.max_tool_calls + 8:
                info['killed'] = 'tool_calls'
                kill_group(p)
                return
    threading.Thread(target=watchdog, daemon=True).start()
    with open(events_path, 'w') as out:
        for line in p.stdout:
            out.write(line)
            out.flush()
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if ev.get('type') == 'tool_use':
                info['tool_use'] += 1
            elif ev.get('type') == 'error':
                info['errors'].append(ev.get('error'))
    p.wait()
    done.set()
    kill_group(p)           # reap MCP server / stragglers
    info.update(wall=round(time.time() - t0, 1), rc=p.returncode, stderr_tail=''.join(err_buf)[-1500:])
    return info


def classify_errors(errors) -> str | None:
    for e in errors:
        txt = json.dumps(e)
        st = (e or {}).get('status') if isinstance(e, dict) else None
        if st == 403 or 'free tier' in txt.lower():
            return 'auth_403'
        if st in (429, 500, 502, 503, 504) or THROTTLE_RE.search(txt):
            return 'throttled'
    return 'error' if errors else None


def summarize_events(events_path: Path) -> dict:
    n = chars = think = 0
    builtin = []
    tok = {'input': 0, 'output': 0, 'reasoning': 0}
    names = {}
    steps = starts = 0
    for line in open(events_path):
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        part = ev.get('part') or {}
        t = ev.get('type')
        if t == 'reasoning':
            think += len(part.get('text') or '')
        elif t == 'tool_use':
            nm = part.get('tool', '')
            names[nm] = names.get(nm, 0) + 1
            if nm.startswith('swegemma_'):
                n += 1
            else:
                builtin.append(nm)
        elif t == 'step_start':
            starts += 1
        elif t == 'step_finish':
            steps += 1
            for k in tok:
                tok[k] += (part.get('tokens') or {}).get(k, 0) or 0
    return {'tool_calls': n, 'reasoning_chars': think, 'builtin_tools_used': builtin, 'tool_names': names,
            'llm_steps': steps, 'retry_steps': max(0, starts - steps), 'tokens': tok}


def git_patch(wd: Path) -> str:
    c.sh('git add -N .', cwd=wd)
    r = c.sh(['git', 'diff', '--binary', '_swegemma_baseline', '--', '.', ':(exclude)opencode.json',
               ':(exclude)AGENTS.md', ':(exclude).opencode'], cwd=wd)
    return _strip_protected(r.stdout, c.test_files(''))


def run_job(task: dict, f2p: list[str], model: str, args) -> dict:
    iid = task['instance_id']
    assert iid not in c.heldout_ids(), f'refusing held-out task {iid}'
    tag = model.split('/')[-1]
    jobdir = Path(args.out).resolve() / tag / iid
    done_marker = jobdir / 'result.json'
    if done_marker.exists() and not args.force:
        return json.loads(done_marker.read_text())
    if jobdir.exists():
        shutil.rmtree(jobdir)
    jobdir.mkdir(parents=True)
    rec = {'instance_id': iid, 'repo': c.repo_short(task), 'model': model, 'attempts': [], 'throttle_events': [],
           'f2p': f2p}
    wd = c.WORK / 'runs' / tag / iid
    prompt = task_prompt(task, args.max_tool_calls, args.max_minutes)
    (jobdir / 'prompt.txt').write_text(prompt)
    cause = None
    for attempt in range(args.max_attempts):
        c.make_workdir(task, wd)
        state = jobdir / f'state{attempt}.json'
        write_config(wd, task, args, state)
        ev_path = jobdir / f'events{attempt}.jsonl'
        info = run_opencode(wd, model, prompt, ev_path, args)
        summ = summarize_events(ev_path)
        err_kind = classify_errors(info['errors'])
        a = {'attempt': attempt, **{k: info[k] for k in ('wall', 'rc', 'killed')}, 'error_kind': err_kind,
             'errors': info['errors'][:3], 'stderr_tail': info['stderr_tail'][-400:], **summ}
        rec['attempts'].append(a)
        if err_kind == 'throttled' and summ['tool_calls'] == 0 or (err_kind == 'throttled' and info['rc'] != 0):
            wait = args.backoff * 2 ** attempt
            rec['throttle_events'].append({'attempt': attempt, 'waited_s': wait, 'error': info['errors'][:1]})
            time.sleep(wait)
            continue
        cause = err_kind
        break
    else:
        cause = 'throttled'
    rec.update(a)    # final attempt's stats at top level
    rec['wall_total'] = round(sum(x['wall'] for x in rec['attempts']), 1)
    patch = git_patch(wd)
    (jobdir / 'patch.diff').write_text(patch)
    rec['patch_chars'] = len(patch)
    try:
        st = json.loads(state.read_text())
        rec['submitted'] = st.get('patch_submitted', False)
        rec['mcp_calls'] = st.get('tool_calls_used')
    except Exception:  # noqa: BLE001
        rec['submitted'] = None
    resolved = False
    if patch.strip():
        v = c.verify_patch(task, patch, c.WORK / 'runs' / 'verify' / tag / iid)
        res = v.get('results', {})
        rec['verify'] = {k: v.get(k) for k in ('applied', 'test_patch_applied', 'exit_code', 'apply_error')}
        rec['verify']['output_tail'] = v.get('output', '')[-600:]
        rec['f2p_status'] = {k: res.get(k) for k in f2p}
        resolved = bool(v.get('applied')) and bool(f2p) and all(res.get(k) == 'passed' for k in f2p)
        if task.get('bug_patch'):   # synthetic: P2P must also still pass
            resolved = resolved and all(res.get(k) == 'passed' for k in v.get('p2p', []))
    rec['resolved'] = resolved
    rec['failure_cause'] = None if resolved else failure_cause(rec, cause)
    done_marker.write_text(json.dumps(rec, indent=1))
    shutil.rmtree(c.WORK / 'runs' / 'verify' / tag / iid, ignore_errors=True)
    print(f"[{model}] {iid} resolved={resolved} cause={rec['failure_cause']} calls={rec['tool_calls']} "
          f"wall={rec['wall_total']}s", flush=True)
    return rec


def failure_cause(rec: dict, err_kind) -> str:
    if err_kind in ('auth_403', 'throttled'):
        return err_kind
    if rec.get('killed') == 'wall':
        return 'wall_timeout'
    if rec.get('killed') == 'tool_calls':
        return 'tool_call_cap'
    if err_kind == 'error':
        return 'provider_error'
    if rec.get('builtin_tools_used'):
        return 'used_builtin_tool'
    if not rec.get('patch_chars'):
        return 'no_patch'
    v = rec.get('verify') or {}
    if not v.get('applied'):
        return 'patch_apply_failed'
    if v.get('exit_code') in (2, 4, 5, None) and not any(rec.get('f2p_status', {}).values()):
        return 'verify_setup_error'
    return 'tests_fail'


def load_jobs(path: str):
    ho = c.heldout_ids()
    if path.endswith('.jsonl'):     # synthetic tasks (bug_patch + F2P/P2P ids)
        ts = [json.loads(l) for l in open(path) if l.strip()]
        assert not any(t['instance_id'] in ho for t in ts), 'held-out task in job list'
        return [(t, c.synth_f2p(t)) for t in ts]
    pool = {**c.load_tasks(), **c.load_dev_tasks()}
    rows = json.load(open(path))
    jobs = [(pool[r['instance_id']], r['f2p']) for r in rows if r.get('valid')]
    assert not any(t['instance_id'] in ho for t, _ in jobs), 'held-out task in job list'
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', default='data/teacher_envs/validated.json')
    ap.add_argument('--ids', nargs='*')
    ap.add_argument('--models', nargs='+', default=['opencode/glm-5.3-flash-free', 'opencode/deepseek-v4.1-flash-free'])
    ap.add_argument('--out', default='data/teacher_runs/pilot')
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--concurrency', type=int, default=2)
    ap.add_argument('--max-minutes', type=float, default=20)
    ap.add_argument('--max-tool-calls', type=int, default=40)
    ap.add_argument('--max-attempts', type=int, default=4)
    ap.add_argument('--backoff', type=int, default=60, help='first throttle backoff seconds, doubled per attempt')
    ap.add_argument('--mask-pytest', action='store_true')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    jobs = load_jobs(args.tasks)
    if args.ids:
        jobs = [j for j in jobs if j[0]['instance_id'] in set(args.ids)]
    allj = [(t, f, m) for t, f in jobs for m in args.models]
    i, n = map(int, args.shard.split('/'))
    mine = [j for k, j in enumerate(allj) if k % n == i]
    print(f'{len(mine)} jobs (shard {args.shard})', flush=True)
    with ThreadPoolExecutor(args.concurrency) as ex:
        list(ex.map(lambda j: run_job(*j, args), mine))


if __name__ == '__main__':
    main()
