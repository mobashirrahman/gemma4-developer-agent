"""Generate WP3 E4B arms from agents/budget_fit_e4b, one change each, and validate them.

  .venv/bin/python scripts/e4b/make_arms.py
Writes agents/e4b_<arm>/. The base bundle is left untouched (it matches live ref 59004262).
"""
from __future__ import annotations

import re, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'agents/budget_fit_e4b'
sys.path.insert(0, str(ROOT / 'scripts'))

REPRO = """### 3. Reproduce, Fix, Confirm (required)
- Before editing, write a short script `/workspace/_repro.py` that reproduces the issue from the problem statement
  (use the exact inputs, error strings, and expected values it gives). Run it with `python /workspace/_repro.py`
  and confirm it FAILS. Never write under `/tmp`; it is rejected.
- Make the fix. Rerun `_repro.py` and confirm it PASSES. If it still fails, your fix is wrong or incomplete:
  re-read the code path the script exercises and fix it again. Do not submit while the repro fails, unless
  you are out of budget.
- Then run the nearest existing test file for the code you changed (one file, e.g.
  `pytest tests/test_x.py -q -x`). Ignore failures that clearly predate your change.
- Delete the script with `rm /workspace/_repro.py` before `git diff --stat` and `submit_patch`.
- NEVER run bare `pytest`, `pytest .`, or full-repo test suites.
"""

SHELL_EDIT = """### 2. Implement the Solution Directly
- There is no `edit_file` tool. Make every edit to an existing file with `run_command` and this exact pattern,
  which replaces one exact snippet and fails loudly if it is not found exactly once:
```
python3 - <<'PYEOF'
from pathlib import Path
p = Path('path/to/file.py')
s = p.read_text()
old = '''exact lines copied from read_file'''
new = '''replacement lines'''
assert s.count(old) == 1, s.count(old)
p.write_text(s.replace(old, new, 1))
PYEOF
```
- Copy `old` as the real source text: real quotes and real line breaks, never `\\"` or `\\n` escape sequences
  from tool output. Include 2-4 lines of context so it is unique. If the assert fails, re-read the region and retry.
- **Never use `write_file` on an existing file.** It is only for creating new files.
- **Check for a second site before submitting.** Many issues are fixed in more than one place: a sibling branch
  of the same `if`, another backend, a mirrored helper, `docs_src/` alongside `docs/`, or a re-export in
  `__init__.py`. After your first edit, grep for the identifier you changed and fix every site with the same bug.
- Strictly adhere to specified error strings, exception types, HTTP status codes, and API signatures.
- For documentation code tasks (e.g. FastAPI), edit executable code under `docs_src/`.
"""

REVIEWER = """You are the reviewer. Another engineer has already attempted to fix the issue below in /workspace.
Your job is to make the patch complete and then submit it.

Issue:
{problem_description}

Steps (at most 10 tool calls):
1. Run `git diff` to see the current change. If it is empty, find the most likely file from the issue and make
   the minimal fix yourself with `edit_file`.
2. Look for what the change missed: grep for the changed function/identifier and for the error strings or
   names in the issue. Check sibling branches, other backends or implementations of the same logic,
   mirrored helpers, `docs_src/` copies, and re-exports. Fix every site that has the same bug with `edit_file`.
3. Never touch tests. Never use `write_file` on an existing file. Never revert a plausible fix.
4. Run `git diff --stat`, then call `submit_patch`. Never submit an empty patch.
"""


def copy_base(name: str) -> Path:
    dst = ROOT / 'agents' / f'e4b_{name}'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(BASE, dst)
    return dst


def section_replace(text: str, start: str, end: str, new: str) -> str:
    i, j = text.index(start), text.index(end)
    assert i < j
    return text[:i] + new + '\n' + text[j:]


def fix_budget_text(p: Path):
    s = p.read_text()
    p.write_text(s.replace('28 tool calls, 8 minutes', '28 tool calls, 5 minutes')
                  .replace('28 tool calls and 8 minutes', '28 tool calls and 5 minutes'))


def main():
    from build_submission import validate
    made = []

    d = copy_base('repro_first')
    sp = d / 'prompts/system.md'
    sp.write_text(section_replace(sp.read_text(), '### 3. Run Targeted Tests Only', '### 4. Verify the Diff', REPRO))
    fix_budget_text(sp); made.append(d)

    d = copy_base('shell_edit')
    sp = d / 'prompts/system.md'
    sp.write_text(section_replace(sp.read_text(), '### 2. Implement the Solution Directly', '### 3. Run Targeted Tests', SHELL_EDIT))
    ay = d / 'agent.yaml'
    ay.write_text(ay.read_text().replace('  - edit_file\n', ''))
    fix_budget_text(sp); made.append(d)

    # review_pass: SequentialAgent(solver = base prompt minus submit, reviewer with include_contents none)
    d = copy_base('review_pass')
    fix_budget_text(d / 'prompts/system.md')
    # submit_patch ends the whole episode (WP3 r1 trace: reviewer never ran), so the solver must not have it.
    solver_note = ('\n\n## Hand-off (overrides any instruction above about `submit_patch`)\n'
                   'You do NOT have `submit_patch`. A reviewer runs after you with the remaining budget and submits. '
                   'Use at most 16 tool calls: make your edit, run `git diff --stat`, then reply with one line '
                   'naming the files you changed and stop calling tools.\n')
    (d / 'prompts/system.md').write_text((d / 'prompts/system.md').read_text() + solver_note)
    (d / 'prompts/reviewer.md').write_text(REVIEWER)
    model = 'gemma-4-e4b-it-qat-w4a16-ct'
    (d / 'sub_agents').mkdir()
    solver = (d / 'agent.yaml').read_text().replace('name: swe_agent', 'name: solver')
    assert '  - submit_patch\n' in solver
    solver = solver.replace('  - submit_patch\n', '')
    (d / 'sub_agents/solver.yaml').write_text(solver.replace('!include prompts/', '!include ../prompts/')
                                              .replace('!include configs/', '!include ../configs/'))
    (d / 'sub_agents/reviewer.yaml').write_text(
        f'name: reviewer\nmodel: {model}\ninstruction: !include ../prompts/reviewer.md\ninclude_contents: none\n'
        'tools:\n  - run_command\n  - read_file\n  - edit_file\n  - get_status\n  - submit_patch\n'
        'generate_content_config: !include ../configs/sampling.yaml\n')
    (d / 'agent.yaml').write_text('name: swe_agent\nagent_class: SequentialAgent\nsub_agents:\n'
                                  '  - config_path: sub_agents/solver.yaml\n  - config_path: sub_agents/reviewer.yaml\n')
    made.append(d)

    # Existing plan arms re-capped at 5 minutes (only the time cap and the prompt's budget text change).
    for name, src in [('cf_think2k', 'lit_e4b_cf_think2k'), ('cf_testloop', 'lit_e4b_cf_testloop'),
                      ('compact4096', 'small_week_01/compact4096'), ('compact1024', 'small_week_03/compact1024'),
                      ('compact0', 'small_week_04/compact0')]:
        d = ROOT / 'agents' / f'e4b_{name}'
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(ROOT / 'agents' / src, d)
        ec = d / 'eval_config.yaml'
        s = ec.read_text()
        assert s.count('max_time_minutes:') == 1, ec
        ec.write_text(re.sub(r'max_time_minutes: *\d+', 'max_time_minutes: 5', s))
        sp = d / 'prompts/system.md'
        sp.write_text(re.sub(r'\b[678] minutes\b', '5 minutes', sp.read_text()))
        made.append(d)

    # testloop_shell: cf_testloop (round-1 leader) with shell_edit's edit method (round 1: zero edit failures).
    d = ROOT / 'agents/e4b_testloop_shell'
    if d.exists():
        shutil.rmtree(d)
    shutil.copytree(ROOT / 'agents/e4b_cf_testloop', d)
    sp = d / 'prompts/system.md'
    s = sp.read_text()
    old_edit = ("- Prefer `edit_file`. `old_string` must match the file exactly, including indentation. Change the "
                "smallest span that implements the contract.\n")
    new_edit = ("- There is no `edit_file` tool. Edit existing files with `run_command` and this exact pattern, which "
                "replaces one exact snippet and fails loudly if it is not found exactly once:\n"
                "```\npython3 - <<'PYEOF'\nfrom pathlib import Path\np = Path('path/to/file.py')\ns = p.read_text()\n"
                "old = '''exact lines copied from read_file'''\nnew = '''replacement lines'''\n"
                "assert s.count(old) == 1, s.count(old)\np.write_text(s.replace(old, new, 1))\nPYEOF\n```\n"
                "  Include 2-4 lines of context so `old` is unique. Change the smallest span that implements the contract.\n"
                "- Never use `write_file` on an existing file.\n")
    old_fail = s[s.index('## When an edit or command fails'):]
    new_fail = ("## When an edit or command fails\n"
                "- If the assert fails, do not resend it. Read the exact lines with `read_file`, then retry with a "
                "shorter `old` of one to three whole lines copied from that output.\n"
                "- Two identical failures mean the approach is wrong. Restate the contract in three lines, choose a "
                "different location, and never send the same call a third time.\n")
    assert s.count(old_edit) == 1 and s.count('Prefer `edit_file`') == 1
    sp.write_text(s.replace(old_edit, new_edit).replace(old_fail, new_fail)
                  .replace('in `old_string` or `new_string`', 'in `old` or `new`'))
    ay = d / 'agent.yaml'
    assert '  - edit_file\n' in ay.read_text()
    ay.write_text(ay.read_text().replace('  - edit_file\n', ''))
    made.append(d)

    for d in made:
        rep = validate(d)
        assert rep['models'] == [model], rep
        print('ok', d.relative_to(ROOT), rep.get('models'))


if __name__ == '__main__':
    main()
