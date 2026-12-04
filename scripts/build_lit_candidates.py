"""Build the 15 November literature-driven queue candidates.

Parents (all public, Apache-2.0):
  CF = kashyapsinhgohil/contract-first-gemma-4-scorecard (3,240-char contract-first prompt, 6 tools)
  PS = hanifnoerrofiq/patchsmith-gemma-4-developer-agent (exp021 archive via denpugovkin)
  DV = davis0178/gemma-4-agent-baseline v19

Every variant is one named change (or a stated combination) on a parent, compiled with
the official adk-submission compiler. Nothing here is scored.

Usage: .venv/bin/python scripts/build_lit_candidates.py --kashyap-zip <path to original zip>
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from build_submission import package  # noqa: E402

CF_URL = 'https://www.kaggle.com/code/kashyapsinhgohil/contract-first-gemma-4-scorecard'
PS_URL = 'https://www.kaggle.com/code/hanifnoerrofiq/patchsmith-gemma-4-developer-agent'
DV_URL = 'https://www.kaggle.com/code/davis0178/gemma-4-agent-baseline'

SIX_TOOLS = ['run_command', 'read_file', 'edit_file', 'write_file', 'get_status', 'submit_patch']


def sub(text, old, new):
    assert text.count(old) == 1, (text.count(old), old[:60])
    return text.replace(old, new)


def agent_yaml(name='swe_agent', model='gemma-4-31b-it-qat-w4a16-ct', tools=SIX_TOOLS, description=None):
    lines = [f'name: {name}', f'model: {model}']
    if description:
        lines.append(f'description: {description}')
    lines += ['instruction: !include prompts/system.md', 'tools:']
    lines += [f'  - {t}' for t in tools]
    lines.append('generate_content_config: !include configs/sampling.yaml')
    return '\n'.join(lines) + '\n'


def sampling(temperature=0.2, max_output=8192, thinking=4096):
    return (f'temperature: {temperature}\ntop_p: 0.95\nmax_output_tokens: {max_output}\n'
            f'thinking_config:\n  thinking_budget: {thinking}\n  include_thoughts: true\n')


def eval_cfg(timeout=60, calls=28, minutes=7, turns=80):
    return (f'evaluation:\n  timeout_seconds: {timeout}\n  max_tool_calls: {calls}\n'
            f'  max_time_minutes: {minutes}\n  max_turns: {turns}\n')


# ---- prompt blocks -------------------------------------------------------
SIBLING = (
    "- Before leaving the edit, run one `git grep -n` for the function, parameter or message you changed. "
    "If a sibling does the same job (sync and async variants, a parallel class, a second code path, an "
    "`__init__` export, a registry or dispatch table), give it the same change. A fix applied to one of "
    "two twins fails the hidden tests.\n")

EVIDENCE = (
    "- The issue often leaves out names the hidden tests check. Make your first tool call collect them: "
    "`git grep -n -e 'NAME_ONE' -e 'NAME_TWO' | head -40`, with the issue's two or three most specific "
    "identifiers. Existing tests, docs and sibling implementations in that output show the expected "
    "parameter names, messages and return shapes; match them exactly.\n"
    "- If the issue is one or two sentences and names no symbol, find the nearest existing feature of the "
    "same kind and mirror its names, signature and registration.\n")

RECOVERY = (
    "\n## When an edit or command fails\n"
    "- If `edit_file` reports no match, do not resend it. Read the exact lines with `read_file`, then retry "
    "with a shorter `old_string` of one to three whole lines copied from that output.\n"
    "- If the text contains quotes, backslashes or backticks and the edit fails once, switch method: in "
    "`run_command` use `python3 - <<'PY'` to read the file, assert the old text occurs exactly once, "
    "replace it and write the file back.\n"
    "- Two identical failures mean the approach is wrong. Restate the contract in three lines, choose a "
    "different location or method, and never send the same call a third time.\n")

FINALIZE = (
    "- Before submitting, run one command: `git status --short && git diff --stat && git diff --name-only "
    "--diff-filter=AM -- '*.py' | xargs -r python -m py_compile`. Revert any test, `conftest.py` or config "
    "path with `git checkout -- <path>`, delete your scratch files, and fix any syntax error it reports. "
    "If the source diff is empty you have fixed nothing: make the edit now.\n")

STATUS = (
    "- `get_status` and `submit_patch` do not use up tool calls. Call `get_status` right after your first "
    "edit and again near call 20, and plan the remaining steps from what it reports.\n")

ESCAPES = (
    "- Tool results show file text in escaped form: `\\\"` in a result is a plain `\"` in the file and "
    "`\\n` is a line break. Never put a backslash before a quote in `old_string` or `new_string` unless "
    "the file itself has one.\n")

TESTLOOP_OLD = (
    "- If that check fails with an assertion about the behavior you changed, apply one `edit_file` using "
    "the assertion text, then stop testing.\n")
TESTLOOP_NEW = (
    "- If that check fails with an assertion about the behavior you changed, read the assertion text, "
    "correct the edit and run the same check again. You have spare budget: repeat this up to three times, "
    "changing the fix each time. Stop testing after the third round or at tool call 22.\n")

CF_TAIL = ("- If the diff contains a test path, run `git checkout --` on that path and call `submit_patch` again.\n")
CF_EDIT_HEAD = "## 3. Edit by tool call 12\n"
CF_CONTRACT_HEAD = "## 2. Locate in a few reads\n"


def cf_variants(cf):
    """Return {variant: (files, eval limits, credit line)} for CF-derived arms."""
    cf7 = sub(cf, '28 tool calls and 8 minutes', '28 tool calls and 7 minutes')

    def with_sibling(p):
        return sub(p, '- FastAPI documentation tasks', SIBLING + '- FastAPI documentation tasks')

    def with_evidence(p):
        return sub(p, '\n' + CF_CONTRACT_HEAD, EVIDENCE + '\n' + CF_CONTRACT_HEAD)

    def with_recovery(p):
        return p.rstrip('\n') + '\n' + RECOVERY

    def with_finalize(p):
        return sub(p, CF_TAIL, FINALIZE + CF_TAIL)

    def with_edit8(p):
        p = sub(p, CF_EDIT_HEAD, '## 3. Edit by tool call 8\n')
        p = sub(p, 'By your 12th tool call', 'By your 8th tool call')
        p = sub(p, 'after 12 calls almost never succeed.',
                'after 8 calls almost never succeed. Keep the last 4 tool calls for the check, one repair '
                'and the diff review.')
        return p

    def with_status(p):
        return sub(p, CF_TAIL, STATUS + CF_TAIL)

    shell = cf7
    shell = sub(shell, 'Open only the matching region with `read_file`, at most 120 lines (`start_line` and `end_line`).',
                "Open only the matching region with `sed -n 'START,ENDp' path` in `run_command`, at most 120 lines.")
    shell = sub(shell, '- Prefer `edit_file`. `old_string` must match the file exactly, including indentation.',
                "- Edit through `run_command` with `python3 - <<'PY'`: read the file, assert the old text "
                "occurs exactly once, replace it and write the file back. Copy the old text exactly, "
                "including indentation.")
    shell = sub(shell, 'apply one `edit_file` using the assertion text', 'apply one more edit using the assertion text')
    shell = sub(shell, 'When either limit hits, the working tree is graded as it is.',
                'When either limit hits, the working tree is graded as it is. Only `run_command`, '
                '`get_status` and `submit_patch` exist; any other tool name wastes the turn.')

    combo = with_finalize(with_recovery(with_evidence(with_sibling(with_edit8(cf7)))))

    y = agent_yaml()
    out = {
        'lit_cf_60s_7min': (cf7, y, sampling(), eval_cfg(),
                            'contract-first prompt unchanged except the stated cap; 60 s commands, 7 min'),
        'lit_cf_sibling_7min': (with_sibling(cf7), y, sampling(), eval_cfg(),
                                'adds a sibling/co-change conformance rule'),
        'lit_cf_evidence_7min': (with_evidence(cf7), y, sampling(), eval_cfg(),
                                 'adds a first-call evidence grep for unstated contract names'),
        'lit_cf_recovery_7min': (with_recovery(cf7), y, sampling(), eval_cfg(),
                                 'adds edit-failure recovery and a loop breaker'),
        'lit_cf_finalize_7min': (with_finalize(cf7), y, sampling(), eval_cfg(),
                                 'adds a one-command finalize check (diff, compile, revert tests)'),
        'lit_cf_edit8_7min': (with_edit8(cf7), y, sampling(), eval_cfg(),
                              'moves the edit deadline from call 12 to call 8 with a 4-call reserve'),
        'lit_cf_status_7min': (with_status(cf7), y, sampling(), eval_cfg(),
                               'adds two get_status checkpoints'),
        'lit_cf_16k_7min': (cf7, y, sampling(max_output=16384), eval_cfg(),
                            'max_output_tokens 16384 only'),
        'lit_cf_think2k_7min': (cf7, y, sampling(thinking=2048), eval_cfg(),
                                'thinking_budget 2048 only'),
        'lit_cf_calls34_think2k_7min': (sub(cf7, '28 tool calls', '34 tool calls'), y, sampling(thinking=2048),
                                        eval_cfg(calls=34), '34 calls with thinking_budget 2048, same 7 min cap'),
        'lit_cf_temp0_7min': (cf7, y, sampling(temperature=0.0), eval_cfg(), 'temperature 0.0 only'),
        'lit_cf_shell_only_7min': (shell, agent_yaml(tools=['run_command', 'get_status', 'submit_patch']),
                                   sampling(), eval_cfg(),
                                   'single-string shell actions only (run_command, get_status, submit_patch)'),
        'lit_cf_combo_7min': (combo, y, sampling(), eval_cfg(),
                              'combines edit-by-8, sibling, evidence, recovery and finalize rules'),
    }
    # Small-model track (E4B). Six tools, no graph tools, thinking 2048.
    e4b = agent_yaml(model='gemma-4-e4b-it-qat-w4a16-ct')
    e4b_base = sub(cf7, '- Prefer `edit_file`.', ESCAPES + '- Prefer `edit_file`.')
    out['lit_e4b_cf_think2k'] = (e4b_base, e4b, sampling(thinking=2048), eval_cfg(),
                                 'E4B small-model track: contract-first, six tools, escape rule, thinking 2048')
    out['lit_e4b_cf_testloop'] = (with_recovery(sub(e4b_base, TESTLOOP_OLD, TESTLOOP_NEW)), e4b,
                                  sampling(thinking=2048), eval_cfg(),
                                  'E4B small-model track: as lit_e4b_cf_think2k plus a three-round test-feedback '
                                  'loop and edit recovery')
    return {k: ({'agent.yaml': v[1], 'configs/sampling.yaml': v[2], 'eval_config.yaml': v[3],
                 'prompts/system.md': v[0]}, CF_URL, v[4]) for k, v in out.items()}


def other_variants():
    ps = (ROOT / 'agents/rich_patchsmith60_7min/prompts/system.md').read_text()
    ps_yaml = (ROOT / 'agents/rich_patchsmith60_7min/agent.yaml').read_text()
    hybrid = sub(ps, '\n\n## Find the cause',
                 '\n\nThe hidden grader applies your git diff to a fresh repository and runs its own tests. '
                 'An empty diff scores zero. A correct source diff scores the task even if your local check '
                 'was red or you never ran one.\n\n## Find the cause')
    hybrid = sub(hybrid, 'Submit once the focused check supports the completed repair; do not spend the remaining allowance polishing.',
                 'Call submit_patch once the edit is complete, even when the local check is red or was skipped; '
                 'a local check is not the grader. Do not spend the remaining allowance polishing. If get_status '
                 'shows less than 90 seconds remaining, call submit_patch immediately.')
    ps_ev = sub(ps, ' Follow exact paths or symbols in the issue.',
                ' Follow exact paths or symbols in the issue. The issue often leaves out names the hidden tests '
                'check: existing tests, docs and sibling implementations show the expected parameter names, '
                'messages and return shapes, so include them in your first search and match them exactly.')
    dv = (ROOT / 'agents/robustness_davis_v19/prompts/system.md').read_text()
    dv7 = sub(dv, '28 tool calls and 8 minutes', '28 tool calls and 7 minutes')
    return {
        'lit_ps_cf_submit_7min': ({'agent.yaml': ps_yaml, 'configs/sampling.yaml': sampling(),
                                   'eval_config.yaml': eval_cfg(), 'prompts/system.md': hybrid}, PS_URL,
                                  'Patchsmith plus the contract-first grading paragraph, submit-when-red and '
                                  'the under-90-seconds rule'),
        'lit_ps_evidence_7min': ({'agent.yaml': ps_yaml, 'configs/sampling.yaml': sampling(),
                                  'eval_config.yaml': eval_cfg(), 'prompts/system.md': ps_ev}, PS_URL,
                                 'Patchsmith plus the unstated-contract evidence rule'),
        'lit_davis_60s_7min': ({'agent.yaml': agent_yaml(), 'configs/sampling.yaml': sampling(),
                                'eval_config.yaml': eval_cfg(), 'prompts/system.md': dv7}, DV_URL,
                               'Davis v19 prompt with 60 s commands and a 7 min cap'),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kashyap-zip', required=True, type=Path)
    args = ap.parse_args()
    raw = args.kashyap_zip.read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        cf = z.read('prompts/system.md').decode()
    assert len(cf) == 3240, len(cf)

    built = {}
    variants = {**cf_variants(cf), **other_variants()}
    for name, (files, url, change) in variants.items():
        archive, report = package(files, name)
        out = archive.parent
        report.update({'source': url, 'change': change, 'prompt_chars': len(files['prompts/system.md']),
                       'public_score_evidence': 'unscored'})
        (out / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
        (out / 'CREDITS.md').write_text(f'# Credits\n\n- Parent: [{url.split("/")[-1]}]({url}), Apache-2.0.\n'
                                        f'- This variant: {change}. Unscored.\n')
        built[name] = {'sha256': report['sha256'], 'prompt_chars': report['prompt_chars'], 'change': change}

    # Exact public archive, byte for byte.
    out = ROOT / 'submissions/lit_cf_kashyap_exact'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'submission.zip').write_bytes(raw)
    (out / 'CREDITS.md').write_text(f'# Credits\n\n- Exact archive embedded in [{CF_URL.split("/")[-1]}]({CF_URL}), '
                                    'Apache-2.0. Unmodified bytes.\n')
    digest = hashlib.sha256(raw).hexdigest()
    (out / 'validation.json').write_text(json.dumps({'sha256': digest, 'bytes': len(raw), 'source': CF_URL,
                                                     'change': 'none (exact public archive)'}, indent=2) + '\n')
    built['lit_cf_kashyap_exact'] = {'sha256': digest, 'prompt_chars': 3240, 'change': 'exact public archive, 8 min / 240 s'}
    (ROOT / 'experiments/lit_candidates_20261115.json').write_text(json.dumps(built, indent=1) + '\n')
    print(json.dumps(built, indent=1))


if __name__ == '__main__':
    main()
