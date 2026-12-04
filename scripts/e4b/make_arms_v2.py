"""WP3 round 3 arms: fixes for testloop_shell's empty patches (18% of runs vs 7% for base).

Trace finding (round 2, d1-d2): most empty patches follow repeated `AssertionError: 0` from the exact-replace
heredoc (old text retyped from memory, the same call resent), then `submit_patch` on an empty diff with budget left.
The rest read, test and submit without editing.

  tls_lines: + empty-diff guard; after a failed assert, edit by line numbers instead of retyping text.
  tls_diag:  + empty-diff guard; the heredoc prints the real numbered lines when old is not found once.

  .venv/bin/python scripts/e4b/make_arms_v2.py
Copies agents/e4b_testloop_shell (left untouched: it is live ref 59061345).
"""
from __future__ import annotations

import shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'agents/e4b_testloop_shell'
MODEL = 'gemma-4-e4b-it-qat-w4a16-ct'
sys.path.insert(0, str(ROOT / 'scripts'))

OLD_SUBMIT = ("- Call `submit_patch` after that, even when the local check is red or you skipped it. "
              "A local green test is not the grader.\n")
GUARD = ("- Before `submit_patch`, run `git diff --stat`. If it lists no file and you have 3 or more tool calls left, "
         "do not submit: edit the most likely function now. An empty diff always scores zero; a plausible edit "
         "sometimes passes.\n"
         "- Then call `submit_patch`, even when the local check is red or you skipped it. "
         "A local green test is not the grader.\n")

FAIL_HDR = '## When an edit or command fails'

LINES_FAIL = """## When an edit or command fails
- If the assert fails, do not resend it and do not retype `old` from memory. Switch to editing by line number:
  1. Find the line: `grep -n 'distinctive text' path/to/file.py`
  2. Show the exact lines: `awk 'NR>=120 && NR<=140 {print NR": "$0}' path/to/file.py`
  3. Replace whole lines by number (first and last line inclusive):
```
python3 - <<'PYEOF'
from pathlib import Path
p = Path('path/to/file.py')
L = p.read_text().split('\\n')
a, b = 120, 124
print('REPLACED:', *L[a-1:b], sep='\\n')
L[a-1:b] = '''replacement lines, full indentation'''.split('\\n')
p.write_text('\\n'.join(L))
PYEOF
```
  4. Run `git diff` and check that only the intended lines changed.
- Two identical failures mean the approach is wrong. Never send the same call a third time.
"""

DIAG_PATTERN_OLD = """assert s.count(old) == 1, s.count(old)
p.write_text(s.replace(old, new, 1))
PYEOF
```"""
DIAG_PATTERN_NEW = """if s.count(old) == 1:
    p.write_text(s.replace(old, new, 1)); print('EDITED')
else:
    import difflib; L = s.splitlines(); k = old.strip().splitlines()[0].strip()
    i = max(range(len(L)), key=lambda j: difflib.SequenceMatcher(None, L[j].strip(), k).ratio())
    print('NOT EDITED, found', s.count(old), 'times. Real lines:')
    print('\\n'.join(f'{j+1}: {L[j]}' for j in range(max(0, i-3), min(len(L), i+9))))
PYEOF
```"""
DIAG_FAIL = """## When an edit or command fails
- If the output says `NOT EDITED`, do not resend it and do not retype `old` from memory. Copy one to three whole
  lines from the `Real lines` it printed (drop the `N: ` prefix, keep the indentation) as the new `old`, and retry once.
- Two identical failures mean the approach is wrong. Never send the same call a third time.
"""


def make(name: str) -> tuple[Path, str]:
    d = ROOT / 'agents' / f'e4b_{name}'
    if d.exists():
        shutil.rmtree(d)
    shutil.copytree(SRC, d)
    sp = d / 'prompts/system.md'
    s = sp.read_text()
    assert s.count(OLD_SUBMIT) == 1 and s.count(FAIL_HDR) == 1
    s = s.replace(OLD_SUBMIT, GUARD)
    return d, s


def main():
    from build_submission import validate
    made = []

    d, s = make('tls_lines')
    s = s[:s.index(FAIL_HDR)] + LINES_FAIL
    (d / 'prompts/system.md').write_text(s); made.append(d)

    d, s = make('tls_diag')
    assert s.count(DIAG_PATTERN_OLD) == 1
    s = s.replace(DIAG_PATTERN_OLD, DIAG_PATTERN_NEW)
    s = s.replace('which replaces one exact snippet and fails loudly if it is not found exactly once:',
                  'which replaces one exact snippet, or prints the real lines if it is not found exactly once:')
    s = s[:s.index(FAIL_HDR)] + DIAG_FAIL
    (d / 'prompts/system.md').write_text(s); made.append(d)

    for d in made:
        rep = validate(d)
        assert rep['models'] == [MODEL], rep
        print('ok', d.relative_to(ROOT))


if __name__ == '__main__':
    main()
