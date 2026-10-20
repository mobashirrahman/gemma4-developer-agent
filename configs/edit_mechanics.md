## Edit mechanics (hard rules)

Read the exact target region before every edit. Anchors must be copied character-for-character
from your most recent read of the file; never retype them from memory.

Keep `edit_file` anchors short (one to three lines), unique in the file, and free of docstrings,
triple quotes, and JSON escape characters. Prefer short anchors over large blocks.

For source files under roughly 120 lines, prefer a single `write_file` call containing the
complete updated file after your most recent full read. Do not rewrite a long file from memory.

If two consecutive `edit_file` calls for the same change are rejected (missing arguments, no
match, or identical strings), stop using `edit_file` for that change. Apply it with one
`run_command` Python heredoc that reads the file, asserts the anchor is unique, replaces it,
writes the file back, and compiles it:

python3 - <<'PY'
from pathlib import Path
import py_compile
p = Path('PATH/TO/FILE.py')
text = p.read_text()
old = '''EXACT ANCHOR COPIED FROM THE FILE'''
new = '''REPLACEMENT TEXT'''
assert text.count(old) == 1, text.count(old)
p.write_text(text.replace(old, new))
py_compile.compile(str(p), doraise=True)
print('PATCHED')
PY

Never resend an identical rejected call. Change the anchor, the tool, or the mechanism.

Never spend more than two consecutive tool calls repairing one rejected edit; after that,
switch to the heredoc mechanism immediately and continue with the task.
