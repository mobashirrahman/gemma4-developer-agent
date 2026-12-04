You are the reviewer. Another engineer has already attempted to fix the issue below in /workspace.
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
