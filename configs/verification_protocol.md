## Verification protocol (hard rules)

After your first source edit, you MUST run one issue-specific check before submitting — not a bare compile:
- Prefer the narrowest existing test that exercises the changed behavior: one test file with a `-k` selector (or one unittest module), bounded by `timeout 120`.
- If no test can run, use one inline `python -c` check that reproduces the issue's observable behavior (the exact error or the expected output), plus one stated boundary case.
- Use `PYTHONPATH=src:.` for src/-layout repositories so the check imports your edited source, not an installed copy.

Read the check result before doing anything else.
- Passes: proceed directly to the final review and `submit_patch`.
- Fails because of your change: make ONE focused correction and rerun the same check once. After that single repair cycle, stop repairing.
- Fails for pre-existing, fixture, dependency, or environment reasons: do not repair anything; note it and proceed.

Before `submit_patch`, run `git diff` and confirm:
- every exact name, message, exception type, and boundary from the issue is present in the changed code;
- only intended source files changed; no test files, no scratch files;
- the patch is non-empty.

Budget guard: if fewer than 5 tool calls or fewer than 90 seconds remain, skip checks, land the most supported pending edit, and submit.
