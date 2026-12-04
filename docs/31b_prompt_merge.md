# 31B prompt merge: analysing the 0.22 submission

5 November 2026.

## What we compared

`flexonafft/gemma-4-budget-aware-coding-agent-v2` (Igor Zharov), public leaderboard
0.22, rank 25 of 4,774, 30 submissions. Our entry is rank 212 at 0.20 with 5
submissions.

Scoring is PASS/FAIL per issue and the public split is about 60 tasks
(`data-description.md`: ~120 tasks, evenly split). **So 0.20 versus 0.22 is
roughly one task.** Our own bit-identical archive scored 0.18 (57085975) and then
0.20 (57440472), so the same swing has already happened to us from noise alone.
The gap is not established; the strategy is still worth reading because it
converges with what our traces independently found.

Their notebook states the candidate is unscored, and it was last updated
13 October while their last submission was 2 November. The 0.22 likely came from
a later variant of this approach, so this is a prompt comparison, not an artefact
comparison.

## What they changed

Model, sampling, tool list and eval limits are identical to ours (31B, temperature
0.2, top-p 0.95, 8192 output, thinking 4096, 28 calls, 8 minutes, 80 turns). They
assert this in the notebook. **The only variable is the 7.1 k-char system prompt**
against our 4.7 k.

Four differences plausibly matter:

1. **A working third-attempt edit path.** After two failed exact matches they
   switch to one inline Python heredoc that asserts the old text occurs exactly
   once before replacing. We removed our escalation path in prompt v2 without
   replacing it, and measured the cost: `edit_blocked` went 2 to 3 and
   successful-but-unsubmitted edits went 1 to 2 on the E4B panel.
2. **The issue is the specification.** "The hidden tests were written from the
   issue text, so the exact names, messages, types and behaviours in the issue are
   the specification." Step 1 is to enumerate those literals with no tool call.
   This targets the comprehension failures behind our `wrong_file` bucket.
3. **Batched search and ranged reads.** Independent greps go into one
   `run_command`; reads use `sed -n` line ranges, about 40 lines per region and at
   most three regions per call. In a 28-call budget that buys editing calls.
4. **Feature tasks.** Find the closest existing sibling and copy its pattern
   including `__all__`, option lists, dispatch tables and imports. Our prompt only
   describes bug fixing.

## What we shipped

`submissions/budget_fit_31b_merged/submission.zip`, SHA-256 `5b198e37…4a6687`,
3,923 bytes, `gemma-4-31b-it-qat-w4a16-ct`, no adapter.

Agent files are the exact scored Budget-Fit config; the build script asserts the
three non-prompt files against their recorded hashes. Only `prompts/system.md`
changes, to the public budget-aware prompt plus three guards from our traces:

- never `write_file` an existing file (hard limits);
- `git diff --stat`/`--numstat` in the final check, with a >40-net-line truncation
  abort and `git checkout -- <path>` recovery — same single call they already use;
- never revert a plausible fix to submit an empty patch.

Attribution is in `CREDITS.md`. Rebuild with
`.venv/bin/python scripts/build_31b_merged_submission.py`.

## v4: reproduction discipline (built, launch queued)

Their strongest transferable mechanism is the self-written repro: `write /tmp/repro.py`
→ run it → fix → rerun it. It turns the dominant `right file, wrong change` failure
into something with a pass/fail signal inside the task, which no prompt we have
used so far provides. v4 adds it to the merged prompt, plus two smaller things:

- after the first edit, grep the changed identifier and fix a mirrored helper,
  sibling branch, `docs_src/` counterpart or `__init__` re-export in the same patch;
- output hygiene: `--tb=short --no-header`, `tail -25`, never print a whole file.

Files: `configs/31b_system_prompt_v4.md` (8,123 bytes). Configs:
`configs/ws_31b_panel_{baseline,v4}.json`, both built from the scored Budget-Fit
agent files so only the prompt differs; the baseline config's prompt hash matches
the scored archive.

Test: 31B on the same 24-task panel, baseline arm only, two runs — `opus_ws_31b-base`
and `opus_ws_31b-v4`. Launch is queued behind the account's two-session GPU limit
(`scripts/queue_kernel_push.py`); the other agent's E4B repair run currently holds
a slot.

## Control arm

`submissions/budget_fit_31b_theirs/submission.zip`, SHA-256 `91ab8a0c…61e69`,
3,712 bytes: the same Budget-Fit agent config with the public prompt **verbatim**,
none of our three guards. Submitting merged then control separates the prompt's
effect from submission noise, and attributes any difference to the guards rather
than to the prompt itself. The four comparable arms are therefore: 0.20 baseline
(own prompt), this control (their prompt), merged (their prompt + guards), and the
earlier SuperAgent/SuperAgent-protocol submissions at 0.10.

Both archives are queued in order through `scripts/queue_submission.py`; the chain
log is `outputs/submit_chain.log`.

## Status

Compiled and validated with the official compiler. **Not yet submitted:**
`numAllowedNow` is 0 because submission `58011540` has been `PENDING` since 05:47
UTC today, roughly six hours. `scripts/queue_submission.py` is watching and will
submit when the slot frees. The E4B archive remains built and ready at
`submissions/budget_fit_e4b/` for the small-model prize once this slot is used.

Expected effect: one to three tasks. That is the difference between rank 212 and
the top 20 at this granularity, so it is worth the slot, but a single score will
not distinguish it from noise. Two submissions on this prompt, or a re-run of the
baseline, would be needed to make a claim.
