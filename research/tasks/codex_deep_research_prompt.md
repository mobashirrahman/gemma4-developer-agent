# Task: Deep-research optimization of an agent's instruction set (prompt, tool-calling, step design)

You are working in /scratch/mdra00001/gemma4-devagent. Treat the repository as read-only EXCEPT for the two output files listed at the end.

## Context

We compete in a Kaggle competition ("Gemma 4 Developer Agent"). Our "agent" is a declarative archive that the official scoring harness runs:
- `agent.yaml` — declares the tools the agent may call (fixed list, see below) and one model (`gemma-4-31b-it-qat-w4a16-ct`).
- `configs/sampling.yaml` — fixed generation settings (temperature 0.2, top_p 0.95, max_output_tokens 8192, thinking_budget 4096).
- `eval_config.yaml` — fixed budgets: 28 tool calls, 8 minutes wall clock, 80 turns, 240 s per command.
- `prompts/system.md` — the full instruction set for the model. THIS is the main artifact we are optimizing.

Task semantics: the agent gets one GitHub issue for one offline Python repository checkout at /workspace (no internet; dependencies preinstalled). It must change SOURCE code so that hidden tests — written from the issue text — pass. The final working tree is graded as-is; an unedited tree scores zero; individual tasks are all-or-nothing. The agent never sees the hidden tests. Score = fraction of tasks resolved.

Available tools (exact names): run_command, read_file, edit_file, write_file, get_status, submit_patch, get_code_neighbors, search_similar_code, get_code_subgraph. `get_status` reports remaining budget for free. `submit_patch` returns patch_size and files_changed. The three graph tools accept only exact fully-qualified symbol ids and are unreliable across harness builds; we have no measured evidence they help.

Hard rules enforced by the competition: never create/modify/delete test files (automatic failure); never run full test suites (they time out); never repair the environment; stay inside /workspace.

## Measured evidence you must ground your decisions in (verify against the artifacts)

1. With weaker prompts, ~38% of tasks never edit a source file, and none of those score. Edit-deadline wording cut that to ~12%, but mostly converted no-edits into wrong edits; solved count only moved 26 -> 30 of 69.
2. Among unsolved tasks that did edit, 42 of 51 edited a file the reference patch changes: they found the right place and still failed. Behavioral precision (exact names/messages/types/edge cases) and verification are the dominant remaining failure modes, not file discovery alone.
3. Malformed `edit_file` calls (missing/incorrect anchors) come in streaks of up to 8 consecutive rejections, wasting the call budget; recovery works when the agent switches mechanism (re-read; shorter anchor; heredoc patch that asserts a unique anchor).
4. Repos often have pre-existing test failures, missing fixtures, import errors; in `src/`-layout repos checks must set `PYTHONPATH=src:.` so imports hit the edited source rather than an installed copy.
5. FastAPI-style documentation-example tasks: fixes often belong in executable code under `docs_src/`.
6. Runtime: typical runs take 2-8 minutes; the call budget binds during repair loops; wasted calls are the main time sink.

Source artifacts to read:
- `data/competition/HARNESS_README.md` (official harness semantics; primary source of truth about tools/budgets/grading).
- `agents/budget_fit/prompts/system.md` (current baseline prompt; scores 0.18 public).
- `configs/optimized_prompt.md` (a first optimization draft by another model — GPT-6 Luna; critique and supersede it).
- `configs/development_prompt.md` and `configs/edit_mechanics.md` (two other internal prompt variants).
- Public SuperAgent protocol: extract `FILES['prompts/system.md']` from `research/notebooks/matterhorn3838__gemma-4-superagent/gemma-4-superagent.ipynb`.
- `research/analysis/trace_audit.json`, `research/analysis/localization_ablation_summary.json`, `research/analysis/localization_v2_summary.json`, `research/analysis/public_results_reanalysis.json`, `research/raw/optimized_prompt_provenance.json`, `docs/status_update_20261015.md`.
- Optionally a few example issues from `data/competition/tasks.jsonl` (public repositories) to calibrate issue-format variety.

## Your job

1. **Deep research (external + internal).** Use web browsing if available. Research best-known practices for: (a) system prompts for autonomous SWE agents (SWE-agent, OpenHands, Aider, Agentless, Claude-Code-style guidance, published prompt ablations); (b) tool-calling policies that reduce wasted/malformed calls; (c) verification strategies under hard call/time budgets without access to hidden tests; (d) prompt techniques for literal specification compliance (exact strings, types, edge cases). Cite sources in your notes; prefer evaluated evidence over folklore; note disagreements and uncertainty.
2. **Synthesize ONE final system prompt (v2)** that supersedes both our baseline and the GPT-6 Luna draft. Requirements:
   - Directly usable as `prompts/system.md`: plain text, ASCII, self-contained, ~800-1200 words, no placeholders, no mention of this optimization exercise, the competition, or external authors.
   - Explicit tool-calling policy per phase and per situation: which tool to call first and why; bounded reads; when to use edit_file vs write_file vs a heredoc fallback; anchor hygiene; exactly what to do after one/two rejected edits; when (if ever) a graph tool is justified, given the evidence against them.
   - Explicit step design across the 28-call budget (e.g. 1-8 locate/read, 9-12 edit, 13-20 verify/correct, 20+ no new exploration, final diff + submit), including failure branches: ambiguous issue text, empty search results, failing targeted test, failing edit, budget nearly exhausted.
   - Verification: at most two calls, targeted tests, `PYTHONPATH=src:.` for src layouts, ignore pre-existing failures, one focused repair maximum.
   - Hard rules restated: no test edits, no full suites, no environment repair, nothing outside /workspace, always land a non-empty source edit; hidden tests derive from the issue text; the tree is graded as-is.
   - Robust across repositories (including ones we have never seen); no overfitting to FastAPI/Rich/Requests; no dependence on helper scripts.
3. **Explain each structural choice** in your notes, mapped to the measured failure modes above, and include a compact step-map table (calls 1..28; typical bug / feature / docs_src cases; failure branches).
4. **Do NOT**: run training, submit anything, touch repository files other than the two outputs, or spend effort outside this task.

## Output files (create exactly these; leave everything else untouched)

1. `configs/optimized_prompt_v2.md` — the final system prompt only (no headers, no notes).
2. `research/raw/codex_prompt_optimization.md` — deep-research notes: sources cited, critique of the current drafts (baseline, GPT-6 Luna v1, SuperAgent, development, edit-mechanics), design rationale mapped to failure modes, the step map, and explicit uncertainties/limits.

End your run by listing both file paths and a 5-bullet summary.
