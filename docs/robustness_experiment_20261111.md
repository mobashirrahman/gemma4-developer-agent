# Robustness experiment, 11 November 2026

Use three paired arms; defer the paper, LoRA, weight edits and additional prompt arms.
OpenCode Go DeepSeek v4.1 Flash handles scoped audit/build work; parent reviews decisions
and verification. Provider exposes `opencode-go/deepseek-v4.1-flash`; revision `1017`
has not been independently confirmed.

## Completed CPU measurements

Fixed seed 20261111 selects 12 previously validated development tasks: four FastAPI,
four Rich, three Requests, one HTTPX. The existing heldout split is excluded.
Selection preceded new controls. See `experiments/robustness_20261111/manifest.json`.

Initial controls validated 11/12. `rich_3782` had six gold test failures with Pygments
2.21.0, while its source `poetry.lock` specifies 2.19.1. A separate environment using
the source lockfile version repaired the failures; existing environments were retained.
All twelve now pass gold and fail empty with behavioral failures, twice each (48
verifier runs). Tests, assertions and reference patches were not changed.

Reproduce with `.venv/bin/python scripts/run_robustness_controls.py`.
Raw before/after: `research/analysis/robustness_controls_20261111.json` and
`research/analysis/robustness_controls_repaired_20261111.json`.
These are CPU sandbox controls; the GPU notebook must revalidate its own environment.
They do not establish parity with a public notebook's reported 127/129 or hidden scoring.

The existing lexical ranker finds at least one gold file in top five on 9/12 tasks
and top ten on 11/12. Total pre-pass runtime is 3.74 seconds. Rankings use only
problem text and base snapshots; gold paths are inspected after ranking.
See `research/analysis/robustness_localization_20261111.json` for candidates and source hash.
This measures retrieval, not agent task resolution.

## Paired inference design

| Arm | Calls | Time | Change |
| --- | --- | --- | --- |
| baseline | 28 | 8 min | Exact incumbent files |
| localization_prepass | 28 | 8 min | Top ten lexical paths appended to task text |
| uncapped_calls | None | 6 min | Remove explicit prompt deadlines; remove tool/turn caps |

The localization arm is a host-side mechanism screen. A successful result still
requires a submission-compatible implementation and matched deployment test.
The uncapped arm measures the proposed budget policy as a package: the shorter
wall time and removal of prompt deadlines change along with the call cap.
Neither effect can be isolated from this comparison alone.

Revalidate every panel task before inference. Abort if any task is invalid;
do not silently shrink to Rich. Rotate arm order and start only complete task blocks.
Compare complete task pairs, per-repo results, discordant wins/losses, elapsed time,
tool counts and infrastructure errors. A one- or two-task difference is preliminary;
confirm on a larger fixed panel before selecting finals. Candidate selection may use
agent-visible tests only, never gold tests or patches.

## GPU status

No inference runs launched. Live quota at 20:15 UTC reports 11.59 quota-hours used,
20.40 reserved, 30 total and zero available. Preserve the raw quota response in
`research/analysis/robustness_quota_20261111.json`; reservations do not identify
running jobs or authorize cancelling existing work. Reported refresh: 14 November.
Do not launch more jobs until live quota is available.


## Prepared runner and local checks

Generate with `.venv/bin/python scripts/make_robustness_experiment.py`.
The private notebook is `notebooks/robustness_20261111/experiment.ipynb`.
It embeds per-task Pygments packages, checks all twelve controls before loading
vLLM, then rotates the three arms and saves complete paired records.
Other GPU sandbox dependency gaps remain subject to that gate; the repaired
CPU environment is not automatically reproduced by the official wheelhouse.

Local checks passed: notebook schema and code AST, all three agent compilations,
actual harness configuration with null tool/turn budgets and six-minute time cap,
ranker output parity on all twelve snapshots, and per-task dependency pins.
See `research/analysis/robustness_preflight_20261111.json`.
Full notebook execution and inference remain unmeasured.


## Live submission follow-up

User authorized packaging and submission. `scripts/build_robustness_submissions.py`
packages two candidates and passes compiler/archive checks. Six-minute arm submitted
as **58249896** on 11 November, initially pending. Its deployable config uses numeric
ceilings of 1,000 calls and 500 turns rather than YAML null, whose hosted-loader
semantics are unverified. This differs from the null-budget local screen.

Davis v19 is hash-verified and queued for the next allowed slot, waiting for no pending
submission. The detached queue checks every minute for up to 48 hours. Receipt and
PID: `outputs/robustness_20261111/submission_receipt.json`; progress log:
`outputs/robustness_20261111/davis_submission_queue.log`. It has not been submitted yet.
The host-side localization screen remains unsuitable for direct submission.
