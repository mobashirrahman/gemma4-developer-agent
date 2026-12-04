# Small-model experiment week

The organizer's small-model leaderboard downloaded on 11 November has 861 teams,
with a leading public score of 0.12. Source:
https://www.kaggle.com/code/ryanholbrook/gemma-4-developer-agent-small-model-leaderboard
Raw CSV: `research/small_model_leaderboard/leaderboard.csv`.
This does not imply our local practice scores predict the public score.

The $10,000 bonus covers E2B and E4B, with an eligible submission among the team's
two selected finals. The deadline is 2 December, 23:59 UTC. Every agent in an
individual submission must use the same base variant. Source:
https://www.kaggle.com/competitions/gemma-4-developer-agent/overview/prizes

## Runs, in order

| Job | Model | Paired comparison | Purpose |
| --- | --- | --- | --- |
| 01 | E4B | Existing baseline vs compact workflow with six tools | Check whether a simpler interface helps |
| 02 | E2B | Same comparison | Establish a smaller-model alternative |
| 03 | E4B | Compact: 4096 vs 1024 reasoning tokens | Reduce reasoning overhead |
| 04 | E4B | Compact: 1024 vs zero reasoning tokens | Test direct tool execution |
| 05 | E4B | Compact 1024 vs short visible progress notes | Test persistence across tool calls |
| 06 | E4B | Compact 1024: six vs eight minutes | Measure whether extra time produces fixes |
| 07 | E4B | Baseline vs compact 1024 on six different tasks | Check transfer beyond the initial screen |

Jobs 01–06 share a six-task development panel: two Rich, two FastAPI, one Requests,
one HTTPX. Job 07 uses six different development tasks: two each Rich, FastAPI and
Requests. The only development HTTPX task is already in the initial panel.
The confirmation panel passed two gold and two empty controls for every task:
`research/analysis/small_model_confirmation_controls.json`.
The previously reserved heldout split is excluded.

The initial workflow comparison changes prompt, declared tools and budgets together;
it tests a practical package, not an isolated causal effect. Later comparisons change
one setting within the compact workflow. E4B receives most runs because the strategy
prioritizes its coding capacity; no inference result yet establishes it beats E2B.

## Resource and execution policy

Seven runs, each capped at two wall-clock hours on four L4s, reserve at most 28
Kaggle quota-hours using the account's observed 2x charging rate. They do not use
paid hardware. Each run is released one day after the preceding planned release,
and launches only after the previous run reaches a terminal state and its outputs
are collected. Quota or session limits can delay a run; no additional experiments
are launched after the seven-day window closes.

The queue must check live quota before every launch and keep enough for the full
job timeout. Existing unrelated notebooks and the Davis competition-submission queue
continue independently. This queue runs private experiments and records evidence;
it does not choose the two final competition submissions.

Each notebook prepares isolated dependency targets from the repaired CPU environment's
pinned requirements. Source imports precede installed packages, and Rich's Pygments
version comes from the corresponding source lockfile. The private wheelhouse supplies 85 checksum-verified Python 3.12 wheels, with notebook
internet disabled. These repairs require fresh controls in the actual notebook;
CPU validity is not a substitute for GPU-environment validation.

Every task must pass gold and fail empty behaviorally before model startup. An invalid
control aborts the whole run rather than reducing the panel to one repository.
Inference uses no gold patch, hidden test selector or reference outcome for decisions.
Arms rotate order, and a new task starts only with time for both arms.

Incomplete pairs and infrastructure errors remain explicit. One or two task gains on
six tasks are preliminary. The final screen confirms only the predeclared compact
1024-token candidate; it is not an adaptive confirmation of whichever arm wins.
No adapters, weight edits, parallel candidate selection or additional 31B arms are
scheduled in this quota allocation.


## Enabled schedule and evidence

The frozen plan is `experiments/small_model_week_plan.json`. Releases are daily at
20:52:52 UTC (21:52:52 Berlin), 11–17 November. New launches stop at
18 November 2026, 20:52:52 UTC. Job 01 was accepted as notebook version 1 on
11 November at 20:59 UTC:
https://www.kaggle.com/code/mdmobashirrahman/gemma-4-small-week-01

The user crontab checks every five minutes via `scripts/schedule_small_model_week.py`.
It survives this chat ending and process restarts while this host remains online.
After all jobs settle, the wrapper removes only its own cron entry. It retains the
original crontab in `outputs/small_model_week/crontab.before.txt` and preserves unrelated entries.

Live state: `outputs/small_model_week/state.json`; compact results:
`outputs/small_model_week/summary.json`; collected artifacts: `outputs/small_model_week/jobs/`.
Scheduler log: `outputs/small_model_week/scheduler.log`.
Restart manually with `.venv/bin/python scripts/schedule_small_model_week.py --tick`.
The frozen plan and notebook hashes must match; changed artifacts do not silently launch.

Validation passed: twelve queue tests covering serial collection, restart/ambiguous
pushes, explicit rejections, deadlines, quota, hash checks and failures; cron
preservation/cleanup checks; all seven notebook schemas/ASTs and agent compilations;
model identity and heldout exclusion; seven offline dependency installations on
Python 3.12. Six initial-panel tasks passed gold and empty controls using those
Python 3.12 targets: `research/analysis/small_model_offline_py312_controls.json`.
The private input dataset is verified private in `outputs/small_model_week/wheelhouse_receipt.json`.
The notebook repeats controls before inference. No local result is a public score.

Kaggle initially rejected online GPU setup. Rejected plans and states are archived
under `outputs/small_model_week/revisions/`; the accepted version uses offline wheels.
The queue now preserves structured API error details for future launch failures.

## Job 01 result (collected 14 November)

Kernel `gemma-4-small-week-01` completed. Its collected records show:

| Arm | Resolved | Tasks |
|---|---:|---:|
| E4B baseline | **2/6** | rich_3518, requests_6644 |
| E4B compact 4096 | **1/6** | fastapi_9555 |

Controls passed 6/6 gold and 6/6 empty. The compact workflow did not beat the
baseline on this six-task panel. Jobs 02–07 did not launch because the local
scheduler state remained at job 01 `RUNNING` while the kernel had already
completed; the state needs a manual reconcile before any further small-model
run. Do not treat this as a small-model leaderboard result.

Public E4B evidence is now consistent with this: six runs scored 0.05–0.08,
the v7 files scored 0.08 then 0.06 unchanged, and a public adapter solved 7/36
vs 8/36 locally while running 48% slower. E4B usually submits a wrong fix early
with most of its budget unused. The small-model top is 0.12. Treat the bonus as
a low-priority hedge unless a genuinely different E4B mechanism is tested.
