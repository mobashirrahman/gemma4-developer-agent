# E4B small-model prize: implementation plan (27 November – 2 December 2026)

Written 27 November 2026 for the implementing session. Read this whole file first.
Everything under "Facts" was checked in this repo or on Kaggle/Vast on 25–27 November.
Everything under "Unverified" is an assumption you must test before relying on it.

## 1. Goal

Win, or get as close as possible to, the **$10,000 Small Model Development bonus** of the Kaggle
competition `gemma-4-developer-agent`: highest private-set score with Gemma **E4B**
(`gemma-4-e4b-it-qat-w4a16-ct`) as the base model.

- Final deadline: **2 December 2026, 23:59 UTC**.
- The small-model entry must be **one of the team's two manually selected final submissions**.
  Kaggle's automatic selection picks the best public scores, which would be two 31B archives and
  would make us ineligible. The user must select the finals by hand (section 9).
- The 31B main track gets no further work. Its final is an existing archive.
- E2B is out of scope (0/24 in both arms of our paired test).

## 2. Hard constraints

| Constraint | Value |
|---|---|
| Rental budget | **$27 total (about €25), hard cap.** Vast.ai credit on 27 Nov: $12.30; the user must top up about $15 before it runs out. |
| Rental approval | The user stated the €25 ceiling but has **not yet given an explicit go to rent**. Ask once at the start of the session, then proceed without re-asking while under the cap. |
| Kaggle submissions | Each live submission is outward-facing. Get the user's go for the submission schedule in section 8 once; re-ask only if the schedule changes. |
| Kaggle limits | 1 submission per day, and only 1 PENDING at a time (HTTP 400 otherwise). Scoring takes 10–24 h. |
| Scorer | 4×L4, vLLM, 32,768-token context, 12 h for about 120 hidden tasks including about 35 s sandbox setup per task. Archive < 3 GiB unpacked. LoRA rank ≤ 128. |
| Secrets | Vast key is at `~/.config/vastai/vast_api_key`; Kaggle token is in `~/.kaggle/`. Never print, log, or commit either. |
| Other projects | `/scratch/mdra00001/CM4AI-AnVIL` is a different project. Read its scripts for reference only; do not modify anything there. |
| Git | Do not commit or push unless the user asks. |

**Per-task time cap rule:** every E4B candidate uses `max_time_minutes ≤ 5`. At 120 tasks,
`120 × (300 + 35) s = 11.2 h`, so the run fits in 12 h even if every task hits the cap.

## 3. Facts to build on

### Leaderboard (organizer notebook, run 24 Nov)

`ryanholbrook/gemma-4-developer-agent-small-model-leaderboard`: 1,419 teams. Top is **0.12** (2 teams),
then 0.10 (34), 0.08 (178), 0.06 (396). We are not on it. Score steps are about 0.024, which suggests
about 41 public tasks (inference, not confirmed): 0.12 is 5 solved, 0.10 is 4.

Refresh with:
`kaggle kernels output ryanholbrook/gemma-4-developer-agent-small-model-leaderboard -p <scratch dir>`

### Our E4B results so far

| Run | Result | Source |
|---|---|---|
| Prompt v1, 23 tasks | 1/23 (`fastapi_9425`) | `outputs/opus_ws/kaggle_e4b_base` |
| Prompt v2, 24 tasks | 1/24 (same task) | `outputs/opus_ws/kaggle_e4b_base_v2` |
| Prompt v3 (never-submit-empty, second-site check), 23 tasks | 1/23 (same task) | `outputs/opus_ws/kaggle_e4b_v3` |
| Six-task panel: baseline vs compact six-tool | 2/6 vs 1/6 | `docs/small_model_week_20261111.md` |

Across those three 23–24 task runs: median **68–78 s** and **9–11 tool calls** per task against a budget
of 480 s and 28 calls. **E4B is not time-bound; it submits a wrong fix early.**

Failure taxonomy of the 24 v2 attempts (`docs/e4b_weight_repair.md`):

| Outcome | Tasks |
|---|---:|
| Edited a reference file, tests still fail (often fewer files than the reference patch) | 13 |
| Edited other files | 5 |
| Every edit attempt failed, empty patch | 3 |
| An edit reported success but the submitted patch was empty | 2 |
| Resolved | 1 |

Known mechanical defect: the ADK `lite_llm` layer `json.dumps()`es tool results, so file contents reach the
model with `\"` and literal `\n`; E4B copies those escapes into `edit_file` arguments (P ≈ 0.96 at the probed
step). A single-layer weight edit saturated and did not fix it (`docs/e4b_weight_repair.md`,
`outputs/opus_ws/edit_bc_e4b/`).

Public evidence (`docs/public_code_review_20261114.md`): six public E4B runs scored 0.05–0.08; one identical
archive scored 0.08 then 0.06; a public E4B adapter solved 7/36 vs 8/36 locally and ran 48% slower.

### Assets already in the repo

| Asset | Path |
|---|---|
| E4B agent bundles | `agents/budget_fit_e4b`, `agents/lit_e4b_cf_think2k`, `agents/lit_e4b_cf_testloop`, `agents/small_week_01..07/*` |
| E4B archive builder | `scripts/build_e4b_submission.py` (validates with `scripts/build_submission.py:validate`) |
| Reference evaluation code | `notebooks/opus_ws_e4b-v3/experiment.ipynb` (controls, vLLM start, per-task loop, records) |
| Multi-arm analysis | `scripts/opus_ws/analyze_multiarm.py` |
| Validated task set | `research/analysis/validated_panel_v2.json` (114 validated, 15 excluded, 20 `heldout_eval`) |
| Repository folds | `research/analysis/repository_folds.json` |
| Competition data | `data/competition/` (snapshots 21 GB, graphs 403 MB, embeddings 447 MB, wheels 27 MB, `tasks.jsonl`) |
| Harness wheelhouse | `data/wheelhouse/` (41 wheels incl. `vllm`, `swegemma`, `adk_submission`, `google_adk`; Python 3.12 only) |
| E4B QAT checkpoint | `models/opus_ws/e4b_qat_v2/model.safetensors` (11.5 GB) |
| SFT data | `data/sft/teacher_pool/train.jsonl` (221 clean trajectories, 641 windows, 4.32 M tokens), `data/sft/v1`, `data/sft/swe_smith`, `data/sft/r2egym` |
| SFT builders | `scripts/build_teacher_pool.py`, `scripts/build_sft_v1.py`, `scripts/gemma_tools.py` |
| Trainer | `scripts/train_qlora.py` (hand-rolled LoRA, PEFT-format export, written for 31B NF4 on 4×L4) |
| Submission queue | `scripts/submission_queue.py`, `experiments/submission_queue_plan.json`, systemd unit `gemma-submission-queue.service` (plan expires 2 Dec 12:00 UTC, `max_submissions: 10`) |
| Vast reference scripts | `/scratch/mdra00001/CM4AI-AnVIL/scripts/vast_watch.py`, `vast_onstart.sh`, `remote_bootstrap.sh`, `v2_launch.sh` |

How the harness is driven without Docker (from the reference notebook): `swegemma.evaluate.Evaluator` with
`EvalConfig(..., sandbox='subprocess', ...)`, served by `adk_submission.VllmServer(VllmConfig(...))`, tasks from
`swegemma.models.load_tasks`. Kaggle used `tensor_parallel_size=4`; a single-GPU box needs `1`.

### Vast prices seen on 27 Nov (verified hosts, reliability > 0.98)

| Card | Type | $/h |
|---|---|---:|
| RTX PRO 5000 48 GB | interruptible | 0.24 |
| A40 48 GB | interruptible | 0.22–0.25 |
| RTX 3090 24 GB | on-demand | 0.27 |
| L4 22 GB | on-demand | 0.28 |

There is no `vastai` CLI on this machine. Use the REST API (`https://console.vast.ai/api/v0/`, Bearer key) or
install the CLI into a scratch venv.

## 4. Unverified assumptions (test in WP1 before relying on them)

1. The `subprocess` sandbox works on a Vast container the way it does in a Kaggle notebook.
2. The wheelhouse installs on a plain Python 3.12 + CUDA image. On Kaggle the wheels were installed with
   `--no-deps --force-reinstall` on top of an image that already had torch and other dependencies.
   Suggested approach: install the same `vllm` version from PyPI to pull dependencies, then force-reinstall
   the wheelhouse wheels with `--no-deps`.
3. Several tasks can be evaluated concurrently against one vLLM server without interfering (the CLI has
   `--concurrency`, see `data/competition/HARNESS_README.md` line ~629; the notebook runs one at a time).
4. Multi-agent types (`SequentialAgent`, `LoopAgent`, `AgentTool`) behave on the live scorer. The forum
   reports an ADK 1.36 `ParallelAgent` bug and several 0.00 scores from skill bundles
   (`docs/discussion_scan_20261020.md`). Do not use `ParallelAgent` or skills.
5. LoRA adapters load on E4B on the scorer's vLLM (open forum questions 753388 and 752239).
6. Results on one fast GPU transfer to 4×L4. This matters little for single-pass arms (E4B uses about 70 s
   of its budget) but matters for multi-attempt arms; those must be capped by tool calls and re-timed on L4.
7. The Kaggle handle of the unquantized E4B training checkpoint. The 31B one was
   `google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2`; confirm the E4B equivalent in
   organizer thread 748287 or with `kaggle models instances versions list`.

## 5. Work packages

Create new code under `scripts/e4b/` and new outputs under `outputs/e4b/`. Keep each script runnable alone.

### WP0 — Local preparation (no cost)

1. `scripts/e4b/vast.py`: thin REST client with `offers`, `rent`, `status`, `cost`, `destroy`. `rent` refuses
   any price above `--max-price` (default 0.35) and requires `--yes`.
2. `scripts/e4b/guard.py`: runs locally in a loop; reads accrued cost of our instances from the Vast API plus
   a local ledger `outputs/e4b/spend.json`; **destroys all our instances when the total reaches $27**, and
   warns at $20. Start it before the first rental and leave it running (systemd user unit or `nohup`).
3. `scripts/e4b/bootstrap.sh` (runs on the box): Python 3.12 venv, wheelhouse install, competition data and
   E4B checkpoint download through the Kaggle API, smoke test. Copy the Kaggle token to the box only for the
   download and delete it from the box afterwards.
4. `scripts/e4b/run_arms.py` (runs on the box): port of the reference notebook as a CLI.
   - Inputs: `--arms <dir>...`, `--tasks <json list>`, `--draws N`, `--concurrency K`, `--adapter <dir>` (optional).
   - One record per `(arm, draw, task)` appended to `records.jsonl`, plus patch and trace files.
   - **Resumable:** on start, skip every `(arm, draw, task)` already recorded. Interruptible boxes get stopped
     without notice.
   - Interleave arms per task (rotate order) so drift in server load does not favour one arm.
   - Record `resolved`, `patch_chars`, `tool_calls`, `duration_seconds`, edit-failure count, and whether the
     run ended by submit, cap, or error.
5. `scripts/e4b/sync.sh`: local loop that `rsync`s `records.jsonl`, patches and traces from the box every
   two minutes into `outputs/e4b/runs/<run id>/`.
6. `scripts/e4b/report.py`: per-arm resolved counts per draw, paired per-task table against the baseline,
   exact McNemar p-value on paired `(task, draw)` outcomes, per-repository breakdown, zero-patch rate, median
   duration and calls.

Acceptance: `vast.py offers` lists offers; `guard.py --dry-run` prints $0 spend; `run_arms.py --help` works;
`report.py` reproduces 1/23, 1/24, 1/23 from the three existing `records.json` files.

### WP1 — Box up and calibration (target: 3 hours, ≤ $1.50)

1. Rent one 48 GB interruptible card at ≤ $0.35/h with ≥ 100 GB disk and ≥ 8 CPU cores.
2. Run `bootstrap.sh`; smoke-test 3 tasks with `agents/budget_fit_e4b`.
3. Run gold and empty controls on all 129 tasks (CPU only). The **valid set** is every task where gold
   passes and empty fails. Save it as `outputs/e4b/valid_tasks.json` and compare with the 114 in
   `validated_panel_v2.json`; investigate if fewer than 90 survive.
4. Find the concurrency K that maximises tasks per hour without changing per-task behaviour: run the same
   12 tasks at K = 1, 4, 8 and compare duration, tool calls and outcomes.
5. Run the baseline for **3 draws** on the valid set. This is the noise floor and the reference for every gate.

**Stop rule:** if there are no valid baseline records after 3 hours or $1.50, destroy the box and retry once
on an on-demand RTX 3090. If that also fails, stop renting and fall back to section 10.

### WP2 — Live scorer check (today, no rental cost)

Submit `agents/budget_fit_e4b` as built by `scripts/build_e4b_submission.py`, after the user's go.
Purpose: confirm E4B scoring works for our archive format and get onto the small-model board.
Before submitting, read forum threads 752128 ("incorrect format" on E4B) and 758969 (zip carrying a second
agent) in `research/raw/discussions_20261114/`, and check the archive contains exactly one agent.

### WP3 — Prompt and structure screening (28–29 Nov, about $8)

Round 1: one draw of every arm on the valid set. Round 2: two more draws of the best three plus baseline.

Existing arms:

| Arm | Bundle |
|---|---|
| `base` | `agents/budget_fit_e4b` |
| `cf_think2k` | `agents/lit_e4b_cf_think2k` |
| `cf_testloop` | `agents/lit_e4b_cf_testloop` |
| `compact4096`, `compact1024`, `compact0` | from `agents/small_week_01`, `_03`, `_04` |

New arms to build (each attacks one measured failure; change one thing relative to `base`):

| Arm | Change | Failure it targets |
|---|---|---|
| `repro_first` | Must write a small script from the issue, see it fail, fix, see it pass, then run the nearest existing test file before `submit_patch`. Write the script inside `/workspace` (writes to `/tmp` are rejected by the harness) and delete it before submitting. | Wrong fix submitted after about 70 s (13 + 5 of 24) |
| `shell_edit` | No `edit_file`; edits go through `run_command` with a Python heredoc doing exact string replacement. | Empty patches from failed edits and escaped quotes (5 of 24) |
| `review_pass` | `SequentialAgent`: solver, then a reviewer with `include_contents: none` that receives the issue and `git diff`, looks for missed call sites and parallel implementations, extends the patch, and submits. | Right file, incomplete change (13 of 24) |
| `retry_loop` | `LoopAgent` with at most 3 iterations of `repro_first`; a new iteration starts only if the repro still fails, and starts from `git stash` of the previous attempt. | Uses the idle budget for further attempts |

All arms: `max_time_minutes ≤ 5`, `max_tool_calls` set explicitly, never submit an empty patch.
Every new bundle must pass `validate` from `scripts/build_submission.py` before it is run.

**Promotion gate** (against `base`, 3 draws each on the valid set):
- at least **+8 resolved in total** across the 3 draws, and
- exact McNemar p ≤ 0.10 on the paired outcomes, and
- the gain appears in at least two repositories, and
- no task hits a worst-case duration above 300 s.

If two arms pass, combine them into one bundle and run it for 3 draws as a new arm; do not ship an untested
combination.

### WP4 — LoRA for E4B (29–30 Nov, about $8)

Purpose: fix mechanics (unescaped edit arguments, valid tool calls, not quitting early), and transfer better
edit decisions from stronger trajectories.

1. **Serving check first.** Export a zero adapter and a deliberately nonzero adapter in the PEFT format that
   `scripts/train_qlora.py` writes, load both in vLLM on the box with the E4B QAT checkpoint, and confirm
   zero equals base and nonzero differs (the reference notebook's `official_probe` does this). Take module
   names and shapes from `outputs/e4b_weight_repair/source_data/module_shapes.json` after confirming it
   describes E4B (42 layers, hidden width 2,560).
2. **Data.** Rebuild the SFT set for E4B:
   - Source trajectories: `data/sft/teacher_pool` plus resolved E4B runs harvested from WP1 and WP3.
   - Render with the system prompt and tool declarations of the arm chosen in WP3.
   - Render tool results **exactly as E4B sees them at serving time** (JSON-escaped by `lite_llm`); take the
     format from real WP1 traces. Assistant `edit_file` arguments stay as correct, unescaped source text.
   - Loss only on assistant tokens (`train_spans`).
   - **Exclude all Rich tasks and all 20 `heldout_eval` tasks** from training.
3. **Train** on the unquantized E4B checkpoint. `train_qlora.py` assumes NF4 across 4 GPUs; on one 48 GB card
   E4B fits in bf16, so add a single-GPU bf16 path or pass a suitable `--gpu-weight-cap`. Start with rank 16,
   alpha 16, lr 1e-4, 2 epochs, 8,192-token windows. Train at most three variants (for example: teacher pool
   only; plus own successes; plus `swe_smith`/`r2egym` filtered samples).
4. **Evaluate** best prompt arm with and without the adapter, 3 draws, on Rich valid tasks plus
   `heldout_eval`. Report resolve counts, zero-patch rate, edit-failure rate and duration.

**Gate:** at least +5 resolved in total across the 3 draws on that held-out set, McNemar p ≤ 0.10, and
p95 task duration under 300 s with the adapter. Otherwise ship without an adapter.

### WP5 — Confirmation on 4×L4 (30 Nov – 1 Dec, no rental cost)

Run the leading candidate against `base` on a Kaggle 4×L4 notebook (generate from the pattern in
`scripts/make_experiment_notebook.py`; push with accelerator `NvidiaL4`, otherwise the kernel gets 2×T4).
Check `python scripts/check_status.py` for remaining weekly quota first. Purpose: real per-task durations and
cap-hit rate, not another resolve-rate estimate.

## 6. Schedule

| Date (UTC) | Rented box | Live Kaggle slot |
|---|---|---|
| 27 Nov | WP0, WP1 | WP2: `budget_fit_e4b` baseline |
| 28 Nov | WP3 round 1, start round 2 | Best round-1 single-agent arm |
| 29 Nov | WP3 round 2, WP4 serving check and training | A structural arm (`review_pass` or `retry_loop`) if it leads; otherwise an E4B + adapter load test |
| 30 Nov | WP4 evaluation | Leading candidate |
| 1 Dec | Extra draws of the leader; WP5 | Final candidate |
| 2 Dec | Box destroyed by 12:00 | Spare slot; finals selected by 20:00 |

Scoring latency can cost one or two of these slots; always keep the most informative candidate next in line.

## 7. Budget ledger

| Item | Hours at about $0.25 | Cost |
|---|---:|---:|
| WP1 setup and calibration | 6 | $1.50 |
| WP3 screening | 32 | $8 |
| WP4 training and evaluation | 32 | $8 |
| Extra draws of the leader | 10 | $2.50 |
| Storage, preemption waste, retries | — | $7 |
| **Cap** | | **$27** |

Update `outputs/e4b/spend.json` at every rent and destroy. Destroy the instance whenever no job is queued for
more than 30 minutes; a stopped interruptible instance still bills for storage.

## 8. Live submissions

- Build every archive with a script, record its SHA-256, and check it contains exactly one agent and only the
  E4B model name.
- Submit with `scripts/queue_submission.py` (waits for zero pending and an open slot), or add a candidate to
  `experiments/submission_queue_plan.json` for the running systemd queue. Check that plan's
  `max_submissions` and `expires_at` first.
- Record every submission and its score in `outputs/e4b/live_submissions.json`.
- A public score is a draw from about 41 tasks. Do not rank candidates by it; use it to confirm that scoring
  completed, that the run fit in 12 h, and that the score is not zero.

## 9. Final selection (user action, by 2 December 20:00 UTC)

- **Final A (small-model entry):** the E4B candidate that passed its gate; if none passed, the E4B archive
  with the best 3-draw local result, which may be `base`.
- **Final B (main track):** the Budget-Fit 31B archive, SHA `eb3d5ebf…`, public 0.20/0.18/0.15.

Tell the user exactly which two submission refs to tick on the Kaggle submissions page, and confirm afterwards
with `kaggle competitions submissions gemma-4-developer-agent` that both are selected if the API shows it.

## 10. Fallback without a rented box

If renting fails twice: use Kaggle 4×L4 quota for one `base` vs `repro_first` vs `shell_edit` run on the
24-task panel in `notebooks/opus_ws_e4b-v3/panel.json`, submit the better arm live, and select the best E4B
archive as Final A.

## 11. Reporting

Keep `docs/e4b_small_model_log.md` as a dated log: what ran, counts per arm and draw, gate decisions, spend
so far, and live scores. State failed runs and skipped steps plainly. At each gate, tell the user the result
and the next action in two or three sentences.
