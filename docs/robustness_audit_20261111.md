# Robustness audit — 2026-11-11

Scope: static/code audit only. No GPU job, submission, or external message was launched.
Evidence is from the local workspace; claims not reproducible from these files are marked **unverified**.

## 1. Tool signatures and array arguments

The only harness tool with an array-typed argument is `get_code_subgraph(nodes: list[str])`.

- `research/harness_source/swegemma/tools/graph.py:292-294` — core function takes `nodes: list[str]`.
- `research/harness_source/swegemma/tools/graph.py:468-481` — ADK-facing wrapper `get_code_subgraph_tool(nodes: list[str])`; this is the schema source for the agent.
- `research/harness_source/swegemma/tools/graph.py:324-347` — defensive coercion: a string starting with `[` is `json.loads`-ed; otherwise a single string is split on commas and stripped of brackets/quotes.
- `research/harness_source/swegemma/tools/__init__.py:34-46` — all nine tools registered; the other eight use only `str`/`int`/`bool`/`None` arguments (`workspace.py:297-343`, `graph.py:424-466`, `execution.py:148-179`).
- `agents/localize_v1/agent.yaml:4-13` declares `get_code_subgraph`; model `gemma-4-31b-it-qat-w4a16-ct` at line 2; prompt/config includes at lines 3 and 14.

Trace evidence: across 1,140 trace JSONs under `outputs/**/traces/`, the tool-call counts are
`run_command 4001, read_file 2877, edit_file 1415, submit_patch 509, write_file 431, get_status 54, search_similar_code 12, get_code_neighbors 5, git_diff 1` — **zero `get_code_subgraph` calls**. `git_diff` is not in the official nine-tool registry, so at least one trace source uses a different scaffold. Therefore the array path has no end-to-end evidence in this workspace.

### Reported gemma4 parser bracket hang

The serving config enables `tool_call_parser='gemma4'` and `reasoning_parser='gemma4'`:
`scripts/opus_ws/remote_multiarm.py:123-126` and `scripts/opus_ws/remote_paired.py:164-167`. The wheelhouse pins `vllm-0.19.1` (`data/wheelhouse/`) and the runbook records a locally patched vLLM that skips `vision_embedder` weights (`docs/runbook.md:30`).

**Assessment: unverified.** No parser source was extracted here, no reproduction was run, and no trace contains a `get_code_subgraph` call or a parser/bracket error. The Python/ADK side tolerates both a JSON array and a bracketed string, but that does not establish that the vLLM gemma4 tool-call parser survives `[` inside arguments. Actionable preflight: one synthetic request with `nodes: ["a","b"]` against the actual served model/parser before spending GPU quota; record raw parser output and elapsed time.

## 2. Parallel-candidate feasibility

- Isolation: each `Evaluator` constructs its own `SubprocessManager` (`research/harness_source/swegemma/evaluate.py:60-77`). `SubprocessManager.start()` creates a per-instance `swegemma_sandbox_*` directory with separate `workspace/`, `tmp/`, `wheels/`, and a fresh venv (`research/harness_source/swegemma/sandbox/subprocess.py:311-414`); `stop()`/`cleanup_all()` remove it (`subprocess.py`, same class). This is filesystem/venv isolation, **not** a security container when `sandbox='subprocess'` is used (`remote_multiarm.py:72`, `remote_paired.py:85`).
- Host-package leak: the sandbox venv is created with `system_site_packages=True` and writes `_host_env.pth` pointing at host `site-packages` (`subprocess.py:393-400`). Parallel arms share the host Python package surface; a per-arm package pin is not isolated unless the venv installs over it.
- Cleanup: current scripts call `ev.docker.cleanup_all()` in `finally` after controls and after every inference arm (`remote_multiarm.py:118,142`; `remote_paired.py:158,192`). An `Evaluator` is constructed per arm per task, so cleanup is per-call and leaves no reusable warm sandbox.
- Concurrency in current code: `run_sync()` explicitly uses a one-worker `ThreadPoolExecutor` (`remote_multiarm.py:64-66`; `remote_paired.py:77-79`), so arms/tasks are **sequential** today. The underlying `Evaluator.run()` supports `config.concurrency` with an `asyncio.Semaphore` (`evaluate.py:419,597-613`), but the remote scripts call `evaluate_task` directly and bypass that path.
- To parallelize safely: create one `Evaluator` (own `SubprocessManager`) per concurrent worker, share the already-started vLLM `ModelRegistry`, never share `results_dir`/trace output dirs, and expect heavy CPU/RAM/disk cost: every worker builds a venv and may install task dependencies. No code-level global lock prevents oversubscription; model-side continuous batching has no quota/rate guard here.
- Practical blocker: GPU quota is zero (below), and wall-clock caps in the scripts (`TIME_CAP`, line 42/131 and 42/183) are per-session, not per-arm. Parallelism improves utilization of a fixed model server but does not reduce task time budgets or total GPU hours.

## 3. Repaired all-repo evaluator path and validated mask

Repaired CPU control path: `scripts/run_robustness_controls.py`.

- `:14` loads `experiments/robustness_20261111/manifest.json` (12 tasks: 4 FastAPI, 4 Rich, 3 Requests, 1 HTTPX; "No heldout tasks", `manifest.json`).
- `:24-41` repairs Rich by reading `pygments` from each task's base-commit `poetry.lock` and building a task-specific venv under `data/task_envs/robustness_rich_pygments_<version>`.
- `:52-54` monkey-patches `build_task_envs.recipe`/`build_env` so the screen uses those pinned environments; `:56-57` runs four threads, two runs per task.
- Result `research/analysis/robustness_controls_repaired_20261111.json`: `valid: true`, 12/12 rows valid, 12/12 with `gold_exits == [0,0]` and 12/12 with `empty_exits == [1,1]`; scope is explicitly CPU development controls, not GPU inference or leaderboard scoring (`:63`).

Recorded Rich pins are **Pygments 2.18.0 (`rich_3518`), 2.16.1 (`rich_3278`, `rich_2943`), and 2.19.1 (`rich_3782`)**. The repaired screen uses each task’s source lockfile. The initially failing `rich_3782` is the task repaired by 2.19.1.

Validated GPU task masks: `remote_multiarm.py:111-121` runs gold and empty patches through `evaluation_only` and writes `fixed_task_mask.json` only when gold resolves and empty does not. Existing masks:
- `outputs/opus_ws/kaggle_31b_v5/all/opus_ws/fixed_task_mask.json` — 24 tasks.
- `outputs/e4b_weight_repair_quarter/opus_ws/fixed_task_mask.json` — 24 tasks (same set, includes `rich_3782`).
- `outputs/opus_ws/kaggle_v2/opus_ws/fixed_task_mask.json` — 23 tasks (missing `rich_3782`).

These are historical 31B/E4B GPU-control masks, not the new 12-task CPU panel. The 12-task robustness panel validates environments only; it must not be presented as a GPU-validated inference mask without running the gold/empty control on the scorer.

## 4. GPU launch and quota mechanism

- Launch surface: `kaggle kernels push -p <notebook> --accelerator NvidiaL4 --timeout 7200` from `docs/runbook.md:50-56`; notebooks assert 4 CUDA devices (`remote_multiarm.py:108`, `remote_paired.py:149`) and start vLLM with `tensor_parallel_size=4` (`remote_multiarm.py:125`, `remote_paired.py:166`).
- Current quota evidence `research/analysis/robustness_quota_20261111.json`: checked `2026-11-11T20:15:23Z`, total 30.0 h, used 11.589 h, reserved 20.398 h, **available 0 h**; raw response gives refresh `2026-11-14T00:00:00Z`. Used+reserved exceeds total, so do not infer a running job from the arithmetic; preserve the raw response.
- Consequence: no GPU launch is currently admissible. Retry after a fresh quota check shows allowance available, including if existing reservations release before the reset. This audit did not run `scripts/check_status.py`.

## 5. Submission builder and localize_v1

`scripts/build_submission.py`: extracts the `FILES` literal from the credited notebook (`:21-34`), compiles with placeholder tools/models (`:37-52`), asserts the exact baseline SHA `eb3d5…` for `budget_fit` (`:14,77-78`), and always packages both `budget_fit` and `development` (`:127-134`). Compilation cannot establish inference quality or score (`:52`). Any candidate must not rely on the exact-SHA assertion unless it intentionally rebuilds the baseline.

`agents/localize_v1/` is an untracked 31B agent variant (`agent.yaml` model and nine tools, `eval_config.yaml` 240 s / 28 calls / 8 min / 80 turns). It has no local run evidence in this audit; treat as a proposed arm, not a validated candidate.

## 6. Test-selector access constraints

Selectors and test patches live on the verification side: `research/harness_source/swegemma/harness/verification.py:268-305` takes `fail_to_pass`, `pass_to_pass`, and `test_patch`; `:538-548` resets test/config files to baseline before verification; `:554-571` applies the test patch; `:621-629` selects pytest targets from `task.test_files` or the test patch. `agent_runner.py:1052` adds test files to protected paths. This supports the runbook rule (`docs/runbook.md:42`) that tests/source must not be edited to force a pass.

**Constraint:** a candidate sees the problem statement and repo, not the FAIL_TO_PASS/PASS_TO_PASS selectors; it cannot legally target hidden tests. Any localization arm must rank from the problem statement and base snapshot. This audit did not find selector text injected into the agent prompt, but did not exhaustively inspect every prompt template.

## 7. Actionable blockers

1. **Quota:** 0 available GPU hours; re-check allowance after reservations release or the 2026-11-14 refresh.
2. **Parser preflight:** no evidence that `nodes: list[str]` works through the actual gemma4 parser; run a one-call synthetic test before a panel. The hang claim remains unverified.
3. **Mask mismatch:** distinguish the 24-task GPU-control mask from the 12-task CPU robustness panel; `kaggle_v2` is 23 tasks. Re-run gold/empty controls on GPU for any new panel.
4. **Parallelism:** current remote runners are sequential. Parallel candidates require independent Evaluators, disjoint result/trace dirs, and monitoring for venv/install CPU-RAM-disk contention; `sandbox='subprocess'` is not a security boundary and leaks host site-packages.
5. **Evidence hygiene:** cite per-task Pygments pins (2.16.1, 2.18.0, 2.19.1), rather than one version for every Rich task.
6. **Model identity:** visible identifier is `gemma-4-31b-it-qat-w4a16-ct`, mounted at `.../gemma-4/other/<MODEL_NAME>/2` (`remote_multiarm.py:37-41`); no revision/hash is visible. For this worker session the configured model is `opencode-go/deepseek-v4.1-flash`; the "1017" revision is **not confirmed** by any visible artifact.
