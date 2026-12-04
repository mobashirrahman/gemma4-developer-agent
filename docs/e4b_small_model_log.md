# E4B small-model log

Plan: `docs/e4b_small_model_plan_20261127.md`. Compute moved from Vast to Colab Pro (27 Nov).

## 27 Nov 2026

- **Compute:** Colab Pro via `google-colab-cli` 0.8.0 (scratch venv, headless two-step OAuth, file keyring).
  Balance 200 compute units. L4, A100, G4: "Service Unavailable"; H100: not entitled; T4 obtained
  (Python 3.13, 2 vCPU, 12 GB RAM, 1.24 units/h) and released unused. `scripts/e4b/colab_grab.sh` polls
  for L4/A100 every 10 min for 12 h; log `outputs/e4b/colab_grab.log`.
- **WP2 live submission:** `budget_fit_e4b` rebuilt with `max_time_minutes: 5` (was 8; plan rule ≤ 5),
  4 files, one agent, model `gemma-4-e4b-it-qat-w4a16-ct`. SHA-256 `5d518e1b…e0d9`. Submitted 13:46 UTC,
  ref **59004262**, pending. Recorded in `outputs/e4b/live_submissions.json`.
  Note: the old 31B systemd queue (`gemma-submission-queue.service`) is still active; it has not submitted
  since 23 Nov.
- **WP0 scripts:** `scripts/e4b/run_arms.py` (resumable, arms rotated per task, concurrency, controls mode),
  `bootstrap.sh` (Py 3.12 venv via uv, Kaggle downloads, wheelhouse over PyPI vllm deps),
  `colab_box.sh` (push/token/bootstrap/sync/stop), `report.py` (per-draw counts, paired McNemar,
  per-repo). `report.py` reproduces 1/23, 1/24, 1/23 on the three legacy records. `run_arms.py` and
  `bootstrap.sh` are untested until a GPU session exists. Unverified: Kaggle API download of the
  E4B model handle `google/gemma-4/other/gemma-4-e4b-it-qat-w4a16-ct/2`.
- **WP1 box (15:35 UTC):** poller got an L4 (12 vCPU, 52 GB RAM, 2.33 units/h). Bootstrap: competition data
  22 min, wheelhouse 1 min, E4B checkpoint via Kaggle API worked (8 min). torch 2.10.0+cu128, vllm 0.19.1.
- **Smoke (3 tasks, base, K=3):** pipeline works end to end. 0/3 resolved (fastapi_9425 86 s/9 calls,
  fastapi_14306 192 s/16, rich_3470 187 s/20), all ended by submit.
- **Controls, first attempt: gold failed on 129/129** — harness setup fault, not tasks. Causes and fixes:
  1. Subprocess sandbox venvs were built from system python3.12 without ensurepip → `apt install python3.12-venv`.
  2. The subprocess sandbox skips test-dependency setup entirely (on Kaggle the image happened to provide
     compatible packages). Task wheels are cp313 (scorer image is `python:3.13-slim`).
     `bootstrap.sh` now builds a clean uv-managed CPython 3.13 with the Dockerfile.sandbox tools, the
     highest cp313-compatible version of each task wheel, and the imp/telnetlib shims.
     `run_arms.py` builds every sandbox venv from it, stops `_host_env.pth` leaking the harness's own
     3.12 site-packages, and runs the official `sandbox/setup.py --fast-path` per sandbox.
  3. Highest-version wheels break version-pinned repos (fastapi at `starlette<0.49` vs starlette 1.6.0).
     The public harness does the same dedup, so this is a guess at what the scorer does differently.
     `scripts/e4b/sandbox_resolve.py` replaces a base package only when its version violates the repo's
     own constraint (pytest and plugins excluded, as in the harness's `skip_base_pkgs`).
  Gold now passes on fastapi_9425, fastapi_14306, rich_3470, rich_4075, httpx_3672, requests_6644, requests_7309.
  4. The public wheel set (124 wheels) lacks test packages the scorer must have: python-multipart,
     pytest-httpbin, inline-snapshot, dirty-equals (+ other fastapi test deps added from PyPI to the base).
- **Valid set: 109 tasks** (fastapi 60, rich 39, requests 9, httpx 1) → `outputs/e4b/valid_tasks.json`.
  108 overlap the 114 of `validated_panel_v2.json`; lost fastapi_14186, rich_3472/3486/3782/4070/4079
  (rich_4070 shows highlight-output differences, likely Pygments version); gained rich_4006.
  Gold fails 18 (12 also excluded before); empty passes fastapi_14077, fastapi_14851.
- **Concurrency test** (12 tasks, `scripts/e4b/conc12.json`, base): 0/12 resolved at every K, all ended by submit.
  | K | median agent s | tasks ≥ 300 s (cap) | median calls | wall for 12 |
  |---|---|---|---|---|
  | 8 | 276 | 4 | 14 | 739 s |
  | 4 | 169 | 0 (rich_3772 hung command, 540 s) | 12 | 962 s |
  | 1 | 142 | 0 (rich_3772 again, 611 s) | 11 | 2237 s |
  K=8 pushes a third of tasks into the 5-minute cap, so it changes behaviour. **K=4 chosen**: modest slowdown
  vs K=1, 2.3× throughput. Most patches are non-empty and fail tests (exit 1); a few collection errors (exit 2).
- **WP1 baseline launched (18:50 UTC):** base × 3 draws × 109 tasks at K=4 → `/content/e4b/out/base3`
  (`scripts/e4b/base3_run.sh`). Expected about 7 h.
- Ref 59004262 still PENDING at 18:50 UTC.
- **WP1 baseline result (done 22:45 UTC, about 4 h):** base solved **45/327 (13.8%)**, per draw 14, 13, 18 of 109.
  Per repo: fastapi 19/180, requests 15/27, rich 11/117, httpx 0/3. Tasks by draws solved: 0 → 87, 1 → 8, 2 → 5,
  3 → 9. The 13 tasks solved in 1–2 draws are in `outputs/e4b/base3_flaky.json`. Median 152 s, 10 calls,
  zero-patch 7%, no edit failures. Ref 59004262 still PENDING at 22:46.
- **WP3 round 1 launched (22:48 UTC):** 8 arms × 109 × 1 draw at K=4 → `/content/e4b/out/wp3r1`
  (`scripts/e4b/wp3r1_run.sh`); base comes from base3. `make_arms.py` now also writes 5-minute copies of
  cf_think2k, cf_testloop and compact4096/1024/0 (only the time cap and the prompt's budget text change; the
  originals had 6–7 min). All 8 bundles validate. retry_loop is still deferred. Expected about 11 h.
- Spend: about 17 units of 200 (L4 since 15:35).

## 28 Nov 2026

- **Trace bug:** `run_arms.py` saved `str(SessionTrace)` instead of the trace, so traces from base3 and the
  first 38 wp3r1 records are lost, and their `edit_failures = 0` is meaningless (now reported as unknown).
  Scores, durations and call counts are unaffected. Fixed with `SessionTrace.to_dict()` (ATIF); edit failures
  are counted with an escape-tolerant regex. With real traces, edit failures run 0–8 per task (the escape pathology).
- **review_pass was invalid in its first form:** the solver's `submit_patch` ends the whole episode, so the
  reviewer never ran. The solver no longer has `submit_patch` and hands off with a one-line reply. The
  review_pass records were dropped and the arm is being rerun inside wp3r1 (other arms resumed, not rerun).
- Restart mishaps (no data impact): a `pkill -f` pattern matched its own SSH command, and a second
  vLLM server survived one restart; it was killed by PID.
- **WP3 round 1, partial (762/872 at 08:30 UTC), on about 95 tasks/arm where base averages 13.7:** cf_testloop 19,
  cf_think2k 15, shell_edit 14 (0 edit failures), repro_first 13, review_pass 13 (reviewer now runs; no new
  solves), compact4096 12, compact1024 10, compact0 9. The compact arms are dropped.
- **Old 31B queue stopped and disabled** at the user's go (`systemctl --user enable --now
  gemma-submission-queue.service` restores it).
- **Built `e4b_testloop_shell`:** cf_testloop with shell_edit's heredoc editing and no `edit_file`; validates.
  `scripts/e4b/wp3r2_run.sh` resumes wp3r1 to 3 draws for cf_testloop, cf_think2k, shell_edit and testloop_shell.
- **No idle GPU:** `scripts/e4b/chain_r2.sh` waits for round 1, syncs, pushes, launches round 2, syncs again and then
  stops the Colab session (after a successful sync; data on the box is lost, re-bootstrap is about 35 min). Spot
  check 08:40: GPU 100 % busy, one vLLM server. Balance 160.5 units.
- **Verification timeout 300 → 120 s from round 2:** at 09:24 all 4 slots sat in hung `pytest` verification of
  agent patches (GPU 0 %). Base3 had 8/327 such timeouts (rich_3480/3772/4006). Gold setup+verify is at most 50 s
  on every valid task, so outcomes are unchanged; it frees about 3–4 % of GPU time.
- Ref 59004262 still PENDING at 08:30 UTC 28 Nov (about 19 h). While it is pending, Kaggle rejects new submissions.
- **Box lost at about 15:35 UTC 28 Nov:** Colab ended the session at its 24 h lifetime, mid-round 2. The last sync was
  13:04 UTC (1157 records: round 1 complete; cf_testloop, cf_think2k, shell_edit, testloop_shell d1 at 44 tasks;
  testloop_shell d0 complete). About 2.5 h of round-2 runs were lost. The old chain waited on a dead session (GPU use 0).
  Balance 144.2 units.
- **Round 2b** (`scripts/e4b/chain_r2b.sh`, `wp3r2b_run.sh`): new L4, re-bootstrap, saved records restored so
  completed runs are skipped, then cf_testloop and testloop_shell only to 3 draws (348 runs, about 4 h). cf_think2k
  and shell_edit are dropped (d1 partials at or below base). Syncs every 10 min and stops the session when done or at 22 h.
- The Kaggle waiter exited on a CLI hiccup while 59004262 was still PENDING (about 26 h); restarted with a check
  that exits only on COMPLETE or ERROR.
- **Ref 59004262 (base) scored 0.06** at 16:33 UTC 28 Nov (about 27 h in queue). Local base on the valid set: 13.8%.
- **Ref 59061345 submitted** about 16:40 UTC 28 Nov: `e4b_testloop_shell` (round-2 leader, gate still pending), built with
  `scripts/e4b/build_arm_zip.py`, SHA-256 `46150f64…aedb2`, 4 files, 5-min cap, validates.
- **Round 2b done 19:28 UTC 28 Nov** (2.5 h, session auto-stopped; balance 118.5 units). 3 draws vs base3 (45/327):

  | Arm | Solved | Per draw | Wins/losses vs base | p | Zero-patch | Max s | >300 s |
  |---|---|---|---|---|---|---|---|
  | testloop_shell | 54 | 17, 20, 17 | +21 / −12 | 0.16 | 18% | 331 | 18 |
  | cf_testloop | 51 | 20, 14, 17 | +16 / −10 | 0.33 | 6% | 393 | 23 |
  | base | 45 | 14, 13, 18 | | | 7% | 611 | 37 |

  testloop_shell gains in fastapi (+4), requests (+2), rich (+3). Gate: +8 met, ≥ 2 repos met, p ≤ 0.10 **not met**.
  Durations over 300 s are cap overrun of a few seconds (base has more), not a regression.
- **Empty-patch analysis (testloop_shell d1–d2, 33 traces):** most follow repeated `AssertionError: 0` from the
  exact-replace heredoc (old text retyped from memory, the identical call resent up to 11 times), then
  `submit_patch` on an empty diff with budget left (median 8 calls, 117 s). The rest read, test and submit without editing.
- **Round 3** (`scripts/e4b/make_arms_v2.py`, `wp3r3_run.sh`, `chain_r3.sh`), launched about 19:55 UTC:
  `tls_lines` (empty-diff guard + line-number edit fallback) and `tls_diag` (empty-diff guard + heredoc that prints
  the real numbered lines when `old` does not match once), 3 draws each. Both snippets tested locally.
- **Round 3 interim (22:38 UTC, d0 only, n ≈ 98, same tasks):** tls_lines 19 (vs base 14: +9/−4; vs
  testloop_shell 17: +9/−7), tls_diag 16. Empty patches 12–13 vs 14 for testloop_shell: the empty-diff guard is
  mostly ignored (tls_diag: 11 of 13 empty patches are early submits with < 12 calls). Rate ~96 runs/h, ETA ~03:15 UTC.
- **LoRA track approved by the user (22:45 UTC 28 Nov).** A Fable planning subagent drafts the time-boxed plan
  (serving check → data → train → paired eval → gate); this session executes it alongside the prompt-arm track.
- **LoRA track, 28 Nov 23:00–23:20 UTC** (plan: `docs/e4b_lora_plan_20261128.md`). Kaggle GPU quota 30/30 h free.
  - K0 serving check pushed (`scripts/e4b/make_lora_probe_notebook.py`, kernel `gemma-4-e4b-lora-probe`): official
    route, E4B QAT, TP4, `--max-loras 8 --max-lora-rank 128`, synthetic rank-16 zero/small/strong adapters + compile.
  - Data (`scripts/e4b/build_lora_sft.py` → `data/sft/e4b_self/`, private dataset `gemma4-e4b-self-sft-v1`):
    own resolved traces rendered with each arm's prompt and tools. Round-trip vs logged `prompt_tokens`: deltas within
    ±3 on 99.7% of 1,170 steps (mean |err| 0.07; double-encoded tool results only 57%, so single encoding is right);
    absolute offset ~41 tokens from reconstructed tool declarations (masked context). 116 traces kept (cap 6/task;
    dropped: 45 broken base3 traces, 39 missing, 32 mid-trajectory text turns, 15 review_pass, 6 nudges, 2 round-trip).
    fA 159 train windows (requests+rich), fB 183 (requests+fastapi), all 255, fA_mix 279 (+120 DeepSeek windows).
    No truncation; leak asserts pass.
  - T1 pushed (`scripts/e4b/make_lora_train_notebook.py`, `scripts/e4b/train_lora.py`): 4 parallel rank-16 jobs on
    4×L4, 2 epochs, lr 1e-4.
  - Eval plumbing: `run_arms.py` takes several `--adapter` dirs and `--arm-tasks`; `make_lora_arms.py`;
    `lora_eval_run.sh`; `filler_run.sh`; `chain_lora.sh` (takes over the round-3 box); `build_arm_zip.py --adapter`
    (no-adapter rebuild reproduces the live SHA 46150f64…).
- **K0 result (23:13 UTC): GO.** On the current official wheelhouse (TP4, `--max-loras 8 --max-lora-rank 128`), all
  three rank-16 adapters load and route. Zero adapter == base exactly (Δlogprob 0.0); small and strong change output;
  base deterministic; a submission declaring `adapter: probe_small` compiles (70 MB). Caveats:
  - Base served on a LoRA-enabled server differs slightly from no-LoRA serving (Δ top-20 logprob 0.12–0.25; 1 of 3
    prompts changes tokens). So the eval control must run through the same LoRA server, as planned.
  - Short-probe latency is 1.3 s (zero), 1.4 s (small) and 2.3 s (strong) vs 1.0 s base, about +30% LoRA overhead.
    The duration and cap-hit kill rules in E1 cover this. Files: `outputs/e4b/lora/k0_raw/`.

### 2026-11-29 01:46 UTC — T1 LoRA training done (Kaggle 4xL4, kernel gemma-4-e4b-lora-train)
r16/a16, lr 1e-4, 2 epochs, all 7 proj, 258 modules each, all finite bf16, 66 MB. Peak 19.1 GiB/GPU.
| adapter | windows (2 ep) | steps | val before -> after | drop | protocol boundary NLL | sha256 |
|---|---|---|---|---|---|---|
| fA (no fastapi/httpx) | 318 | 80 | 0.343 -> 0.219 | 36% | 0.0004 -> 0.0036 | 745476b4 |
| fB (no rich) | 366 | 92 | 0.441 -> 0.236 | 46% | 0.0009 -> 0.0027 | 44eaac23 |
| all | 510 | 128 | 0.441 -> 0.224 | 49% | 0.0009 -> 0.0012 | 0b58eadd |
| fA_mix (+120 teacher) | 558 | 140 | 0.343 -> 0.234 | 32% | 0.0004 -> 0.0048 | 84d47241 |
All sane (gate: 258 modules, 5-60% val drop). Copied to outputs/e4b/lora/t1/<name>/, READY touched 01:50.
chain_lora launches the held-out-fold eval (ctl vs lora_fA on fastapi+httpx, lora_fB on rich, 3 draws) once round 3 ends (~03:45).

### 2026-11-29 04:09 UTC — round 3 final (wp3r1, 3 draws x 109, paired vs base3)
| arm | solved/327 | per draw | net vs base | p | zero% | med s |
|---|---|---|---|---|---|---|
| base | 45 | 14/13/18 | — | — | 7 | 152 |
| testloop_shell | 54 | 17/20/17 | +9 | 0.16 | 18 | 102 |
| cf_testloop | 51 | 20/14/17 | +6 | 0.33 | 6 | 104 |
| tls_lines | 44 | 19/14/11 | -1 | 1.00 | 13 | 155 |
| tls_diag | 41 | 16/13/12 | -4 | 0.56 | 15 | 158 |
testloop_shell vs tls_lines 54 vs 44 (+23/-13, p=0.13); vs tls_diag 54 vs 41 (p=0.01). tls_lines' draw-0 lead was noise.
Prompt leader = testloop_shell (already live as 59061345). LoRA eval arm pinned: outputs/e4b/lora/ARM = testloop_shell.

### 2026-11-29 04:12-04:23 UTC — lora1 died at start-up; fixed and relaunched
run_arms.py symlinked the adapters into out/serve/adapters; adk_submission.discover_adapters raises PathTraversalError
for paths resolving outside the serve dir -> crash before vLLM start, 0 records; chain stopped the box (no idle GPU).
Fix: copy adapter dirs (run_arms.py). Verified locally: discovery OK, vLLM cmd has --enable-lora --lora-modules fA,fB,
lora_fA/lora_fB arms compile and resolve to fA/fB, ctl to none. lora_eval_run.sh now copies its log into out/lora1/run.log
and colab_box.sh sync pulls *.log, so a start-up failure is visible locally. Relaunched as scripts/e4b/chain_lora2.sh
(new L4 + bootstrap ~35 min, then eval ~6.5 h).

## 2026-11-29 07:30 UTC — lora1 draw 0 (testloop_shell ctl vs fA/fB adapters, 100 tasks)

| | solved | zero-patch | median s | p95 s | cap |
|---|---|---|---|---|---|
| lora (pooled) | 11/100 | 17.0% | 155 | 311 | 0% |
| ctl | 10/100 | 20.0% | 183 | 316 | 0% |

- Discordant +4/−3 (fA +3/−2 on 61 fastapi/httpx tasks, fB +1/−1 on 39 rich tasks). No E1 kill rule fired → continue to draws 1–2.
- Gate amendment: the absolute "p95 < 300 s" criterion fails the control too (316 s; wall time includes harness/test overhead past the 5-min agent cap). Replaced with "lora p95 ≤ ctl p95 + 10 s", which keeps the intent (adapter must not be slower than the live prompt). Other gate criteria unchanged.
- Read: small positive signs (fewer empty patches, ~15% faster) but solve delta is noise-level; passing the +6 / p ≤ 0.10 gate now needs roughly +9 net over the remaining 2 draws (~5%).

## 2026-11-29 12:23 UTC — lora1 final (3 draws × 100 tasks, 600 runs, 0 infra errors); box stopped (79.56 units left)

| draw | lora | ctl | discordant |
|---|---|---|---|
| 0 | 11 | 10 | +4/−3 |
| 1 | 7 | 8 | +2/−3 |
| 2 | 12 | 7 | +5/−0 |
| **pooled** | **30/300** | **25/300** | **+11/−6, p = 0.33** |

- Folds: fA (fastapi/httpx, 183 runs) 17 vs 15, +6/−4; fB (rich, 117 runs) 13 vs 10, +5/−2.
- Secondary: zero-patch 16.3% vs 18.3%; median 156 vs 168 s; p95 315 vs 315 s; 0 cap hits.
- GATE FAIL on net (+5 < +6) and p (0.33 > 0.10); passes fold, p95 (amended) and zero-patch criteria. Direction positive in both held-out folds and on every secondary metric, but not distinguishable from noise.
- Built the `all` adapter candidate anyway so it is ready if the user opts to spend an otherwise-unused slot: submissions/e4b_testloop_shell_lora_all/submission.zip sha256 bac25bfd…, validated (adapter `all`, r16, 69.8 MB; max_time_minutes 5). `all` has identical config and tensor names/shapes/dtypes to fA/fB, which loaded and served through the harness adapter path for 300 runs, so no separate GPU load check was spent. Not submitted (pre-registered gate failed; awaiting user decision).
- 12:31 UTC: user approved submitting the LoRA candidate. Queued with scripts/queue_submission.py (bcnq6r8tp; checks every 10 min, submits only when allowed_now ≥ 1 and nothing is PENDING, 30 h max). First check: allowed_now=1, pending=1 (59061345) → waiting.
- 16:31 UTC: 59061345 (testloop_shell) scored public 0.05 (base 59004262 was 0.06; a one-task-scale gap, within noise). Queue then submitted the LoRA candidate as 59112812 (sha256 bac25bfd…), now PENDING.

## 2026-12-02 00:15 UTC — LoRA live result; small-model leaderboard refresh
- 59112812 (testloop_shell + LoRA all) public 0.03. Live E4B: base 0.06 > testloop_shell 0.05 > +LoRA 0.03 — the reverse of the local order, but each gap is ~1 public task.
- Live rates (3–6%) are far below local rates on our task set (8–17%), so local deltas did not transfer.
- Small-model LB (organizer notebook, 1,765 teams): 0.12 ×2, 0.10 ×47, 0.08 ×241, 0.06 ×487, 0.05 ×494. Our best (0.06) ties ~490 teams; ~290 teams ahead.
- One slot left today, but scoring has taken ~1 day, so anything submitted now would likely still be pending at 23:59 UTC.
- 00:29 UTC: on user request, used the last slot on cf_testloop (best untested arm: local 51/327, +6 vs base, lowest zero-patch 6%) → 59229387 (sha256 f5672dc4…), PENDING. Prior entries took ~20–27 h to score, so it may or may not finish before 23:59 UTC.
