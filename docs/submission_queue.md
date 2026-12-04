# Automatic submission queue

The queue submits one plan candidate at a time, waits for the previous
submission to reach a terminal state, and lets Kaggle's daily allowance gate the
next one. It is driven by a systemd user service, not by a chat session or an LLM.

## Files

| Path | Purpose |
|---|---|
| `experiments/submission_queue_plan.json` | Ordered candidates, archive SHA-256, messages, enable flags, `not_before`, optional seed |
| `outputs/submission_queue/state.json` | Restart-safe state: status, ref, score, attempts, pause reason |
| `outputs/submission_queue/events.jsonl` | Append-only event log |
| `outputs/submission_queue/daemon.log` | Service stdout/stderr |
| `outputs/submission_queue/summary.json` | Human-readable snapshot of the state |
| `outputs/submission_queue/state.lock` | Per-tick lock; overlapping ticks exit safely |
| `outputs/submission_queue/state.daemon.lock` | Ensures only one daemon supervisor |
| `scripts/submission_queue.py` | Queue implementation |
| `scripts/test_submission_queue.py` | Offline tests; no Kaggle calls |

## Installed service

The queue runs as a **systemd user service**, not as a chat process:

```ini
# ~/.config/systemd/user/gemma-submission-queue.service
[Unit]
Description=Gemma 4 automatic submission queue
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/scratch/mdra00001/gemma4-devagent
ExecStart=/scratch/mdra00001/gemma4-devagent/.venv/bin/python \
  /scratch/mdra00001/gemma4-devagent/scripts/submission_queue.py \
  --daemon --poll-seconds 300
Restart=always
RestartSec=60
StandardOutput=append:/scratch/mdra00001/gemma4-devagent/outputs/submission_queue/daemon.log
StandardError=append:/scratch/mdra00001/gemma4-devagent/outputs/submission_queue/daemon.log

[Install]
WantedBy=default.target
```

The repo-tracked copy is `configs/gemma-submission-queue.service`; install or
remove it with:

```bash
.venv/bin/python scripts/install_submission_queue_service.py --install
.venv/bin/python scripts/install_submission_queue_service.py --status
.venv/bin/python scripts/install_submission_queue_service.py --uninstall
```

It is enabled with `systemctl --user enable --now`. User lingering is on, so
the service survives logout and host restarts. The daemon holds only
`state.daemon.lock` between ticks; each tick takes `state.lock` briefly. A
manual `--tick` therefore either runs or exits safely, and
`--pause`/`--resolve`/`--retry` can take the state lock while the daemon sleeps.

The user crontab on this host did not execute the queue entries (the small-model
cron was also silent). The service is therefore the primary trigger; `--tick`
remains available for manual runs or a working cron environment.

A second user service, `gemma-rich-e-push.service`, waits for a free GPU session
and pushes `notebooks/opus_ws_rich-e` (config:
`configs/gemma-rich-e-push.service`). It is separate from the submission queue
and does not submit a competition entry.

```bash
systemctl --user status gemma-submission-queue.service
systemctl --user restart gemma-submission-queue.service
systemctl --user stop gemma-submission-queue.service
journalctl --user -u gemma-submission-queue.service -n 50 --no-pager
tail -50 outputs/submission_queue/daemon.log
```

## One tick

1. Take the lock. If another tick is running, exit 0.
2. Validate the plan and every archive SHA-256.
3. Refresh `competition_submissions` and update refs, scores and errors.
4. If any submission is still `PENDING`/`RUNNING`, stop.
5. If a recorded ref is not visible yet, stop (do not risk a duplicate).
6. Stop on expiry, `max_submissions`, `pause_if_public_score_at_least`, three
   consecutive failures, or the competition's total limit.
7. If Kaggle says `numAllowedNow >= 1`, submit the first enabled `PENDING`
   candidate whose `not_before` and `depends_on` are satisfied. A `file`
   candidate goes through `competition_submit`; a `notebook` candidate goes
   through `competition_submit_code` with its kernel/version and output filename.
8. Write `SUBMITTING` before the API call. On success record the ref. On an
   explicit pending/limit rejection return the candidate to `PENDING`. On a
   permanent 400 mark it `FAILED`. On a timeout mark it
   `SUBMITTING_UNCERTAIN` and never retry blindly.

## Plan format

```json
{
  "competition": "gemma-4-developer-agent",
  "created_at": "2026-11-14T13:55:00Z",
  "expires_at": "2026-12-02T12:00:00Z",
  "max_submissions": 10,
  "pause_if_public_score_at_least": 0.24,
  "candidates": [
    {
      "id": "patchsmith16k_7min",
      "archive": "submissions/rich_patchsmith16k_7min/submission.zip",
      "sha256": "…",
      "message": "Patchsmith + 16k output, 7min; credit …",
      "enabled": true,
      "not_before": "2026-11-15T00:05:00Z",
      "depends_on": [],
      "seed": null
    }
  ]
}
```

A notebook candidate uses the same fields but replaces the archive/SHA with a
kernel version:

```json
{
  "id": "patchsmith022_notebook",
  "type": "notebook",
  "kernel": "mdmobashirrahman/gemma-4-submit-patchsmith022-baseline",
  "version": 1,
  "file_name": "submission.zip",
  "message": "Notebook re-roll of the exact Patchsmith 0.22 archive",
  "enabled": true,
  "not_before": "2026-11-15T00:05:00Z"
}
```

`file` is the default type. A notebook candidate's kernel version must be
COMPLETE and private; the output file must exist in its output.

- `id` must be unique and safe (`[A-Za-z0-9][A-Za-z0-9_.-]*`).
- `archive` must be under `submissions/`; the SHA must match exactly.
- `message` is prefixed with `[q:<id>]`; the rendered message must be ≤ 500 chars.
- `enabled: false` keeps a candidate in reserve; the queue skips it until enabled.
- `not_before` is UTC; use it to prevent a same-day race.
- `depends_on` requires earlier candidates to be terminal (`COMPLETE`/`ERROR`).
- `seed` lets the queue adopt a submission made outside it, for example
  `{"status": "SUBMITTED", "ref": 58343398}`. A seed with a ref is never
  resubmitted.

Plan edits are supported while the queue runs. Existing candidate state is
preserved; adding candidates or flipping `enabled` does not reset scores. A
submitted candidate whose archive SHA changes is rejected rather than
resubmitted.

## Commands

```bash
# Show the queue, scores and best two candidates
.venv/bin/python scripts/submission_queue.py --report

# One bounded tick (manual or external scheduler)
.venv/bin/python scripts/submission_queue.py --tick

# Run in the foreground for debugging (the service uses --daemon)
.venv/bin/python scripts/submission_queue.py --daemon --poll-seconds 300

# Append a file candidate (SHA is computed; archive must be under submissions/)
.venv/bin/python scripts/submission_queue.py --add my_candidate \
  --archive submissions/my_candidate/submission.zip \
  --message "what changed and what it credits"

# Append a notebook candidate (kernel version + output filename)
.venv/bin/python scripts/submission_queue.py --add-notebook my_notebook \
  --kernel owner/notebook-slug --version 1 --file-name submission.zip \
  --message "what changed and what it credits"

# Enable / disable a candidate without editing JSON by hand
.venv/bin/python scripts/submission_queue.py --enable mirror_early_7min
.venv/bin/python scripts/submission_queue.py --disable patchsmith16k_8min

# Pause / resume without editing the plan
.venv/bin/python scripts/submission_queue.py --pause --reason "reviewing panel"
.venv/bin/python scripts/submission_queue.py --resume

# Adopt a submission whose ref is known but whose state is uncertain
.venv/bin/python scripts/submission_queue.py --resolve <candidate-id> --ref <ref>

# Only after confirming no submission was created
.venv/bin/python scripts/submission_queue.py --retry <candidate-id>
```

## Current seed sequence

1. `banker_patchsmith022` — file submission already accepted as **58343398**;
   seeded, not resubmitted. Author-reported 0.22, file hashes verified.
2. `patchsmith022_notebook` — **notebook** re-roll: private kernel
   `mdmobashirrahman/gemma-4-submit-patchsmith022-baseline` version 1, output
   `submission.zip`. Its downloaded output SHA is `369bcce2…`, byte-identical
   to the banker. This is the next automatic submission.
3. `patchsmith60_7min` — file candidate, exact Patchsmith parent with a 7-minute
   cap, delayed to **23 November 00:05 UTC** as the timeout-safe fallback.
4. `patchsmith022_reroll` — disabled duplicate of the notebook re-roll.
5. `mirror_early_7min` — disabled; Stage 2 candidate.
6. `search_agent_7min` — disabled; context-isolation experiment.
7. `patchsmith60_6min` — disabled low-risk final option.
8. `patchsmith16k_7min`, `patchsmith16k_8min`, `rich_headroom16k` — disabled;
   16k was 3/12 vs 4/12 for the 8k parent in Stage 1.

`max_submissions` is 10, including the seeded banker. The queue pauses at a
public score of 0.24 or above. It stops in any case at
`2026-12-02T12:00:00Z`, leaving time to select the two finals.

## Safety properties

- Never submits while any submission is `PENDING`.
- Never submits twice for the same candidate.
- Never retries an ambiguous network result automatically.
- Never resubmits a candidate whose archive SHA changed.
- Never changes or deletes a submission.
- Never selects the final two automatically; use `--report` and the competition
  UI for the final selection.
- Credentials are read from the existing Kaggle login; the queue does not store
  them.
