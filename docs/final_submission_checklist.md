# Final submission checklist — Gemma 4 Developer Agent

Use this before every live submission and again when selecting the two finals.
It is deliberately mechanical; the experimental decision is in
`docs/next_submissions_20261114.md`.

## 1. Pick the candidate

- [ ] The candidate has panel evidence on **live-scorable rich tasks**, not only
      FastAPI or a mixed public panel.
- [ ] It beats the incumbent by at least **3 tasks** on a fixed panel, or it is a
      one-variable mechanical change with a clear mechanism.
- [ ] If it is a public artifact, the exact files/hashes are credited and the
      claimed score is labelled **author-reported**, not reproduced.
- [ ] The time cap leaves margin: prefer **7 minutes**; use 6 minutes for the
      low-risk final. The 8-minute 0.24 bundle sits at the 12-hour edge.
- [ ] The output cap is **16,384** unless a panel says 8,192 is better.
- [ ] Thinking is on with a 4,096 budget; do not disable it.
- [ ] Tool surface is six tools; do not add graph tools or skills.
- [ ] The prompt forbids `/tmp` writes through `write_file`, test edits, and
      bare pytest; it forces an early edit and a finishing reserve.

## 2. Verify the archive

- [ ] `unzip -l submission.zip` shows one root `agent.yaml`.
- [ ] Every `model:` line is `gemma-4-31b-it-qat-w4a16-ct`; no second model.
- [ ] `adk-submission 0.2.13` compiles the folder (`scripts/build_submission.py`
      or `scripts/build_rich_arm_submission.py`).
- [ ] The archive SHA-256 is recorded in `submissions/<variant>/validation.json`.
- [ ] No `test_*.py`, `*_test.py`, `tests/`, `pytest.ini`, `conftest.py`, or
      scratch file is in the archive.
- [ ] No `..`, absolute path, symlink, `.bin`, `.pt`, or `.pth` member.
- [ ] The prompt and sampling files are the ones that were measured; do not
      edit after the panel.

## 2b. Do not race the automatic queue

The systemd user service `gemma-submission-queue.service` submits from the plan
automatically. Before any manual submission:

```bash
systemctl --user stop gemma-submission-queue.service
.venv/bin/python scripts/submission_queue.py --report
# make the manual submission
systemctl --user start gemma-submission-queue.service
```

If a manual submission is made outside the queue, seed it in the plan with its
ref (or use `--resolve`) so the queue never resubmits it.

## 3. Verify the submission slot

- [ ] `competition_get_submission_limits` says `numAllowedNow >= 1`.
- [ ] No submission is `PENDING`.
- [ ] The message names the variant, the mechanism, the cap, and the credit.
- [ ] Log the ref and SHA in `research/raw/queued_submission_log.txt`.

## 4. After scoring

- [ ] Record the public score; do not compare single draws below 0.05.
- [ ] If the run timed out, do not resubmit the same 8-minute archive; use the
      7- or 6-minute variant.
- [ ] If the score is 0.00, check the zip for a second `agent.yaml`, a bad skill
      name, or an adapter loading failure before blaming the model.
- [ ] Keep the candidate as a final only if it is at or above the incumbent's
      average, not its best draw.

## 5. Select the two finals

- [ ] Final A: **low-risk**, 6–7 minutes, verified runtime, no adapter.
- [ ] Final B: **high-upside**, 7–8 minutes, best panel winner or 16k variant.
- [ ] Both use the same base model and are separately packaged.
- [ ] The private score is the better of the two; there is no downside to a
      diverse second choice, but a timeout on both is a zero.
- [ ] Select before **2 December 2026, 23:59 UTC**. Do not change the archives
      after selection unless a scored run is clearly broken.

## 6. Credits

- Patchsmith runtime: `hanifnoerrofiq/patchsmith-gemma-4-developer-agent`,
  Apache-2.0.
- Exact 0.22 parent and 16k candidate:
  `denpugovkin/gemma-4-repair-lab-compare-before-you-submit`.
- Budget-Fit reference: `verracodeguacas/gemma-4-agent-budget-fit-single-agent`.
- Public 0.24 prompt: `honghanhhh/gemma-4-baseline-lb-0-24`.
- Davis v19: `davis0178/gemma-4-agent-baseline`.
