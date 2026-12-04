# submit_guard — 5 November 2026

**Change:** prompt-only submission discipline on top of the proven Budget-Fit
31B baseline. No model, sampler, tool set or call cap change.

**Archive:** `submissions/submit_guard/submission.zip`
**SHA-256:** `1cf5374f7d581ee7d94a72ec3043a8ba394e370888473312fd8b84c3358cf120`
**Kaggle submission:** `58011540` (submitted 2026-11-05 05:47 UTC, PENDING)
**Baseline to beat:** `57440472`, public **0.20** (noise-floor resubmit)

## What changed

1. A hard submission contract:
   - aim to submit by call 20;
   - stop new exploration at call 18;
   - submit by call 24 even if the one test is failing for a pre-existing or
     environment reason;
   - no new work after call 24;
   - never finish with source changes and no `submit_patch`.
2. One targeted test only. No second test, no full suite.
3. `write_file` only for new files. Never overwrite an existing source file.
4. If the patch is empty, make one minimal source edit and resubmit.

Everything else is the credited baseline: temperature 0.2, top-p 0.95, 8,192
output tokens, thinking budget 4,096, 28 calls, 80 turns, 8 minutes.

## Trace evidence

From 183 unique 31B traces (`research/analysis/submission_policy_replay.json`):

| Cutoff | No source edit | Resolved among them | Would force submit | Tested early patch |
|---:|---:|---:|---:|---:|
| 12 | 65 | 15 | 93 | 84 |
| 18 | 42 | 4 | 83 | 76 |
| 22 | 34 | 2 | 69 | 64 |
| 24 | 30 | 2 | 64 | 62 |

At the 24-call deadline, 64 traces had a source edit but had not submitted;
62 of those had already run a test after the edit. Fifteen of the 64 eventually
resolved, so the policy risks cutting off a late correction for those runs. The
upside is the 49 unresolved late-submit traces that may already have had a
usable patch.

This is trace accounting, not a score estimate. A forced earlier submit can
lose a later correction.

## Decision rule

- **≥ 0.22:** keep and build the next arm on top of it.
- **0.20:** no measurable gain; revert to the baseline prompt and try the
  localization arm next.
- **< 0.20:** revert immediately. Do not stack more changes.
- Any infrastructure error: inspect the submission error before changing the
  archive.

## Reproduce

```bash
.venv/bin/python scripts/package_variant.py --variant submit_guard --force
.venv-train/bin/python scripts/replay_submission_policy.py
```

## Next arms (prepared, not submitted)

**submit_guard_safe** — `submissions/submit_guard_safe/submission.zip`
SHA-256 `29e99ecf688da93a965bc7d7dc562a69c32f70be6028116286d0426b293c0425`.

The same submission discipline as Arm 1, but it does not force an edit when
localization is unresolved. If a source edit exists at call 24, submit; if not,
make one direct edit and submit by 27. This keeps the late-editor paths that Arm
1 may cut off. Use this as the first follow-up if Arm 1 does not beat 0.20.

**scratch_guard** — `submissions/scratch_guard/submission.zip`
SHA-256 `b953ff827786ddea66b0ff6b133a97df23c651cb1fc154db2aa67f28ac8c0cc6`.

One-factor change from baseline: put reproduction scripts in `/tmp`, never
`/workspace`, and remove scratch files before `submit_patch`. The traces contain
102 `repro.py` writes; this prevents untracked scratch files from entering the
patch.

**localize_v1** — `submissions/localize_v1/submission.zip`
SHA-256 `4d6cd11a5fc05c54871ff611f29174b5f6b206479e596394e992664ff0e41d8f`.

Prepared but **not recommended** as the next submission: the prompt's count-ranked
`git grep` heuristic is close to the identifier-only arm, which scored 42.2%
top-5 in the localization ablation, versus 73.4% for the BM25/fusion ranker. A
real localization arm should use the existing ranker, not this prompt.

A combined `submit_guard_localize` archive is also prepared but should not be
submitted until one of the single-factor arms wins.
