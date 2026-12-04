# Literature candidates (15 Nov 2026)

There are 19 new bundles. They were built by `scripts/build_lit_candidates.py`, and their hashes are in
`experiments/lit_candidates_20261115.json`. All are **disabled**. Each one is compile-validated
only; none has been scored.

- 17 main-track (31B) reserves sit in `experiments/submission_queue_plan.json`.
- 2 E4B reserves (`lit_e4b_cf_think2k`, `lit_e4b_cf_testloop`) were moved to
  `experiments/small_model_lit_reserves.json`. The main track requires 31B.

## Constraint

On 15 Nov, the Kaggle GPU quota had ~35 min left. It refreshes on **21 Nov 00:00 UTC** and gives 6 h per week. A 23-task rich panel
(`notebooks/opus_ws_rich-e`) at 7 min/task costs ~2.5–3 h, so that is **about two panels per week**. The
queue also caps total submissions at 10, and 1 is already used.

## Panel order (from 21 Nov)

| # | arm | why first |
|---|---|---|
| 1 | `lit_ps_cf_submit_7min` | incumbent Patchsmith + submit-when-red / <90 s; smallest step from the best known config |
| 2 | `lit_cf_combo_7min` | contract-first + sibling, evidence, recovery and finalize rules in one arm; tests whether the rules stack |
| 3 | `lit_cf_sibling_7min` | targets the main failure (right file, change too small) |
| 4 | `lit_cf_evidence_7min` | first-call grep for unstated names |
| 5 | `lit_cf_shell_only_7min` | fewest tools; the forum's tool-count trend |
| — | rest | only if 1–5 show signal |

Gate (unchanged): enable a candidate in the queue only after a **≥3-task paired gain** over
`patchsmith022` on the same panel. `lit_cf_kashyap_exact` is the byte-identical public control
and should only be panelled if a calibration draw is wanted.

`lit_cf_calls34_think2k_7min` uses 34 calls, which breaks the 28-call budget rule on purpose.
Check that it is legal before enabling it.
