# Sizing the per-task time cap

The competition allows 12 hours for the whole hidden set, including sandbox setup,
with one submission per day. The per-task cap in `eval_config.yaml` is an **upper
bound, not a bill**: most tasks finish far below it.

## Reference numbers

- 129 tasks (`splits.json`; the competition describes ~120).
- Competition timing calibration: **143.8 s mean per task** under the reference
  `28 calls / 8 min / 8192 out / 4096 thinking` regime.
- Sandbox setup: ~35 s per task.
- At the measured mean the whole set costs `129 * (143.8 + 35) / 3600 =` **6.4 h**,
  leaving 5.6 h of the window unused.

That decomposition implies the owner of the calibration had roughly 20% of tasks
hitting the 8-minute cap (if the rest average ~60 s), which is why the mean is
143.8 s rather than ~60 s.

## What a cap costs

Expected total hours for 129 tasks, where `p` is the fraction that run to the cap
and the rest average 60 s:

| cap | p=0.15 | p=0.20 | p=0.30 | p=0.40 |
|---:|---:|---:|---:|---:|
| 8 m | 5.7 h | 6.4 h | 7.9 h | 9.4 h |
| 10 m | 6.3 h | 7.3 h | 9.2 h | 11.1 h |
| **12 m** | **7.0 h** | **8.1 h** | **10.5 h** | 12.9 h |
| 15 m | 7.9 h | 9.4 h | 12.4 h | 15.4 h |
| 18 m | 8.9 h | 10.7 h | 14.4 h | 18.0 h |

Worst case, if *every* task used the cap: 8 m = 18.5 h, 12 m = 27.1 h. The window
is 12 h, so the cap cannot be sized for the worst case without cutting it below
the current 8 minutes.

## Decision

**12 minutes**, with `timeout_seconds` reduced to 180 so a single hung command
cannot eat a session.

- At the reference decomposition it costs 8.1 h, leaving ~3.9 h of headroom.
- It stays under the window even if 30% of tasks cap out (10.5 h).
- It only breaks the window above roughly 35% cap-outs.

15–18 minutes would use more of the window (9.4–10.7 h at p=0.20) but crosses 12 h
at p=0.30. Since `p` is unmeasured for 31B on the hidden set, and exceeding the
window means **all remaining tasks score zero**, the extra 1–2 hours of cap is not
worth that tail risk. If a run comes back with few timeouts, raise it next day.

## Update: 11 November 2026 (measured)

The 12-minute decision above was contradicted by submission `58038833` (v5): it
exceeded the competition's 12-hour window and scored nothing. The v5 practice
panel, which actually enforced 8 minutes / 28 calls, averaged **292 s/task**;
129 tasks at that mean project to **10.5 h** of inference before sandbox setup.
The v5 prompt also told the model it had 12 minutes, which plausibly made the
live run slower than the panel.

The 12-minute cap is retired. Use 8 minutes only as an outer bound, and prefer
6-7 minutes when the prompt is slower than the scored baseline. Measure the
prompt's own panel mean before submitting; do not size the cap from the
reference 143.8 s mean alone.

## Related budget facts

- `max_tool_calls: 28` — the harness's budget warning only fires at 20 or more, so
  28 is fine; below 20 it is silently disabled.
- `max_time_minutes` is the session; `timeout_seconds` is one command. Setting
  `timeout_seconds >= max_time_minutes * 60` lets one command end the task.
- `8192` output / `4096` thinking is the regime the reference trajectories were
  recorded under; do not change it.
