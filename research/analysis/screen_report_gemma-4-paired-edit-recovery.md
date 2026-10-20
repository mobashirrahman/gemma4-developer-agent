# Screen report: gemma-4-paired-edit-recovery

- session summary: `{"completed_at": "2026-10-11T22:29:41.284645+00:00", "session_seconds": 2070.662024526, "control_tasks": 6, "valid_control_tasks": 2, "inference_runs": 4, "note": "Diagnostic screen, not an unbiased score or proof of improvement."}`
- control tasks: 12 records; valid tasks: 2 of 6

## Paired results (inference)
- arms: `budget_fit` vs `edit_recovery`
- discordant: budget_fit_only=0, edit_recovery_only=0, exact sign p=1.0

| task | budget_fit | edit_recovery | seconds A | seconds B |
|---|---|---|---|---|---|
| rich_2725 | True | True | 193.87730293799996 | 136.08884853999984 |
| rich_3278 | True | True | 483.22782937400007 | 436.90746839100007 |

## Per-arm records
- `budget_fit`: {'n': 2, 'resolved': 2, 'errors': 0, 'mean_seconds': 338.6, 'mean_tool_calls': 18.5}
- `edit_recovery`: {'n': 2, 'resolved': 2, 'errors': 0, 'mean_seconds': 286.5, 'mean_tool_calls': 18.0}

## Trace metrics
- `budget_fit`: runs=2, tool_calls=47, missing_argument=7, no_change=1, command_error=0, longest_reject_streak=8, mean_first_edit_call=9.0, tokens=497377
- `edit_recovery`: runs=2, tool_calls=48, missing_argument=8, no_change=0, command_error=1, longest_reject_streak=5, mean_first_edit_call=4.5, tokens=482201

Small diagnostic panel; not an unbiased accuracy estimate.
