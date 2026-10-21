# Gemma 4 Developer Agent workspace

The first leaderboard submission is **57085975**, submitted October 11, 2026. It is the exact, credited Budget-Fit single-agent archive; its SHA-256 matches the independently published reference. It is scored: **public 0.18**, matching the independently reported result for this archive. On the 15 October leaderboard refresh two teams led at 0.24 with a large 0.18 field; our row was around 213th of 400+ listed teams. Two prompt-only probes followed: **57220391** (public SuperAgent protocol) scored **0.10**, and **57253584** (optimized prompt v2) scored **0.15**; neither beat the baseline.

- [Private CPU packaging notebook](https://www.kaggle.com/code/mdmobashirrahman/gemma-4-budget-fit-baseline)
- [Latest status update, 15 October](docs/status_update_20261015.md)
- [Forum scan and next-move assessment, 20 October](docs/discussion_scan_20261020.md)
- [Competition analysis and experiment recommendations](docs/competition_analysis.md)
- [Hardware and training assessment](docs/hardware.md)
- [Development and evaluation instructions](docs/runbook.md)
- [Recommended first submission](submissions/budget_fit/submission.zip)
- [Compiler validation and archive identity](submissions/budget_fit/validation.json)

## Ready to use

```bash
source .venv/bin/activate
python scripts/check_status.py
python scripts/analyze_data.py
python scripts/build_submission.py
```

`data/competition/` holds the complete public competition download: tasks, all snapshots, graphs, embeddings, dependency wheels, Docker/sandbox files and the sample submission. `data/wheelhouse/` contains the current official harness wheelhouse. [File verification](research/raw/data_verification.json) records completeness against Kaggle's API manifest; [wheel checksums](research/raw/wheelhouse_sha256.json) identify the downloaded harness build.

`research/` contains all ten competition pages, 205 archived forum threads, three 100-notebook API listings, 18 downloaded notebook artifacts including training examples, model metadata and leaderboard snapshots. The data directory and credentials are excluded from Git.

Submission directories include:

| Directory | Purpose | Score evidence |
|---|---|---|
| `agents/budget_fit/` | Exact reproduced public reference | Scored: submission 57085975 is 0.18 public (15 October) |
| `agents/development/` | Shorter cap, localization and edit-recovery experiment | Unscored; compile-validated only |
| `agents/edit_recovery/` | Matched baseline budgets with a focused edit protocol | Screen complete: tied 2/2 on the two valid tasks; faster on both; not promoted |
| `agents/candidate_shortlist/` | CPU-tested file ranker and source import guidance | Compiled; model behavior unmeasured |

The separate `.venv-train/` environment and `configs/e2b_pilot.yaml` prepare a memory-constrained E2B experiment. No model fine-tuning or reinforcement learning has been run. Check [hardware.md](docs/hardware.md) before selecting a model or interpreting a memory minimum.

The October 11 organizer announcement permits 31B, 12B, E4B and E2B quantized variants. The downloaded overview and HARNESS_README still state 31B only; [the newer announcement](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748287) supersedes that restriction. One submission must still use one base variant throughout. Hosted 12B scoring currently fails for several teams (discussion 749259, 15 October), so 12B remains an experiment until that is fixed.
## Research sprint

The [12 October research report](docs/research_sprint_20261012.md) records the public-notebook review, our completed localization experiment, training-data audit, active Kaggle experiments, and quota plan through the 17 October reset. The [15 October status update](docs/status_update_20261015.md) records the scored submission, the completed paired screen and the new community findings. Run `make experiments-status` to collect completed experiment artifacts and paired results.

Our CPU controls recovered four invalid `src/`-layout tasks by making tests import repository source, giving nine valid cases among ten screened tasks. The independent lexical benchmark reaches 68.8% top-five file recall on 128 eligible tasks; the 15 October ablations raise the deployed helper to 72.7% top-five and 85.9% top-ten. These are environment and retrieval results, not leaderboard scores.
