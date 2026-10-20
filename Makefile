.PHONY: status analyze build validate fetch research training-check experiments-status localization localization-ablation trace-audit public-analysis

status:
	.venv/bin/python scripts/check_status.py

analyze:
	.venv/bin/python scripts/analyze_data.py

build:
	.venv/bin/python scripts/build_submission.py
	.venv/bin/python scripts/make_eval_notebook.py

validate:
	.venv/bin/python -m compileall -q scripts
	.venv/bin/python scripts/build_submission.py

fetch:
	.venv/bin/python scripts/fetch_assets.py

research:
	.venv/bin/python scripts/fetch_research.py

training-check:
	.venv-train/bin/python scripts/check_training_env.py

experiments-status:
	.venv/bin/python scripts/collect_experiments.py

localization:
	.venv/bin/python scripts/benchmark_localization.py --workers 2

localization-ablation:
	.venv/bin/python scripts/localization_ablation.py

localization-v2:
	.venv/bin/python scripts/localization_ablation_v2.py

swebench-probe:
	.venv/bin/python scripts/swebench_localization_probe.py

trajectories:
	.venv/bin/python scripts/build_trajectories.py

sft-windows:
	.venv-train/bin/python scripts/build_sft_dataset.py --limit 30 --window 8192

trace-audit:
	.venv/bin/python scripts/audit_traces.py

public-analysis:
	.venv/bin/python scripts/analyze_public_results.py
