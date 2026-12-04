"""Build the two 31B panel configs: scored baseline prompt vs v4.

Both use the exact Budget-Fit agent files (the archive that scored 0.18/0.20) and
differ only in prompts/system.md, so the paired panel isolates the prompt.

Run: .venv/bin/python scripts/build_31b_panel_configs.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "configs/weight_space_e2b_v2.json"
BASE = ROOT / "agents/budget_fit"
MODEL = "gemma-4-31b-it-qat-w4a16-ct"
SOURCE = "google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2"

ARMS = {
    "baseline": BASE / "prompts/system.md",
    "v4": ROOT / "configs/31b_system_prompt_v4.md",
}

BASE_FILES = ["agent.yaml", "eval_config.yaml", "configs/sampling.yaml"]


def main():
    template = json.loads(TEMPLATE.read_text())
    out = {}
    for arm, prompt_path in ARMS.items():
        files = {name: (BASE / name).read_text() for name in BASE_FILES}
        files["prompts/system.md"] = prompt_path.read_text()
        assert f"model: {MODEL}" in files["agent.yaml"]

        cfg = json.loads(json.dumps(template))
        cfg["model"] = MODEL
        cfg["model_source"] = SOURCE
        cfg["agent_files"] = files
        cfg["agent_sha256"] = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in files.items()}
        cfg["prompt_version"] = "baseline" if arm == "baseline" else "v4"
        cfg["purpose"] = f"31B 24-task panel, {arm} prompt; no adapter, baseline arm only"

        path = ROOT / f"configs/ws_31b_panel_{arm}.json"
        path.write_text(json.dumps(cfg, indent=2) + "\n")
        out[arm] = {"config": str(path.relative_to(ROOT)), "prompt": str(prompt_path.relative_to(ROOT)),
                    "prompt_bytes": len(files["prompts/system.md"].encode()),
                    "prompt_sha256": cfg["agent_sha256"]["prompts/system.md"]}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
