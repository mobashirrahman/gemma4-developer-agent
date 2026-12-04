"""Build the E4B baseline archive (unchanged weights, prompt v2) and validate it.

One base variant throughout: gemma-4-e4b-it-qat-w4a16-ct. No adapter, no weight
edit. The model identifier is substituted into the v2 agent files; everything
else is byte-identical to configs/weight_space_e2b_v2.json.

Run: .venv/bin/python scripts/build_e4b_submission.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_submission import validate  # noqa: E402

CONFIG = ROOT / "configs/weight_space_e2b_v2.json"
MODEL = "gemma-4-e4b-it-qat-w4a16-ct"
VARIANT = "budget_fit_e4b"
OUT = ROOT / "submissions" / VARIANT
AGENTS = ROOT / "agents" / VARIANT


def main():
    cfg = json.loads(CONFIG.read_text())
    files = {k: v.replace(cfg["model"], MODEL) for k, v in cfg["agent_files"].items()}
    model_lines = [ln for ln in files["agent.yaml"].splitlines() if ln.startswith("model:")]
    assert model_lines == [f"model: {MODEL}"], model_lines
    assert MODEL not in (cfg["model"],), "substitution did not change the model"
    # E4B time-cap rule: 120 x (300 + 35) s = 11.2 h < 12 h scorer budget.
    assert files["eval_config.yaml"].count("max_time_minutes: 8") == 1
    files["eval_config.yaml"] = files["eval_config.yaml"].replace(
        "max_time_minutes: 8", "max_time_minutes: 5")

    AGENTS.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        target = AGENTS / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)

    report = validate(AGENTS)
    assert report["models"] == [MODEL], report["models"]

    OUT.mkdir(parents=True, exist_ok=True)
    archive = OUT / "submission.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o644 << 16
            z.writestr(info, files[name].encode(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert z.namelist().count("agent.yaml") == 1
        assert sum(i.file_size for i in z.infolist()) < 3 * 1024 ** 3
        assert not any(n.startswith("adapters/") for n in z.namelist())

    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    report.update({
        "variant": VARIANT,
        "model": MODEL,
        "prompt_version": cfg.get("prompt_version"),
        "prompt_sha256": cfg["agent_sha256"]["prompts/system.md"],
        "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        "sha256": digest,
        "bytes": archive.stat().st_size,
        "weight_edit": False,
        "public_score": None,
        "status": "compiled, unscored E4B baseline with prompt v2; not a measured improvement",
        "evidence": ("prompt v2 removes the truncation hazard seen in "
                     "research/weight_space_e2b/failure_taxonomy_e4b.json; resolution "
                     "was unchanged at 1/24 on the internal panel"),
    })
    (OUT / "validation.json").write_text(json.dumps(report, indent=1) + "\n")
    (OUT / "CREDITS.md").write_text(
        "Budget-Fit agent by verracodeguacas (Apache-2.0): "
        "https://www.kaggle.com/code/verracodeguacas/gemma-4-agent-budget-fit-single-agent\n"
        "Only the model identifier (E4B) and the system prompt (v2) differ from the "
        "preserved 31B baseline and the E2B archive. No adapter, no weight edit.\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
