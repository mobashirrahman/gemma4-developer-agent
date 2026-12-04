"""Build a 31B prompt submission over the exact scored Budget-Fit config.

Base agent files are the exact Budget-Fit 31B config that scored 0.18 and 0.20
(agents/budget_fit). Only prompts/system.md is replaced, with the public
budget-aware prompt plus three guards from our own trace analysis.

Everything else - model, sampling, eval limits, tool list - is byte-identical,
and the script asserts that.

Run:
  .venv/bin/python scripts/build_31b_merged_submission.py              # merged prompt
  .venv/bin/python scripts/build_31b_merged_submission.py \
      --prompt configs/31b_system_prompt_theirs.md --variant budget_fit_31b_theirs
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_submission import validate  # noqa: E402

BASE = ROOT / "agents/budget_fit"
MODEL = "gemma-4-31b-it-qat-w4a16-ct"

# Recorded in the scored archive: the four agent files of the 0.18/0.20 submission.
FROZEN = {
    "agent.yaml": "680799291cc7d156d06fb7bfb5577f683ccc0d555b00e8ddb662d577f9bfa5e4",
    "eval_config.yaml": "916cf6cb34a6cc3de39837fa72cac681599b9ac2a3ee0b893adadfd36474c531",
    "configs/sampling.yaml": "571a934e89911734927533f1d36cbcc7b8d493592febe63b217e911cf7ed4926",
    "prompts/system.md": "475cc9b7fcc0dc295532f5cb5e1928f26a491f501837ad08b1c79bdbe1a3eaa4",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", type=Path, default=ROOT / "configs/31b_system_prompt_merged.md")
    ap.add_argument("--variant", default="budget_fit_31b_merged")
    args = ap.parse_args()
    PROMPT = args.prompt if args.prompt.is_absolute() else ROOT / args.prompt
    VARIANT = args.variant
    OUT = ROOT / "submissions" / VARIANT
    AGENTS = ROOT / "agents" / VARIANT

    files = {}
    for name in FROZEN:
        data = (BASE / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == FROZEN[name], f"{name} is not the scored baseline"
        files[name] = data.decode()

    assert MODEL in files["agent.yaml"]
    files["prompts/system.md"] = PROMPT.read_text()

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
        "base_agent": "agents/budget_fit (scored 57085975 = 0.18, 57440472 = 0.20)",
        "changed_files": ["prompts/system.md"],
        "unchanged_files": [n for n in FROZEN if n != "prompts/system.md"],
        "prompt_source": "flexonafft/gemma-4-budget-aware-coding-agent-v2 (Igor Zharov), "
                         "which credits matterhorn3838/gemma-4-superagent",
        "prompt_additions": [] if "theirs" in VARIANT else [
            "HARD LIMITS: never write_file an existing file",
            "final check: git diff --stat/--numstat plus a >40-net-line truncation abort",
            "decision rules: never revert a plausible fix to submit an empty patch",
        ],
        "prompt_sha256": hashlib.sha256(files["prompts/system.md"].encode()).hexdigest(),
        "sha256": digest,
        "bytes": archive.stat().st_size,
        "weight_edit": False,
        "public_score": None,
        "status": ("compiled, unscored; verbatim public prompt control"
                   if "theirs" in VARIANT else "compiled, unscored; prompt-only variant of the 0.20 baseline"),
    })
    (OUT / "validation.json").write_text(json.dumps(report, indent=1) + "\n")
    (OUT / "CREDITS.md").write_text(
        "Agent config: Budget-Fit by verracodeguacas (Apache-2.0), "
        "https://www.kaggle.com/code/verracodeguacas/gemma-4-agent-budget-fit-single-agent\n"
        "System prompt: adapted from flexonafft/gemma-4-budget-aware-coding-agent-v2 by Igor Zharov "
        "(https://www.kaggle.com/code/flexonafft/gemma-4-budget-aware-coding-agent-v2), "
        "which credits matterhorn3838/gemma-4-superagent.\n"
        + ("Prompt used verbatim as a control; no weights changed, no adapter. " if "theirs" in VARIANT else
           "Three guards added from our own archived-trace analysis; no weights changed, no adapter. ") +
        "Baseline: submission 57440472 scored 0.20 on this same agent config with the unmodified Budget-Fit prompt.\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
