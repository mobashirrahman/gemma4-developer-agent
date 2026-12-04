"""Build the v5 31B submission: budget-aware prompt + token-efficiency fixes.

Changes from the scored Budget-Fit baseline (submission 57440472, 0.20):
  * prompts/system.md  -> configs/31b_system_prompt_v5.md
  * agent.yaml         -> drop the three graph tools (declaring them makes the
                          harness inject "use these for fast navigation", which
                          fights the prompt and, in our traces, returns nothing)
  * eval_config.yaml   -> 12 min session cap, 180 s per command

Sampling and model are unchanged: 8192 output / 4096 thinking is the regime the
reference trajectories were recorded under.

Run: .venv/bin/python scripts/build_31b_v5_submission.py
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

BASE = ROOT / "agents/budget_fit"
PROMPT = ROOT / "configs/31b_system_prompt_v5.md"
VARIANT = "budget_fit_31b_v5"
OUT = ROOT / "submissions" / VARIANT
AGENTS = ROOT / "agents" / VARIANT
MODEL = "gemma-4-31b-it-qat-w4a16-ct"

GRAPH_TOOLS = {"get_code_neighbors", "search_similar_code", "get_code_subgraph"}
EVAL = """evaluation:
  timeout_seconds: 180
  max_tool_calls: 28
  max_time_minutes: 12
  max_turns: 80
"""


def main():
    files = {name: (BASE / name).read_text() for name in
             ("agent.yaml", "eval_config.yaml", "configs/sampling.yaml")}

    # 1. drop the graph tools
    lines = files["agent.yaml"].splitlines(True)
    kept, dropped = [], []
    for line in lines:
        name = line.strip().lstrip("- ").strip()
        (dropped if name in GRAPH_TOOLS else kept).append(line)
    assert len(dropped) == 3, dropped
    files["agent.yaml"] = "".join(kept)

    # 2. budget: the cap is an upper bound, not a bill. See docs/budget_sizing.md.
    files["eval_config.yaml"] = EVAL

    # 3. prompt
    files["prompts/system.md"] = PROMPT.read_text()
    assert "12 minutes" in files["prompts/system.md"]
    assert "search_similar_code" not in files["prompts/system.md"]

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
        "base_agent": "agents/budget_fit (submission 57440472 = 0.20 public)",
        "prompt": str(PROMPT.relative_to(ROOT)),
        "prompt_sha256": hashlib.sha256(files["prompts/system.md"].encode()).hexdigest(),
        "changed_files": ["prompts/system.md", "agent.yaml", "eval_config.yaml"],
        "changes": {
            "tools_removed": sorted(GRAPH_TOOLS),
            "max_time_minutes": 12,
            "timeout_seconds": 180,
            "max_tool_calls": 28,
        },
        "unchanged": {"configs/sampling.yaml": hashlib.sha256(
            files["configs/sampling.yaml"].encode()).hexdigest()},
        "sha256": digest,
        "bytes": archive.stat().st_size,
        "weight_edit": False,
        "public_score": None,
        "status": "compiled, unscored",
    })
    (OUT / "validation.json").write_text(json.dumps(report, indent=1) + "\n")
    (OUT / "CREDITS.md").write_text(
        "Agent config: Budget-Fit by verracodeguacas (Apache-2.0), "
        "https://www.kaggle.com/code/verracodeguacas/gemma-4-agent-budget-fit-single-agent\n"
        "System prompt: derived from the public budget-aware prompt by flexonafft (Igor Zharov), "
        "https://www.kaggle.com/code/flexonafft/gemma-4-budget-aware-coding-agent-v2, "
        "which credits matterhorn3838/gemma-4-superagent; with reproduction, second-site, "
        "truncation, restatement and budget-discipline additions.\n"
        "No weights changed, no adapter. Baseline: submission 57440472 scored 0.20 on this agent config.\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
