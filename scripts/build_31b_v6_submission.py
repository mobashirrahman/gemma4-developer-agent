"""Build a guarded 31B submission (baseline or v5 prompt + edit/budget guards).

The scored Budget-Fit baseline (submission 57440472, 0.20 public) supplies the
agent, sampling and tool set. This script changes only:
  * prompts/system.md   -> the chosen guarded prompt
  * agent.yaml          -> drop the three graph tools (they return nothing and
                          the harness advertises them, fighting the prompt)
  * eval_config.yaml    -> explicit per-task call/time caps

No weights and no adapter are changed.

Run:
  .venv/bin/python scripts/build_31b_v6_submission.py \
      --prompt configs/31b_system_prompt_v6a.md --variant budget_fit_31b_v6a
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
GRAPH_TOOLS = {"get_code_neighbors", "search_similar_code", "get_code_subgraph"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--max-calls", type=int, default=32)
    ap.add_argument("--max-minutes", type=int, default=8)
    ap.add_argument("--timeout-seconds", type=int, default=180)
    ap.add_argument("--keep-graph-tools", action="store_true",
                    help="keep the three graph tools declared (for a 9-tool prompt that forbids them)")
    args = ap.parse_args()

    prompt_path = ROOT / args.prompt if not args.prompt.is_absolute() else args.prompt
    out = ROOT / "submissions" / args.variant
    agents = ROOT / "agents" / args.variant

    files = {name: (BASE / name).read_text() for name in
             ("agent.yaml", "eval_config.yaml", "configs/sampling.yaml")}

    lines = files["agent.yaml"].splitlines(True)
    kept, dropped = [], []
    for line in lines:
        name = line.strip().lstrip("- ").strip()
        (dropped if name in GRAPH_TOOLS else kept).append(line)
    if args.keep_graph_tools:
        assert len(dropped) == 3, dropped
    else:
        assert len(dropped) == 3, dropped
        files["agent.yaml"] = "".join(kept)

    files["eval_config.yaml"] = (
        "evaluation:\n"
        f"  timeout_seconds: {args.timeout_seconds}\n"
        f"  max_tool_calls: {args.max_calls}\n"
        f"  max_time_minutes: {args.max_minutes}\n"
        "  max_turns: 80\n"
    )

    files["prompts/system.md"] = prompt_path.read_text()
    assert f"{args.max_calls} tool calls" in files["prompts/system.md"]
    if not args.keep_graph_tools:
        assert "search_similar_code" not in files["prompts/system.md"]

    agents.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        target = agents / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)

    report = validate(agents)
    assert report["models"] == [MODEL], report["models"]

    out.mkdir(parents=True, exist_ok=True)
    archive = out / "submission.zip"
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
        "variant": args.variant,
        "model": MODEL,
        "base_agent": "agents/budget_fit (submission 57440472 = 0.20 public)",
        "prompt": str(prompt_path.relative_to(ROOT)),
        "prompt_sha256": hashlib.sha256(files["prompts/system.md"].encode()).hexdigest(),
        "changed_files": ["prompts/system.md", "agent.yaml", "eval_config.yaml"],
        "changes": {
            "tools_removed": [] if args.keep_graph_tools else sorted(GRAPH_TOOLS),
            "max_time_minutes": args.max_minutes,
            "timeout_seconds": args.timeout_seconds,
            "max_tool_calls": args.max_calls,
        },
        "unchanged": {"configs/sampling.yaml": hashlib.sha256(
            files["configs/sampling.yaml"].encode()).hexdigest()},
        "sha256": digest,
        "bytes": archive.stat().st_size,
        "weight_edit": False,
        "public_score": None,
        "status": "compiled, unscored",
    })
    (out / "validation.json").write_text(json.dumps(report, indent=1) + "\n")
    (out / "CREDITS.md").write_text(
        "Agent config: Budget-Fit by verracodeguacas (Apache-2.0), "
        "https://www.kaggle.com/code/verracodeguacas/gemma-4-agent-budget-fit-single-agent\n"
        f"System prompt: {prompt_path.name}; derived from the scored baseline prompt and the "
        "public budget-aware prompt by flexonafft (Igor Zharov). "
        "No weights changed, no adapter. Baseline: submission 57440472 scored 0.20.\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
