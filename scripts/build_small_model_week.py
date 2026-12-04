#!/usr/bin/env python3
"""Build the scoped seven-day small-model experiment (CPU only).

Every job is one private 2h L4x4 notebook plus two model-specific submission
archives.  The parent owns queueing, dates and submission; this script only
materialises configs, compile checks and notebook/metadata hashes.
"""
from __future__ import annotations

import ast
import hashlib
import json
import pprint
import re
import subprocess
import sys
import tarfile
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_task_envs as bte  # noqa: E402
import small_model_remote as runtime  # noqa: E402
from make_adapter_check_notebook import CELLS as BASE_CELLS  # noqa: E402
from package_variant import package  # noqa: E402
from teacher import common as c  # noqa: E402

BASELINE_FILE = ROOT / "experiments" / "rich_arms" / "baseline.json"
PINNED_METADATA = ROOT / "notebooks" / "opus_ws_e4b-base-v2" / "kernel-metadata.json"
VALIDATED = ROOT / "research" / "analysis" / "validated_panel.json"
V2 = ROOT / "research" / "analysis" / "validated_panel_v2.json"
TASKS_FILE = ROOT / "data" / "competition" / "tasks.jsonl"
SHIMS = ROOT / "data" / "competition" / "docker"
WHEELS = ROOT / "data" / "small_model_week_wheels"
WHEEL_DATASET = "mdmobashirrahman/gemma4-small-week-wheelhouse"

E4B = "gemma-4-e4b-it-qat-w4a16-ct"
E2B = "gemma-4-e2b-it-qat-w4a16-ct"
MODEL_SOURCE = {
    E4B: "google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2",
    E2B: "google/gemma-4/Other/gemma-4-e2b-it-qat-w4a16-ct/2",
}

PANEL_A = [
    "rich_3518",
    "rich_3278",
    "fastapi_14487",
    "fastapi_9555",
    "requests_6644",
    "httpx_3672",
]
PANEL_B = [
    "rich_3935",
    "rich_3180",
    "fastapi_15589",
    "fastapi_13537",
    "requests_7315",
    "requests_7205",
]

COMPACT_PROMPT = """You are an expert software engineer. Resolve the task with the smallest correct source edit.

1. Locate the exact identifiers, strings, and files named in the problem statement. Read the relevant implementation before editing. If the file is not obvious, use run_command with git grep for an exact identifier.
2. Decide the minimal behavior change. Do not refactor, and never edit tests.
3. Use edit_file with an exact anchor copied from the file you read; keep the edit tight.
4. Inspect the diff with git diff to confirm only the intended source changed.
5. Run the most targeted test you can name when it is useful. Ignore unrelated pre-existing failures.
6. Call submit_patch with a non-empty patch, then reply with a one-line summary and the word Done.

If a targeted test cannot run because of a pre-existing environment problem, rely on the inspected diff and submit anyway.

Prefer direct source edits over exploration. Do not modify tests or non-source files."""

VISIBLE_NOTES = COMPACT_PROMPT + """

After each observation, write exactly one short visible progress note: your current hypothesis and the single next step. Keep it brief. Do not include private reasoning."""

TOOLS_COMPACT = [
    "run_command",
    "read_file",
    "edit_file",
    "write_file",
    "get_status",
    "submit_patch",
]

# (job id, model, arm A, arm B, panel name, short title)
JOBS = [
    ("01", E4B, "baseline", "compact4096", "A", "E4B baseline vs compact4096 on panel A"),
    ("02", E2B, "baseline", "compact4096", "A", "E2B baseline vs compact4096 on panel A"),
    ("03", E4B, "compact4096", "compact1024", "A", "E4B compact4096 vs compact1024 on panel A"),
    ("04", E4B, "compact1024", "compact0", "A", "E4B compact1024 vs compact0 on panel A"),
    ("05", E4B, "compact1024", "visible_notes1024", "A", "E4B compact1024 vs visible notes on panel A"),
    ("06", E4B, "compact1024", "compact1024_8min", "A", "E4B compact1024 vs 8min on panel A"),
    ("07", E4B, "baseline", "compact1024", "B", "E4B baseline vs compact1024 on panel B"),
]


def sha(text) -> str:
    return hashlib.sha256(text if isinstance(text, bytes) else text.encode()).hexdigest()


def baseline_files(model: str) -> dict:
    baseline = json.loads(BASELINE_FILE.read_text())
    files = dict(baseline["files"])
    old = "model: gemma-4-31b-it-qat-w4a16-ct"
    assert files["agent.yaml"].count(old) == 1
    files["agent.yaml"] = files["agent.yaml"].replace(old, f"model: {model}")
    # Model-only substitution: prompt, sampling and all other bytes stay put.
    assert files["prompts/system.md"] == baseline["files"]["prompts/system.md"]
    assert files["configs/sampling.yaml"] == baseline["files"]["configs/sampling.yaml"]
    assert files["eval_config.yaml"] == baseline["files"]["eval_config.yaml"]
    return files


def compact_files(model: str, thinking_budget: int, minutes: int, prompt: str) -> dict:
    agent = (
        "name: swe_agent\n"
        f"model: {model}\n"
        "instruction: !include prompts/system.md\n"
        "tools:\n"
        + "".join(f"  - {tool}\n" for tool in TOOLS_COMPACT)
        + "generate_content_config: !include configs/sampling.yaml\n"
    )
    eval_config = (
        "evaluation:\n"
        "  timeout_seconds: 180\n"
        "  max_tool_calls: 1000\n"
        f"  max_time_minutes: {minutes}\n"
        "  max_turns: 500\n"
    )
    sampling = (
        "temperature: 0.2\n"
        "top_p: 0.95\n"
        "max_output_tokens: 8192\n"
        "thinking_config:\n"
        f"  thinking_budget: {thinking_budget}\n"
        "  include_thoughts: true\n"
    )
    return {
        "agent.yaml": agent,
        "eval_config.yaml": eval_config,
        "configs/sampling.yaml": sampling,
        "prompts/system.md": prompt + "\n",
    }


def make_arms(model: str) -> dict:
    baseline = {
        "files": baseline_files(model),
        "limits": dict(json.loads(BASELINE_FILE.read_text())["limits"]),
    }
    arms = {"baseline": baseline}
    for name, budget, minutes, prompt in (
        ("compact4096", 4096, 6, COMPACT_PROMPT),
        ("compact1024", 1024, 6, COMPACT_PROMPT),
        ("compact0", 0, 6, COMPACT_PROMPT),
        ("visible_notes1024", 1024, 6, VISIBLE_NOTES),
        ("compact1024_8min", 1024, 8, COMPACT_PROMPT),
    ):
        arms[name] = {
            "files": compact_files(model, budget, minutes, prompt),
            "limits": {
                "timeout_seconds": 180.0,
                "max_tool_calls": 1000.0,
                "max_time_minutes": float(minutes),
                "max_turns": 500.0,
            },
        }
    assert len(COMPACT_PROMPT) <= 1100, len(COMPACT_PROMPT)
    assert 900 <= len(COMPACT_PROMPT) <= 1100, len(COMPACT_PROMPT)
    return arms


def pygments_from_poetry(task: dict) -> str:
    repo = c.REPOS / "rich"
    result = subprocess.run(
        ["git", "-C", str(repo), "show", f"{task['base_commit']}:poetry.lock"],
        capture_output=True,
        text=True,
    )
    text = result.stdout if result.returncode == 0 else ""
    if not text:
        snapshot = ROOT / "data" / "competition" / "snapshots" / f"{task['instance_id']}.tgz"
        if snapshot.exists():
            with tarfile.open(snapshot, "r:gz") as archive:
                for member in archive:
                    if member.name.endswith("poetry.lock"):
                        text = archive.extractfile(member).read().decode("utf-8", "replace")
                        break
    assert text, "poetry.lock not available for Rich override"
    for block in text.split("[[package]]"):
        if re.search(r'name\s*=\s*"pygments"', block):
            match = re.search(r'version\s*=\s*"([^"]+)"', block)
            assert match, "pygments version missing from poetry.lock"
            return match.group(1)
    raise AssertionError("pygments package missing from poetry.lock")


def task_metadata(tasks: dict) -> dict:
    metadata = {}
    for tid in PANEL_A + PANEL_B:
        task = tasks[tid]
        recipe = bte.recipe(task)
        key = bte.key(recipe)
        freeze_path = bte.ENVS / key / "freeze.txt"
        assert freeze_path.is_file(), f"missing task env freeze: {freeze_path}"
        raw = freeze_path.read_text()
        repo_short = c.repo_short(task)
        pygments = pygments_from_poetry(task) if repo_short == "rich" else None
        prepared = runtime.prepare_requirements(raw, repo_short, pygments)
        metadata[tid] = {
            "repo": task["repo"],
            "repo_short": repo_short,
            "recipe_key": key,
            "requirements": raw,
            "pygments_version": pygments,
            "requirements_sha256": runtime.requirements_sha(prepared),
        }
    return metadata


def render_notebook(experiment: dict, source: str) -> nbformat.NotebookNode:
    runtime_source = source.split('\nif __name__ == "__main__":')[0]
    runtime_source = runtime_source.replace("from __future__ import annotations\n", "")
    intro = (
        f"# Small-model week job {experiment['job_id']}\n\n"
        f"Private 2h L4x4 screen for `{experiment['model']}`. Panel {experiment['panel_name']}: "
        f"`{', '.join(experiment['panel'])}`. Arms: `{', '.join(experiment['arms'])}`.\n\n"
        "Setup, offline dependency preparation and all six gold/empty controls are charged to the "
        "2h global budget. Any invalid control aborts before model load. Per-task requirements are "
        "installed with `pip --target --no-index --find-links <private wheelhouse>` (no host mutation "
        "and no internet); Rich Pygments comes from its base `poetry.lock`. The official route uses "
        "vLLM TP4 on port 8000 with no adapters, and the server is always stopped with its log and "
        "summary retained. No scoring-parity claim."
    )
    cells = [nbformat.v4.new_markdown_cell(intro)]
    for key in ("env", "install"):
        cells.append(nbformat.v4.new_code_cell(BASE_CELLS[key].strip()))
    payload = (
        "EXPERIMENT = "
        + pprint.pformat(experiment, width=120, sort_dicts=False)
        + "\n\n"
        + runtime_source.strip()
        + "\n\nrun_experiment(EXPERIMENT)\n"
    )
    cells.append(nbformat.v4.new_code_cell(payload))
    for cell in cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
    notebook = nbformat.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            }
        },
    )
    nbformat.validate(notebook)
    return notebook


def main() -> None:
    baseline = json.loads(BASELINE_FILE.read_text())
    tasks = {json.loads(line)["instance_id"]: json.loads(line) for line in TASKS_FILE.open()}
    validated = set(json.loads(VALIDATED.read_text())["validated"])
    v2 = json.loads(V2.read_text())
    heldout = set(v2.get("split", {}).get("heldout_eval", []))
    assert set(PANEL_A) <= validated and set(PANEL_B) <= validated
    assert not (set(PANEL_B) & heldout), "panel B must never use heldout tasks"
    assert not (set(PANEL_A) & set(PANEL_B)), "panels must be disjoint"
    assert len(PANEL_A) == len(PANEL_B) == 6

    shims = {
        name: (SHIMS / name).read_text()
        for name in ("imp.py", "telnetlib.py")
        if (SHIMS / name).is_file()
    }
    assert set(shims) == {"imp.py", "telnetlib.py"}
    manifest_path = WHEELS / "wheel_manifest.json"
    assert manifest_path.is_file(), "root must create data/small_model_week_wheels/wheel_manifest.json first"
    manifest_bytes = manifest_path.read_bytes()
    json.loads(manifest_bytes)
    dependency_manifest_sha256 = sha(manifest_bytes)
    task_meta = task_metadata(tasks)
    arms_cache = {model: make_arms(model) for model in (E4B, E2B)}
    source = (ROOT / "scripts" / "small_model_remote.py").read_text()
    metadata_template = json.loads(PINNED_METADATA.read_text())

    jobs_out = []
    for job_id, model, arm_a, arm_b, panel_name, title in JOBS:
        folder_name = f"small_week_{job_id}"
        panel = PANEL_A if panel_name == "A" else PANEL_B
        experiment = {
            "job_id": job_id,
            "folder": folder_name,
            "model": model,
            "panel_name": panel_name,
            "panel": list(panel),
            "panels": {panel_name: list(panel)},
            "arms": [arm_a, arm_b],
            "panel_arms": [arm_a, arm_b],
            "global_cap_seconds": 7200,
            "control_runs": 1,
            "required_gpu_hours": 4,
            "dependency_manifest_sha256": dependency_manifest_sha256,
            "wheelhouse_dataset": WHEEL_DATASET,
            "verify_wheel_hashes": True,
            "note": "Scoped offline small-model week; host-side screen, no scoring-parity claim.",
            "tasks": {tid: task_meta[tid] for tid in panel},
            "shims": shims,
        }
        experiment["arms"] = {
            arm: arms_cache[model][arm] for arm in (arm_a, arm_b)
        }
        for cfg in experiment["arms"].values():
            model_lines = re.findall(r"^model: (.+)$", cfg["files"]["agent.yaml"], re.M)
            assert model_lines == [model], (job_id, model_lines)

        notebook_dir = ROOT / "notebooks" / folder_name
        notebook_dir.mkdir(parents=True, exist_ok=True)
        notebook = render_notebook(experiment, source)
        notebook_path = notebook_dir / "experiment.ipynb"
        nbformat.write(notebook, notebook_path)
        assert notebook_path.stat().st_size < 1_000_000, notebook_path.stat().st_size

        metadata = dict(metadata_template)
        dataset_sources = list(metadata.get("dataset_sources", []))
        if WHEEL_DATASET not in dataset_sources:
            dataset_sources.append(WHEEL_DATASET)
        metadata.update(
            {
                "id": f"mdmobashirrahman/gemma-4-small-week-{job_id}",
                "title": f"Gemma 4 Small Week {job_id}",
                "code_file": "experiment.ipynb",
                "is_private": True,
                "enable_gpu": True,
                "enable_internet": False,
                "dataset_sources": dataset_sources,
                "model_sources": [MODEL_SOURCE[model]],
            }
        )
        assert metadata["enable_internet"] is False and WHEEL_DATASET in metadata["dataset_sources"]
        metadata_path = notebook_dir / "kernel-metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

        agent_root = ROOT / "agents" / folder_name
        for arm, cfg in experiment["arms"].items():
            for rel, text in cfg["files"].items():
                dest = agent_root / arm / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(text)

        submission_root = ROOT / "submissions" / folder_name
        for arm in experiment["arms"]:
            package(arm, agent_root / arm, submission_root, force=True)

        jobs_out.append(
            {
                "id": job_id,
                "folder": f"notebooks/{folder_name}",
                "kernel": metadata["id"],
                "timeout_seconds": 7200,
                "required_gpu_hours": 4,
                "notebook_sha256": sha(notebook_path.read_bytes()),
                "metadata_sha256": sha(metadata_path.read_bytes()),
                "panels": {panel_name: list(panel)},
                "arms": [arm_a, arm_b],
                "model": model,
            }
        )

    assert len(jobs_out) == 7
    assert sum(job["required_gpu_hours"] for job in jobs_out) == 28
    out = ROOT / "experiments" / "small_model_week_jobs.json"
    out.write_text(json.dumps(jobs_out, indent=2) + "\n")

    # Re-read every generated notebook as a final nbformat/AST validation.
    for job in jobs_out:
        notebook = nbformat.read(ROOT / job["folder"] / "experiment.ipynb", as_version=4)
        nbformat.validate(notebook)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                ast.parse(cell.source)
    print(json.dumps({"jobs": len(jobs_out), "quota_hours": 28, "output": str(out)}))


if __name__ == "__main__":
    main()
