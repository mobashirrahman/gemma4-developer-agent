"""Scoped small-model week runtime.

This module is both the source of the notebook payload and a CPU-testable
helper library.  The builder embeds everything above ``if __name__`` into one
notebook code cell after injecting ``EXPERIMENT``.

No model, GPU, network or scheduler action happens at import time. Notebooks
run offline from a private local wheelhouse; internet is not enabled.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def distribution_name(spec: str) -> str:
    """Return the normalised distribution name of one requirements line."""
    name = re.split(r"[<>=!~;\[ @]", spec.strip(), maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", name).lower()


def filter_requirements(text: str, repo_short: str) -> str:
    """Drop pip itself and the repository under test from a freeze file."""
    blocked = {"pip", re.sub(r"[-_.]+", "-", repo_short).lower()}
    kept = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            kept.append(line)
            continue
        if stripped.startswith("-"):
            continue
        if distribution_name(stripped) not in blocked:
            kept.append(line)
    return "\n".join(kept).strip() + "\n"


def prepare_requirements(text: str, repo_short: str, pygments_version: str | None = None) -> str:
    """Filter a freeze file and optionally pin Pygments from a source poetry.lock."""
    text = filter_requirements(text, repo_short)
    if pygments_version:
        line = f"pygments=={pygments_version}"
        if re.search(r"(?mi)^pygments\s*==", text):
            text = re.sub(r"(?mi)^pygments\s*==[^\n]*$", line, text)
        else:
            text = text.rstrip("\n") + "\n" + line + "\n"
    return text


def requirements_sha(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()


def is_behavioral_failure(resolved: bool, test_exit_code: int | None, test_output: str | None) -> bool:
    """Exit 1 with at least one failed test and no import/collection failure."""
    text = test_output or ""
    broken = re.search(
        r"ModuleNotFoundError|ImportError|ERROR collecting|errors? during collection",
        text,
        re.I,
    )
    return bool(
        not resolved
        and test_exit_code == 1
        and re.search(r"\b[1-9]\d* failed\b", text)
        and not broken
    )


def arm_block_seconds(arm: dict) -> float:
    """Whole-arm allowance: task budget plus a one-minute teardown margin."""
    return float(arm["limits"].get("max_time_minutes") or 0) * 60 + 60


SMALL_WEEK_WHEELHOUSE_CANDIDATES = (
    "/kaggle/input/datasets/mdmobashirrahman/gemma4-small-week-wheelhouse",
    "/kaggle/input/gemma4-small-week-wheelhouse",
)


def wheel_manifest_hashes(manifest) -> dict:
    """Extract {wheel filename: sha256} from common manifest layouts."""
    if isinstance(manifest, dict):
        for key in ("wheels", "files", "hashes", "wheel_hashes"):
            if isinstance(manifest.get(key), (dict, list)):
                manifest = manifest[key]
                break
    hashes = {}
    if isinstance(manifest, dict):
        for name, value in manifest.items():
            if isinstance(value, str):
                hashes[Path(name).name] = value
            elif isinstance(value, dict):
                digest = value.get("sha256") or value.get("hash") or value.get("digest")
                if isinstance(digest, str):
                    hashes[Path(name).name] = digest
    elif isinstance(manifest, list):
        for item in manifest:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("filename") or item.get("path")
            digest = item.get("sha256") or item.get("hash") or item.get("digest")
            if name and isinstance(digest, str):
                hashes[Path(name).name] = digest
    return hashes


def file_sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_wheel_hashes(wheelhouse: Path, hashes: dict) -> int:
    """Verify every declared .whl exists and matches; return checked count."""
    checked = 0
    for name, expected in hashes.items():
        if not name.endswith(".whl"):
            continue
        path = Path(wheelhouse) / name
        assert path.is_file(), f"wheel missing from private mount: {name}"
        assert file_sha256(path) == expected, f"wheel hash mismatch: {name}"
        checked += 1
    return checked


def resolve_wheelhouse(timeout_seconds: float = 120.0, poll_seconds: float = 3.0) -> Path:
    """Wait up to two minutes for the private offline wheelhouse mount."""
    import time

    deadline = time.monotonic() + timeout_seconds
    while True:
        for raw in SMALL_WEEK_WHEELHOUSE_CANDIDATES:
            candidate = Path(raw)
            if candidate.is_dir() and (candidate / "wheel_manifest.json").is_file():
                return candidate
        if time.monotonic() >= deadline:
            raise FileNotFoundError(
                "wheel_manifest.json not found under " + repr(list(SMALL_WEEK_WHEELHOUSE_CANDIDATES))
            )
        time.sleep(poll_seconds)


def _json_write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str) + "\n")


def run_experiment(EXPERIMENT: dict) -> None:
    """Run controls, then the two arm blocks, for one injected job."""
    import asyncio
    import concurrent.futures
    import dataclasses
    import hashlib
    import shlex
    import subprocess
    import time
    import traceback
    from datetime import datetime, timezone

    from adk_eval_core.tracing import SessionTrace
    from adk_submission import ModelRegistry, VllmConfig, VllmServer
    from google.adk.agents.context_cache_config import ContextCacheConfig
    from google.adk.apps._configs import EventsCompactionConfig
    from swegemma.config import EvalConfig, build_submission_limits
    from swegemma.evaluate import Evaluator
    from swegemma.models import load_tasks
    from swegemma.sandbox import SubprocessManager

    # SESSION_STARTED comes from the notebook env cell, so wheelhouse install and
    # every later stage are charged to the same 2h allowance.
    GLOBAL_CAP_SECONDS = float(EXPERIMENT.get("global_cap_seconds", 7200))
    CONTROL_RUNS = int(EXPERIMENT.get("control_runs", 1))
    PANEL = list(EXPERIMENT["panel"])
    ARM_NAMES = list(EXPERIMENT["arms"])
    ARM_LIMITS = {arm: EXPERIMENT["arms"][arm]["limits"] for arm in ARM_NAMES}
    ARM_FILES = {arm: EXPERIMENT["arms"][arm]["files"] for arm in ARM_NAMES}
    TASK_META = EXPERIMENT["tasks"]
    MODEL_NAME = EXPERIMENT["model"]

    OUT = Path("/kaggle/working") / EXPERIMENT["folder"]
    OUT.mkdir(parents=True, exist_ok=True)
    DATA_DIR = Path("/kaggle/input/competitions/gemma-4-developer-agent")
    if not (DATA_DIR / "tasks.jsonl").exists():
        DATA_DIR = Path("/kaggle/input/gemma-4-developer-agent")
    REPAIR_ROOT = OUT / "repair"
    REQ_ROOT = OUT / "repair" / "requirements"
    RECORDS, BLOCKERS, EXCEPTIONS = [], [], []
    CONTROLS = []
    IMPORT_ORIGINS = []
    stage = "setup"
    server = None
    inference_started = False

    def sha(data) -> str:
        return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()

    def wj(path, value) -> None:
        _json_write(OUT / path, value)

    def paired_analysis() -> dict:
        """Paired completeness/outcome view; stage alone is not a score claim."""
        by_task = {tid: {} for tid in PANEL}
        for rec in RECORDS:
            if rec.get("kind") != "inference":
                continue
            by_task.setdefault(rec["task_id"], {})[rec["arm"]] = rec
        complete_ids = []
        wins = {arm: 0 for arm in ARM_NAMES}
        losses = {arm: 0 for arm in ARM_NAMES}
        ties = 0
        for tid in PANEL:
            rows = by_task.get(tid, {})
            if set(rows) != set(ARM_NAMES):
                continue
            if any(
                row.get("infrastructure_error") or row.get("error")
                for row in rows.values()
            ):
                continue
            complete_ids.append(tid)
            arm_a, arm_b = ARM_NAMES[0], ARM_NAMES[1]
            resolved_a = bool(rows[arm_a].get("resolved"))
            resolved_b = bool(rows[arm_b].get("resolved"))
            if resolved_a and not resolved_b:
                wins[arm_a] += 1
                losses[arm_b] += 1
            elif resolved_b and not resolved_a:
                wins[arm_b] += 1
                losses[arm_a] += 1
            else:
                ties += 1
        measured = {
            arm: sum(
                1
                for rec in RECORDS
                if rec.get("kind") == "inference" and rec.get("arm") == arm
            )
            for arm in ARM_NAMES
        }
        resolved = {
            arm: sum(
                1
                for rec in RECORDS
                if rec.get("kind") == "inference"
                and rec.get("arm") == arm
                and rec.get("resolved")
            )
            for arm in ARM_NAMES
        }
        infra_errors = {
            arm: sum(
                1
                for rec in RECORDS
                if rec.get("kind") == "inference"
                and rec.get("arm") == arm
                and (rec.get("infrastructure_error") or rec.get("error"))
            )
            for arm in ARM_NAMES
        }
        return {
            "total_tasks": len(PANEL),
            "complete_tasks": len(complete_ids),
            "complete_task_ids": complete_ids,
            "all_pairs_measured": len(complete_ids) == len(PANEL),
            "arm_a": ARM_NAMES[0],
            "arm_b": ARM_NAMES[1],
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "measured": measured,
            "resolved": resolved,
            "infra_errors": infra_errors,
        }

    def summary() -> dict:
        return {
            "job_id": EXPERIMENT["job_id"],
            "stage": stage,
            "model": MODEL_NAME,
            "panel": PANEL,
            "arms": ARM_NAMES,
            "controls": CONTROLS,
            "blockers": BLOCKERS,
            "exceptions": EXCEPTIONS,
            "launched": inference_started,
            "global_cap_seconds": GLOBAL_CAP_SECONDS,
            "session_seconds": time.monotonic() - SESSION_STARTED,
            "required_gpu_hours": EXPERIMENT.get("required_gpu_hours", 4),
            "paired": paired_analysis(),
            "note": EXPERIMENT.get("note", "Scoped small-model screen; no scoring-parity claim."),
        }

    def write_summary() -> None:
        wj("summary.json", summary())

    wj("experiment.json", EXPERIMENT)
    ARM_DIRS = {}
    for arm, files in ARM_FILES.items():
        folder = OUT / "agents" / arm
        for name, contents in files.items():
            dest = folder / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(contents)
        ARM_DIRS[arm] = folder
    ARM_HASHES = {
        arm: {rel: sha((ARM_DIRS[arm] / rel).read_bytes()) for rel in files}
        for arm, files in ARM_FILES.items()
    }
    wj("arm_hashes.json", ARM_HASHES)

    # Isolated dependency preparation.  The host interpreter / wheelhouse is untouched:
    # every task gets its own --target directory from the pinned offline wheelhouse.
    original_exec = SubprocessManager.exec
    stage = "repair"
    try:
        wheelhouse = resolve_wheelhouse(120)
        manifest_bytes = (wheelhouse / "wheel_manifest.json").read_bytes()
        manifest_digest = sha(manifest_bytes)
        expected_digest = EXPERIMENT.get("dependency_manifest_sha256")
        assert expected_digest and manifest_digest == expected_digest, "wheel manifest digest mismatch"
        manifest = json.loads(manifest_bytes)
        wheel_hashes = wheel_manifest_hashes(manifest)
        checked = (
            verify_wheel_hashes(wheelhouse, wheel_hashes)
            if EXPERIMENT.get("verify_wheel_hashes", True)
            else 0
        )
        wj(
            "wheelhouse.json",
            {
                "path": str(wheelhouse),
                "manifest_sha256": manifest_digest,
                "manifest_sha256_expected": expected_digest,
                "wheel_hashes_declared": len(wheel_hashes),
                "wheel_hashes_verified": checked,
                "offline": True,
            },
        )
    except Exception:
        EXCEPTIONS.append(traceback.format_exc())
        stage = "blocked"
        write_summary()
        SubprocessManager.exec = original_exec
        raise
    repair_records = []
    REPAIR_ROOT.mkdir(parents=True, exist_ok=True)
    REQ_ROOT.mkdir(parents=True, exist_ok=True)
    for tid in PANEL:
        meta = TASK_META[tid]
        req_text = prepare_requirements(
            meta["requirements"],
            meta["repo_short"],
            meta.get("pygments_version"),
        )
        digest = requirements_sha(req_text)
        if meta.get("requirements_sha256"):
            assert digest == meta["requirements_sha256"], f"requirements changed for {tid}"
        req_file = REQ_ROOT / f"{tid}.txt"
        req_file.write_text(req_text)
        target = REPAIR_ROOT / tid
        target.mkdir(parents=True, exist_ok=True)
        record = {
            "task_id": tid,
            "recipe_key": meta.get("recipe_key"),
            "repo_short": meta.get("repo_short"),
            "pygments_version": meta.get("pygments_version"),
            "requirements_sha256": digest,
            "target": str(target),
            "wheelhouse": str(wheelhouse),
            "returncode": None,
            "timed_out": False,
            "stdout_tail": "",
            "stderr_tail": "",
        }
        if req_text.strip():
            started = time.monotonic()
            try:
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "install",
                        "--no-index",
                        "--find-links",
                        str(wheelhouse),
                        "--target",
                        str(target),
                        "--no-deps",
                        "-r",
                        str(req_file),
                        "--disable-pip-version-check",
                        "--no-warn-script-location",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
                record.update(
                    returncode=proc.returncode,
                    stdout_tail=proc.stdout[-2000:],
                    stderr_tail=proc.stderr[-2000:],
                )
            except subprocess.TimeoutExpired as exc:
                record.update(
                    returncode=-9,
                    timed_out=True,
                    stdout_tail=(getattr(exc, "stdout", "") or "")[-2000:]
                    if isinstance(getattr(exc, "stdout", ""), str)
                    else "",
                    stderr_tail=(getattr(exc, "stderr", "") or "")[-2000:]
                    if isinstance(getattr(exc, "stderr", ""), str)
                    else "",
                )
            except Exception:
                record.update(
                    returncode=-1,
                    stdout_tail="",
                    stderr_tail=traceback.format_exc()[-2000:],
                )
            record["seconds"] = time.monotonic() - started
        for shim, text in EXPERIMENT.get("shims", {}).items():
            (target / shim).write_text(text)
        repair_records.append(record)
        wj("environment_repair.json", repair_records)
        if record["timed_out"] or record["returncode"] not in (0, None):
            BLOCKERS.append(
                {
                    "task_id": tid,
                    "stage": "repair",
                    "error": "dependency preparation failed; blocked before model load",
                }
            )
            stage = "blocked"
            write_summary()
            SubprocessManager.exec = original_exec
            raise RuntimeError(f"dependency preparation failed for {tid}")

    all_tasks = {t.instance_id: t for t in load_tasks(DATA_DIR / "tasks.jsonl")}
    panel = [all_tasks[i] for i in PANEL]
    assert len(panel) == len(PANEL), "panel task missing"

    CURRENT = {"task_id": None, "repo_short": "", "probed": False}

    def repaired_exec(self, sandbox_id, command, *args, **kwargs):
        workspace = self.sandboxes[sandbox_id]["workspace"]
        tid = CURRENT["task_id"]
        target = REPAIR_ROOT / tid if tid else REPAIR_ROOT
        paths = [str(workspace / "src"), str(workspace), str(target)]
        prefix = "export PYTHONPATH=" + shlex.quote(":".join(paths)) + "\n"
        if tid and not CURRENT["probed"]:
            CURRENT["probed"] = True
            modules = ["requests", "httpx", "fastapi", "rich", "pygments"]
            probe = (
                "import importlib.util,json; print(json.dumps({m: getattr(importlib.util.find_spec(m), "
                '"origin", None) for m in %r}))' % modules
            )
            try:
                observed = original_exec(
                    self, sandbox_id, prefix + "python3 -s -c " + shlex.quote(probe)
                )
                IMPORT_ORIGINS.append(
                    {
                        "task_id": tid,
                        "repo_short": CURRENT["repo_short"],
                        "repair_target": str(target),
                        "module_origins": observed.stdout,
                        "probe_error": observed.stderr,
                    }
                )
            except Exception:
                IMPORT_ORIGINS.append(
                    {
                        "task_id": tid,
                        "repo_short": CURRENT["repo_short"],
                        "repair_target": str(target),
                        "probe_error": traceback.format_exc(),
                    }
                )
            wj("import_origins.json", IMPORT_ORIGINS)
        return original_exec(self, sandbox_id, prefix + command, *args, **kwargs)

    SubprocessManager.exec = repaired_exec

    def _int(value):
        return None if value is None else int(value)

    def _num(value):
        return None if value is None else float(value)

    def config_for(folder, result_dir, limits, models):
        limits_obj, constraints = build_submission_limits()
        return EvalConfig(
            tasks_path=DATA_DIR / "tasks.jsonl",
            snapshots_dir=DATA_DIR / "snapshots",
            results_dir=result_dir,
            submission_dir=folder,
            models=models,
            sandbox="subprocess",
            timeout_seconds=_int(limits.get("timeout_seconds")),
            max_tool_calls=_int(limits.get("max_tool_calls")),
            max_time_minutes=_num(limits.get("max_time_minutes")),
            max_turns=_int(limits.get("max_turns")),
            limits=limits_obj,
            generation_constraints=constraints,
            context_cache_config=ContextCacheConfig(
                min_tokens=2048, ttl_seconds=1800, cache_intervals=10
            ),
            events_compaction_config=EventsCompactionConfig(
                compaction_interval=15,
                overlap_size=2,
                token_threshold=14336,
                event_retention_size=5,
            ),
            graph_dir=str(DATA_DIR / "graphs"),
            embeddings_dir=str(DATA_DIR / "embeddings"),
            wheels_dir=DATA_DIR / "wheels",
            verbose=False,
            display_mode="quiet",
        )

    def run_sync(fn, **kwargs):
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(lambda: asyncio.run(fn(**kwargs))).result()

    def save_record(kind, arm, task, result=None, error=None, run=1):
        rec = {
            "kind": kind,
            "arm": arm,
            "task_id": task.instance_id,
            "repo": task.repo,
            "run": run,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "session_elapsed_seconds": time.monotonic() - SESSION_STARTED,
        }
        if result is not None:
            data = result.model_dump(exclude={"trace"})
            folder = OUT / kind / arm
            folder.mkdir(parents=True, exist_ok=True)
            stem = f"{task.instance_id}.r{run}"
            (folder / (stem + ".json")).write_text(
                json.dumps(data, indent=2, default=str) + "\n"
            )
            (folder / (stem + ".patch")).write_text(result.agent_patch or "")
            (folder / (stem + ".test_output.txt")).write_text(result.test_output or "")
            rec.update(
                {
                    k: data.get(k)
                    for k in (
                        "resolved",
                        "test_exit_code",
                        "duration_seconds",
                        "tool_calls",
                        "total_llm_calls",
                    )
                }
            )
            # BaseTaskResult in the wheel names these error_message / trace_path.
            rec["error"] = data.get("error") or data.get("error_message")
            rec["trace_json_path"] = data.get("trace_json_path") or data.get("trace_path")
            rec["patch_chars"] = len(result.agent_patch or "")
            rec["test_output_chars"] = len(result.test_output or "")
        if error is not None:
            rec.update(resolved=False, error=error, infrastructure_error=True)
        RECORDS.append(rec)
        wj("records.json", RECORDS)
        write_summary()
        return rec

    def evaluation_only(evaluator, patch):
        async def provided(*args, **kwargs):
            return patch, None, SessionTrace()

        evaluator._run_agent_sandbox = provided
        return evaluator

    def run_control(task, label, patch):
        CURRENT.update(
            task_id=task.instance_id,
            repo_short=task.repo.split("/")[-1],
            probed=False,
        )
        evaluator = evaluation_only(
            Evaluator(
                config_for(
                    ARM_DIRS[ARM_NAMES[0]],
                    OUT / "controls" / label,
                    ARM_LIMITS[ARM_NAMES[0]],
                    ModelRegistry(),
                )
            ),
            patch,
        )
        try:
            result = run_sync(evaluator.evaluate_task, task=task)
            save_record("controls", label, task, result)
            return result
        except Exception:
            save_record("controls", label, task, error=traceback.format_exc())
            return None
        finally:
            try:
                evaluator.docker.cleanup_all()
            except Exception:
                pass

    try:
        stage = "controls"
        for task in panel:
            if time.monotonic() - SESSION_STARTED > GLOBAL_CAP_SECONDS:
                BLOCKERS.append(
                    {"task_id": task.instance_id, "stage": "controls", "error": "global 2h cap"}
                )
                break
            outcomes = {}
            for label, patch in (("gold", task.patch or ""), ("empty", "")):
                outcomes[label] = [
                    run_control(task, label, patch) for _ in range(CONTROL_RUNS)
                ]
            gold = outcomes["gold"]
            empty = outcomes["empty"]
            gold_ok = len(gold) == CONTROL_RUNS and all(
                r is not None and r.resolved and r.test_exit_code == 0 for r in gold
            )
            empty_ok = len(empty) == CONTROL_RUNS and all(
                r is not None
                and is_behavioral_failure(r.resolved, r.test_exit_code, r.test_output)
                for r in empty
            )
            valid = bool(gold_ok and empty_ok)
            controls = {
                "task_id": task.instance_id,
                "valid": valid,
                "reason": "valid"
                if valid
                else ("gold not resolved/exit0 or empty not exit1 behavioral failure"),
                "gold_exits": [None if r is None else r.test_exit_code for r in gold],
                "empty_exits": [None if r is None else r.test_exit_code for r in empty],
                "empty_behavioral": [
                    None
                    if r is None
                    else is_behavioral_failure(r.resolved, r.test_exit_code, r.test_output)
                    for r in empty
                ],
            }
            CONTROLS.append(controls)
            wj("controls.json", CONTROLS)
            if not valid:
                BLOCKERS.append(
                    {"task_id": task.instance_id, "stage": "controls", "error": controls["reason"]}
                )
        if len(CONTROLS) != len(panel) or not all(c["valid"] for c in CONTROLS):
            stage = "blocked"
            raise RuntimeError(
                "CPU preflight invalid for %d/%d tasks; aborting before model load."
                % (sum(c["valid"] for c in CONTROLS), len(panel))
            )

        stage = "server"
        import litellm
        import torch

        assert torch.cuda.device_count() == 4, "official route requires L4 x4"
        litellm.drop_params = True
        candidates = [
            Path("/kaggle/input/models/google/gemma-4") / case / MODEL_NAME / "2"
            for case in ("other", "Other")
        ]
        model_path = next((p for p in candidates if (p / "config.json").exists()), None)
        if model_path is None:
            configs = list(Path("/kaggle/input").glob(f"**/{MODEL_NAME}/**/config.json"))
            assert configs, "model mount not found"
            model_path = configs[0].parent
        server = VllmServer(
            VllmConfig(
                model=str(model_path),
                port=8000,
                host="127.0.0.1",
                tool_call_parser="gemma4",
                reasoning_parser="gemma4",
                max_model_len=32768,
                dtype="bfloat16",
                gpu_memory_utilization=0.8,
                enable_auto_tool_choice=True,
                enable_lora=False,
                tensor_parallel_size=4,
                startup_timeout=900,
                extra_args=["--seed", "3407"],
            )
        )
        server.start()
        models = server.create_model_registry(
            aliases=[MODEL_NAME], model_prefix="openai/", api_key="EMPTY"
        )
        stage = "inference"
        inference_started = True

        completed = True
        plan = []
        paired = {}
        for index, task in enumerate(panel):
            shift = index % len(ARM_NAMES)
            order = ARM_NAMES[shift:] + ARM_NAMES[:shift]
            needed = sum(arm_block_seconds(EXPERIMENT["arms"][arm]) for arm in order)
            plan.append(
                {
                    "task_id": task.instance_id,
                    "arm_order": order,
                    "require_remaining_seconds_for_block": needed,
                    "limits": {arm: ARM_LIMITS[arm] for arm in order},
                }
            )
            paired[task.instance_id] = {
                arm: {"status": "unmeasured", "paired_key": task.instance_id}
                for arm in ARM_NAMES
            }
            if GLOBAL_CAP_SECONDS - (time.monotonic() - SESSION_STARTED) < needed:
                stage = "time_cap"
                BLOCKERS.append(
                    {
                        "task_id": task.instance_id,
                        "stage": "inference",
                        "error": "insufficient remaining 2h budget for whole arm block",
                    }
                )
                completed = False
                break
            CURRENT.update(
                task_id=task.instance_id,
                repo_short=task.repo.split("/")[-1],
                probed=False,
            )
            for arm in order:
                cfg = config_for(
                    ARM_DIRS[arm], OUT / "inference" / arm, ARM_LIMITS[arm], models
                )
                evaluator = Evaluator(cfg)
                try:
                    result = run_sync(evaluator.evaluate_task, task=task)
                    paired[task.instance_id][arm] = save_record(
                        "inference", arm, task, result
                    )
                except Exception:
                    paired[task.instance_id][arm] = save_record(
                        "inference", arm, task, error=traceback.format_exc()
                    )
                finally:
                    try:
                        evaluator.docker.cleanup_all()
                    except Exception:
                        pass
                wj("paired_index.json", paired)
        wj("plan.json", plan)
        if completed:
            stage = (
                "complete"
                if paired_analysis()["all_pairs_measured"]
                else "complete_with_errors"
            )
    except Exception:
        EXCEPTIONS.append(traceback.format_exc())
        if stage != "blocked":
            stage = "blocked"
        raise
    finally:
        if server is not None:
            try:
                try:
                    (OUT / "vllm.log").write_text(server._read_captured_output())
                except Exception:
                    (OUT / "vllm.log").write_text(traceback.format_exc())
            finally:
                try:
                    server.stop()
                except Exception:
                    pass
        write_summary()
        try:
            SubprocessManager.exec = original_exec
        except Exception:
            pass
        analysis = paired_analysis()
        print(
            json.dumps(
                {
                    "stage": stage,
                    "controls_valid": sum(bool(c["valid"]) for c in CONTROLS),
                    "controls_total": len(panel),
                    "records": len(RECORDS),
                    "all_pairs_measured": analysis["all_pairs_measured"],
                    "complete_tasks": analysis["complete_tasks"],
                    "of": analysis["total_tasks"],
                    "launched": inference_started,
                    "session_seconds": time.monotonic() - SESSION_STARTED,
                }
            ),
            flush=True,
        )


def self_test() -> None:
    raw = "pip==1\nPygments==2.0\nrich==1.0\npytest==9\nrequests==2\n"
    filtered = filter_requirements(raw, "rich")
    assert "pip" not in filtered and "rich==" not in filtered
    assert "pygments==2.0" in filtered.lower() and "pytest==9" in filtered
    prepared = prepare_requirements(raw, "rich", "2.18.0")
    assert "pygments==2.18.0" in prepared.lower()
    assert requirements_sha(prepared) == requirements_sha(prepared)
    assert arm_block_seconds({"limits": {"max_time_minutes": 6}}) == 420
    assert is_behavioral_failure(False, 1, "1 failed, 3 passed")
    assert not is_behavioral_failure(False, 1, "ModuleNotFoundError: x")
    assert not is_behavioral_failure(True, 0, "4 passed")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        wheel = folder / "demo-1-py3-none-any.whl"
        wheel.write_bytes(b"wheel-bytes")
        digest = file_sha256(wheel)
        assert wheel_manifest_hashes({"wheels": {"demo-1-py3-none-any.whl": digest}}) == {
            "demo-1-py3-none-any.whl": digest
        }
        assert wheel_manifest_hashes([{"name": "demo-1-py3-none-any.whl", "sha256": digest}]) == {
            "demo-1-py3-none-any.whl": digest
        }
        assert verify_wheel_hashes(folder, {"demo-1-py3-none-any.whl": digest}) == 1
    print("small_model_remote self-test ok")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        parser.error("this module is embedded by scripts/build_small_model_week.py")
