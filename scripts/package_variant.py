"""Compile and package one agent variant into submissions/<variant>/submission.zip.

This is the generic version of the baseline packager: it does not assume the
credited public archive and refuses symlinks or unexpected binary files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from adk_submission import ModelRegistry, ToolRegistry, compile_submission, discover_declared_models

ROOT = Path(__file__).resolve().parents[1]
TOOLS = {
    "run_command", "read_file", "edit_file", "write_file", "get_status", "submit_patch",
    "get_code_neighbors", "search_similar_code", "get_code_subgraph",
}
MODELS = {
    "gemma-4-31b-it-qat-w4a16-ct", "gemma-4-12b-it-qat-w4a16-ct",
    "gemma-4-e4b-it-qat-w4a16-ct", "gemma-4-e2b-it-qat-w4a16-ct",
}
ALLOWED_SUFFIXES = {".yaml", ".yml", ".md", ".txt", ".py", ".json", ".safetensors", ".jinja"}


def validate(folder: Path):
    models = discover_declared_models(folder)
    assert len(models) == 1 and set(models) <= MODELS, models
    registry = ModelRegistry()
    for model in models:
        registry.register(model, model)
    tools = ToolRegistry()

    def compile_only_tool(**kwargs):
        raise RuntimeError("Compile-only tool must not be executed")

    for name in TOOLS:
        tools.register(name, compile_only_tool)
    agent = compile_submission(folder, tool_registry=tools, model_registry=registry)
    return {
        "compiled_agent": agent.name,
        "models": list(models),
        "compiler": "adk-submission 0.2.13",
        "google_adk": "1.36.1",
        "scope": "Official schema/compiler with placeholder host tools; no model inference or score measured",
    }


def files_in(folder: Path):
    files = []
    for path in sorted(folder.rglob("*")):
        if path.is_dir():
            continue
        assert not path.is_symlink(), f"symlink not allowed: {path}"
        rel = path.relative_to(folder).as_posix()
        assert path.suffix in ALLOWED_SUFFIXES, f"unexpected file type: {rel}"
        files.append((rel, path.read_bytes()))
    assert any(rel == "agent.yaml" for rel, _ in files), "agent.yaml missing"
    return files


def package(variant: str, source: Path, out_root: Path, force: bool = False):
    out = out_root / variant
    archive = out / "submission.zip"
    if archive.exists() and not force:
        raise SystemExit(f"refusing to overwrite {archive} (use --force)")
    report = validate(source)
    files = files_in(source)
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for rel, content in files:
            info = zipfile.ZipInfo(rel, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o644 << 16
            z.writestr(info, content, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert z.namelist().count("agent.yaml") == 1
        assert sum(i.file_size for i in z.infolist()) < 3 * 1024**3
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    report.update({
        "sha256": digest,
        "bytes": archive.stat().st_size,
        "variant": variant,
        "source": str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source),
        "files": [rel for rel, _ in files],
        "public_score": None,
    })
    (out / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "CREDITS.md").write_text(
        "Derived from verracodeguacas/gemma-4-agent-budget-fit-single-agent (Apache-2.0).\n"
        "Prompt-only development variant; unscored until submitted to Kaggle.\n"
    )
    return archive, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--source", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "submissions")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    source = args.source or ROOT / "agents" / args.variant
    archive, report = package(args.variant, source, args.out, args.force)
    print(archive)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
