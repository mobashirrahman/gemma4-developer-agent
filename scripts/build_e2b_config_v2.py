"""Derive a versioned experiment config from v1 plus a system prompt.

Only the system prompt changes. Asserts that every other agent file is
byte-identical to the v1 record, so earlier results stay reproducible and the
difference between configs is exactly the prompt.

Run:
  .venv/bin/python scripts/build_e2b_config_v2.py                 # v2 (default)
  .venv/bin/python scripts/build_e2b_config_v2.py --version 3 \
      --prompt configs/e4b_system_prompt_v3.md --out configs/weight_space_e2b_v3.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "configs/weight_space_e2b.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, default=2)
    ap.add_argument("--prompt", type=Path, default=ROOT / "configs/e2b_system_prompt_v2.md")
    ap.add_argument("--out", type=Path, default=ROOT / "configs/weight_space_e2b_v2.json")
    ap.add_argument("--changelog", default=None, help="one-line summary; defaults to the v2 text")
    args = ap.parse_args()
    PROMPT = args.prompt if args.prompt.is_absolute() else ROOT / args.prompt
    OUT = args.out if args.out.is_absolute() else ROOT / args.out
    v1 = json.loads(V1.read_text())
    prompt = PROMPT.read_text()
    files = dict(v1["agent_files"])
    hashes = dict(v1["agent_sha256"])

    changed = [k for k, v in files.items() if k != "prompts/system.md"]
    for key in changed:
        assert hashlib.sha256(files[key].encode()).hexdigest() == hashes[key], (
            f"v1 agent file {key} does not match its recorded hash; refusing to build v2")

    files["prompts/system.md"] = prompt
    hashes["prompts/system.md"] = hashlib.sha256(prompt.encode()).hexdigest()

    v2 = json.loads(json.dumps(v1))
    v2["agent_files"] = files
    v2["agent_sha256"] = hashes
    v2["prompt_version"] = args.version
    v2["parent_config"] = "configs/weight_space_e2b.json"
    default_changelog = [
        "prompts/system.md: forbid write_file on existing files; it is for new files only",
        "prompts/system.md: require git diff --stat/--numstat before submit_patch",
        "prompts/system.md: abort and restore on >40 net line deletion in an existing file",
        "prompts/system.md: never escalate a failed edit_file match into write_file",
        "prompts/system.md: recover a truncated file with git checkout -- <path>",
        "no change to model, sampling, eval config, tools, splits or budget",
    ]
    v2["changelog"] = [args.changelog] if args.changelog else default_changelog
    v2["rationale"] = (
        "failure_taxonomy.json: 10/24 unchanged attempts had every edit call fail and "
        "10/48 submitted patches delete >=100 lines while adding <=30, including 4,616-line "
        "truncations. Both are prompt-addressable without touching model weights."
    )
    OUT.write_text(json.dumps(v2, indent=2) + "\n")

    assert hashes["prompts/system.md"] == hashlib.sha256(PROMPT.read_text().encode()).hexdigest()

    # Compile-validate with the official compiler, exactly as an archive would be.
    sys.path.insert(0, str(ROOT / "scripts"))
    from build_submission import validate  # noqa: E402

    with tempfile.TemporaryDirectory() as tmp:
        for name, content in files.items():
            target = Path(tmp) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
        compiled = validate(Path(tmp))

    print(json.dumps({
        "compiled": compiled['compiled_agent'],
        "models": compiled['models'],
        "output": str(OUT.relative_to(ROOT)),
        "prompt_bytes": len(prompt.encode()),
        "v1_prompt_bytes": len(files["prompts/system.md"].encode()) if False else len(v1["agent_files"]["prompts/system.md"].encode()),
        "system_md_sha256": hashes["prompts/system.md"],
        "unchanged_files": changed,
    }, indent=1))


if __name__ == "__main__":
    main()
