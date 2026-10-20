"""Package an optimized system prompt as a candidate archive.

Default: GPT-6 Luna v1 (configs/optimized_prompt.md). Pass --prompt-file/--variant for
other drafts, e.g. configs/optimized_prompt_v2.md produced by the Codex deep-research run.
Provenance lives under research/raw/.
"""
import argparse
import json
from pathlib import Path

from build_submission import baseline_files, package

ROOT = Path(__file__).resolve().parents[1]

PROVENANCE = {
    'optimized_prompt': 'GPT-6 Luna v1 draft; provenance: research/raw/optimized_prompt_provenance.json',
    'optimized_prompt_v2': 'Codex gpt-6.1-sol (reasoning max) deep-research draft; provenance: research/raw/codex_prompt_optimization.md',
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prompt-file', default='configs/optimized_prompt.md')
    parser.add_argument('--variant', default='optimized_prompt')
    args = parser.parse_args()
    prompt_path = ROOT / args.prompt_file
    assert prompt_path.is_file(), prompt_path
    files = baseline_files()
    files['prompts/system.md'] = prompt_path.read_text()
    archive, report = package(files, args.variant)
    validation_path = ROOT / 'submissions' / args.variant / 'validation.json'
    validation = json.loads(validation_path.read_text())
    validation['source'] = ('verracodeguacas/gemma-4-agent-budget-fit-single-agent (shell); '
                            f'system prompt from {args.prompt_file}')
    validation['public_score_evidence'] = (
        'Unscored prompt-only candidate; identical archive to baseline 57085975 except prompts/system.md. '
        'Designed against measured failure modes (never-edit, right-file-wrong-fix, rejected-edit streaks, src/ imports). '
        'Awaiting paired-screen measurement.')
    validation_path.write_text(json.dumps(validation, indent=2) + '\n')
    (ROOT / 'submissions' / args.variant / 'CREDITS.md').write_text(
        'Archive shell from verracodeguacas/gemma-4-agent-budget-fit-single-agent (Apache-2.0). '
        f'System prompt sourced from {args.prompt_file}. {PROVENANCE.get(args.variant, "See research/raw/ for provenance.")} '
        'Unscored candidate.\n')
    print(archive, report['sha256'])


if __name__ == '__main__':
    main()
