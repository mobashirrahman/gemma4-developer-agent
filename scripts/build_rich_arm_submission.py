"""Package one rich-arm prompt as a guarded 31B submission.

Usage:
  .venv/bin/python scripts/build_rich_arm_submission.py --arm hanh024 --variant rich_hanh024
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from build_submission import package  # noqa: E402

EXPECTED = {'agent.yaml', 'configs/sampling.yaml', 'eval_config.yaml', 'prompts/system.md'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True)
    ap.add_argument('--variant', required=True)
    args = ap.parse_args()
    spec = json.loads((ROOT / 'experiments/rich_arms' / f'{args.arm}.json').read_text())
    files = spec['files']
    assert set(files) == EXPECTED, set(files)
    assert 'gemma-4-31b-it-qat-w4a16-ct' in files['agent.yaml']
    assert '[1:]' not in files['prompts/system.md']
    archive, report = package(files, args.variant)
    report.update({'arm': args.arm, 'arm_limits': spec['limits'],
                   'prompt_chars': len(files['prompts/system.md']),
                   'prompt_sha256': __import__('hashlib').sha256(files['prompts/system.md'].encode()).hexdigest()})
    (ROOT / 'submissions' / args.variant / 'validation.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
