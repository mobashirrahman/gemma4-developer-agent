"""Package the two deployable robustness candidates; does not submit them."""
import json
from pathlib import Path
import re

from package_variant import package

ROOT = Path(__file__).resolve().parents[1]


def main():
    baseline = json.loads((ROOT / 'experiments/rich_arms/baseline.json').read_text())
    files = dict(baseline['files'])
    prompt, replaced = re.subn(r'^## Budget:.*?(?=^## )', '', files['prompts/system.md'], flags=re.M | re.S)
    assert replaced == 1
    files['prompts/system.md'] = prompt
    # Numeric ceilings avoid relying on how the hosted loader treats YAML null.
    # Six minutes is the intended binding limit; these ceilings are fail-safes.
    files['eval_config.yaml'] = ('evaluation:\n  timeout_seconds: 240\n'
                                 '  max_tool_calls: 1000\n  max_time_minutes: 6\n  max_turns: 500\n')
    davis = json.loads((ROOT / 'experiments/rich_arms/davis_v19.json').read_text())
    for variant, content in [('robustness_time6', files), ('robustness_davis_v19', davis['files'])]:
        folder = ROOT / 'agents' / variant
        for name, text in content.items():
            target = folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
        archive, report = package(variant, folder, ROOT / 'submissions', force=True)
        report.update(inference_tested=False, public_score=None,
                      experiment='robustness_20261111',
                      note=('Six-minute session, practical call/turn ceilings 1000/500; '
                            'baseline Budget section removed. GPU inference unmeasured.'
                            if variant == 'robustness_time6' else
                            'Existing Davis v19 arm, six tools, 300s command timeout, 28 calls/8min.'))
        (archive.parent / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
        (archive.parent / 'CREDITS.md').write_text(
            'Derived from verracodeguacas/gemma-4-agent-budget-fit-single-agent (Apache-2.0).\n'
            + ('Prompt adapted from the archived gemma-davis-v19-temp04 notebook.\n'
               if variant.endswith('davis_v19') else 'Budget-policy experiment; unchanged model/sampling/tools.\n'))
        print(json.dumps({'variant': variant, 'sha256': report['sha256'], 'bytes': report['bytes']}))


if __name__ == '__main__':
    main()
