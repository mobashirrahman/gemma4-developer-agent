"""Package the public SuperAgent protocol as a candidate archive (literal extraction only).

Source protocol: matterhorn3838/gemma-4-superagent (original) and
jvnhonglei/gemma-4-superagent-reproduction (byte-identical repackaging; all four files).
Never executes third-party notebook code: the FILES dictionary is extracted with AST
literal evaluation, with name substitution for the SYSTEM_PROMPT string.
"""
import ast
import json
from pathlib import Path

from build_submission import package

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'research/notebooks/jvnhonglei__gemma-4-superagent-reproduction/gemma-4-superagent-reproduction.ipynb'


def extract_files(nb_path):
    nb = json.loads(nb_path.read_text())
    for cell in nb['cells']:
        if cell['cell_type'] != 'code':
            continue
        tree = ast.parse(''.join(cell['source']))
        env = {}

        def literal(node):
            if isinstance(node, ast.Constant):
                return node.value
            if isinstance(node, ast.Dict):
                return {literal(k): literal(v) for k, v in zip(node.keys, node.values)}
            if isinstance(node, ast.Name):
                return env[node.id]
            raise ValueError(f'Unsupported node: {type(node).__name__}')

        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                try:
                    env[node.targets[0].id] = literal(node.value)
                except Exception:
                    pass
        if 'FILES' in env:
            return env['FILES']
    raise ValueError('No FILES dictionary found')


def main():
    files = extract_files(NOTEBOOK)
    assert set(files) == {'agent.yaml', 'configs/sampling.yaml', 'eval_config.yaml', 'prompts/system.md'}, sorted(files)
    assert 'gemma-4-31b-it-qat-w4a16-ct' in files['agent.yaml']
    archive, report = package(files, 'superagent_repro')
    validation_path = ROOT / 'submissions/superagent_repro/validation.json'
    validation = json.loads(validation_path.read_text())
    validation['source'] = 'matterhorn3838/gemma-4-superagent (original); jvnhonglei/gemma-4-superagent-reproduction (identical repackaging)'
    validation['public_score_evidence'] = (
        'Public claim of 0.22 attached to this protocol is unverified; the original was community-reported near 0.17. '
        'All four files are byte-identical between original and reproduction. Prompt-only change versus baseline 57085975 (0.18).')
    validation_path.write_text(json.dumps(validation, indent=2) + '\n')
    (ROOT / 'submissions/superagent_repro/CREDITS.md').write_text(
        'Prompt protocol from [matterhorn3838/gemma-4-superagent](https://www.kaggle.com/code/matterhorn3838/gemma-4-superagent), '
        'as repackaged identically by [jvnhonglei/gemma-4-superagent-reproduction](https://www.kaggle.com/code/jvnhonglei/gemma-4-superagent-reproduction). '
        'Archive structure follows verracodeguacas/gemma-4-agent-budget-fit-single-agent (Apache-2.0). '
        'Extracted from the public notebook by literal AST evaluation; the notebook was never executed or trusted for score claims.\n')
    print(archive, report['sha256'])


if __name__ == '__main__':
    main()
