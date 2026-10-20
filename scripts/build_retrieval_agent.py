"""Package a CPU-tested lexical helper as an unscored agent experiment."""
import json
from pathlib import Path

from build_submission import baseline_files, package

ROOT = Path(__file__).resolve().parents[1]


def main():
    files = baseline_files()
    tools = '''tools:
  - run_command
  - read_file
  - edit_file
  - write_file
  - get_status
  - submit_patch
  - get_code_neighbors
  - search_similar_code
  - get_code_subgraph
'''
    files['agent.yaml'] = '''name: shortlist_workflow
agent_class: SequentialAgent
sub_agents:
  - config_path: sub_agents/setup.yaml
  - config_path: sub_agents/solver.yaml
'''
    files['sub_agents/setup.yaml'] = '''name: shortlist_setup
model: gemma-4-31b-it-qat-w4a16-ct
instruction: !include ../prompts/setup.md
''' + tools + '''skills:
  - skills/shortlist
output_key: shortlist_setup_reply
disallow_transfer_to_parent: true
disallow_transfer_to_peers: true
generate_content_config: !include ../configs/setup_sampling.yaml
'''
    files['sub_agents/solver.yaml'] = '''name: swe_agent
model: gemma-4-31b-it-qat-w4a16-ct
instruction: !include ../prompts/system.md
''' + tools + 'generate_content_config: !include ../configs/sampling.yaml\n'
    files['configs/setup_sampling.yaml'] = '''temperature: 0.0
top_p: 0.95
max_output_tokens: 1024
thinking_config:
  thinking_budget: 256
  include_thoughts: true
'''
    files['prompts/setup.md'] = '''Install the read-only shortlist helper. Call run_skill_script with skill_name "shortlist" and file_path "scripts/setup.py". After success output DONE and stop. Do not solve the issue, edit source or submit a patch.
'''
    files['skills/shortlist/SKILL.md'] = '''---
name: shortlist
description: Install a read-only source file ranking helper using Python's standard library.
---
Call run_skill_script with skill_name shortlist and file_path scripts/setup.py once. This installs .git/agent/localize.py. It reads tracked Python source, ranks candidates and never edits source.
'''
    files['skills/shortlist/scripts/localize.py'] = (ROOT / 'agent_tools/localize.py').read_text()
    files['skills/shortlist/scripts/setup.py'] = '''from pathlib import Path
import subprocess
import shutil
import sys
# ADK stages skill resources in a temporary directory and remembers its starting cwd in a wrapper frame.
candidates = [Path('/workspace')]
frame = sys._getframe()
while frame is not None:
    original = frame.f_locals.get('_orig_cwd')
    if original:
        candidates.append(Path(original))
    frame = frame.f_back
candidates.append(Path.cwd())
root = next((p for p in candidates if (p / '.git').exists()), None)
if root is None:
    raise RuntimeError('Repository workspace unavailable; solver should use git grep instead.')
git_dir = Path(subprocess.check_output(['git', 'rev-parse', '--git-dir'], cwd=root, text=True).strip())
if not git_dir.is_absolute():
    git_dir = root / git_dir
destination = git_dir / 'agent' / 'localize.py'
destination.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(Path(__file__).with_name('localize.py'), destination)
print('INSTALLED', destination)
'''
    prompt = (ROOT / 'configs/development_prompt.md').read_text()
    prompt = prompt.replace('Localize before editing.', '''Localize before editing. When the issue does not identify an exact source file, list candidates once:
python3 .git/agent/localize.py --top 10 <<'ISSUE'
Paste the issue text here without adding guesses or solution labels.
ISSUE
Read two or three promising candidates before selecting the edit. If the helper is absent, use git grep counts and follow imports. Candidate ranks are suggestions, not proof. Do not repeatedly install or rerun the same shortlist.
''')
    files['prompts/system.md'] = prompt
    files['ATTRIBUTION.md'] = '''Derived from verracodeguacas/gemma-4-agent-budget-fit-single-agent (Apache-2.0). Uses the SequentialAgent skill setup pattern demonstrated by magicsword001/robust-edit (Apache-2.0); no editor or test-protection code copied. Localize helper is original work, Python standard library only. This candidate is unscored and its setup/tool adoption has not been tested with a model.
'''
    archive, report = package(files, 'candidate_shortlist')
    validation_path = ROOT / 'submissions/candidate_shortlist/validation.json'
    validation = json.loads(validation_path.read_text())
    validation['public_score_evidence'] = (
        'Unscored candidate; the baseline submission 57085975 scored 0.18 public. '
        'Helper v2 (boilerplate cleaning + auxiliary-tree penalty) passes local parity and '
        'file-recall ablations; model behavior is unmeasured. See research/analysis/localization_ablation_summary.json.')
    validation_path.write_text(json.dumps(validation, indent=2) + '\n')
    print(archive, report['sha256'])


if __name__ == '__main__':
    main()
