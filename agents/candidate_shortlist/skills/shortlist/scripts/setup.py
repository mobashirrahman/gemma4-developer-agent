from pathlib import Path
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
