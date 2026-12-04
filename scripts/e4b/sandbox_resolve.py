"""Install a task's dependencies into its sandbox venv, honouring the repo's own version constraints.

Run inside the sandbox (cwd = workspace) with the sandbox venv's python:
  python sandbox_resolve.py <wheels_dir> <uv_binary>

The public harness injects the highest version of every wheel, which breaks repos pinned to older versions
(e.g. fastapi at starlette<0.49 vs starlette 1.6.0 in the wheel set). Here uv resolves offline against the
task wheels: strict (pyproject + requirements specifiers), then pyproject-only, then names only.
"""
import re, subprocess, sys
from pathlib import Path

try:
    import tomllib
except ImportError:  # pragma: no cover
    tomllib = None

wheels, uv = Path(sys.argv[1]), sys.argv[2]
ws = Path.cwd()
norm = lambda n: re.sub(r'[-_.]+', '-', n).lower()
avail = {norm(f.name.split('-', 1)[0]) for f in wheels.glob('*.whl')}


def name_of(spec):
    m = re.match(r'\s*([A-Za-z0-9][A-Za-z0-9._-]*)', spec)
    return norm(m.group(1)) if m else None


def clean(line):
    line = line.split('#', 1)[0].strip()
    if not line or line.startswith(('-', 'git+', 'http')):
        return None
    line = re.sub(r'\[.*?\]', '', line)  # extras
    return line.split(';', 1)[0].strip() or None


py_specs, req_specs = [], []
pp = ws / 'pyproject.toml'
if pp.exists() and tomllib:
    try:
        d = tomllib.loads(pp.read_text())
        proj = d.get('project', {})
        for s in proj.get('dependencies', []) + [x for v in proj.get('optional-dependencies', {}).values() for x in v]:
            if (c := clean(s)):
                py_specs.append(c)
        for v in d.get('dependency-groups', {}).values():
            py_specs += [c for x in v if isinstance(x, str) and (c := clean(x))]
    except Exception as e:
        print('pyproject parse failed:', e, file=sys.stderr)
for rf in list(ws.glob('requirements*.txt')) + list(ws.glob('test-requirements*.txt')) + list(ws.glob('requirements/*.txt')):
    for ln in rf.read_text(errors='replace').splitlines():
        if (c := clean(ln)):
            req_specs.append(c)

repo_name = norm(ws.name)
# The scorer never takes these from the task wheels (swegemma _inspect_wheels_dir skip_base_pkgs): the image's own win.
SKIP = {'pytest', 'pytest-timeout', 'pytest-asyncio', 'pytest-httpbin', 'pytest-xdist', 'pluggy', 'pip', 'setuptools',
        'wheel'}
keep = lambda specs: [s for s in specs if (n := name_of(s)) and n in avail and n != repo_name and n not in SKIP]
py_specs, req_specs = keep(py_specs), keep(req_specs)
names = sorted({name_of(s) for s in py_specs + req_specs})
base = [uv, 'pip', 'install', '--python', sys.executable, '--no-index', '--find-links', str(wheels), '-q', '--no-deps']
# Direct requirements only, each at the highest version that satisfies the repo's constraints; transitive deps
# come from the base interpreter (highest wheel of each). The wheel set lacks some transitive deps
# (e.g. shellingham for typer), so a full resolution cannot succeed.
specs = {}
for s_ in py_specs + req_specs:  # all constraints for one name are intersected
    specs.setdefault(name_of(s_), []).append(s_)
merged = [','.join([v[0]] + [re.sub(r'^\s*[A-Za-z0-9._-]+', '', x) for x in v[1:] if re.sub(r'^\s*[A-Za-z0-9._-]+', '', x)])
          for v in specs.values()]

# Minimal change: replace a base package only when its installed version violates the repo's constraint.
from importlib import metadata
from packaging.requirements import Requirement
violating = []
for spec in merged:
    try:
        req = Requirement(spec)
        have = metadata.version(req.name)
    except metadata.PackageNotFoundError:
        continue  # not in base: the scorer image would not have it either
    except Exception:
        continue
    if req.specifier and not req.specifier.contains(have, prereleases=True):
        violating.append(spec)
merged = violating
if not merged:
    print('base satisfies all constraints')
    sys.exit(0)
r = subprocess.run(base + merged, capture_output=True, text=True)
if r.returncode == 0:
    print(f'resolved {len(merged)} direct specs')
else:
    ok, bad = 0, []
    for spec in merged:
        r1 = subprocess.run(base + [spec], capture_output=True, text=True)
        if r1.returncode == 0:
            ok += 1
            continue
        r2 = subprocess.run(base + [name_of(spec)], capture_output=True, text=True)  # constraint unsatisfiable: take any
        (bad.append(spec) if r2.returncode else None)
        ok += r2.returncode == 0
    print(f'resolved {ok}/{len(merged)} specs individually; failed: {bad}', file=sys.stderr if bad else sys.stdout)
