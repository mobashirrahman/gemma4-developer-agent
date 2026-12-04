"""Build a deterministic, validated submission.zip from an E4B arm bundle (optionally with one PEFT adapter).

  .venv/bin/python scripts/e4b/build_arm_zip.py agents/e4b_testloop_shell
  .venv/bin/python scripts/e4b/build_arm_zip.py agents/e4b_tls_lines_lora_all --adapter outputs/e4b/lora/t1/all
Writes submissions/<bundle>/submission.zip + validation.json; prints the SHA-256. With --adapter the bundle's
agent.yaml must declare `adapter: <adapter dir name>`; the adapter goes to adapters/<name>/ (config + safetensors),
rank <= 128, archive < 3 GiB unpacked.
"""
from __future__ import annotations

import argparse, hashlib, json, re, shutil, sys, tempfile, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from build_submission import validate  # noqa: E402

MODEL = 'gemma-4-e4b-it-qat-w4a16-ct'
ADAPTER_FILES = ('adapter_config.json', 'adapter_model.safetensors')


def validate_with_adapter(folder: Path) -> dict:
    import build_submission as bs
    from adk_submission import compile_submission, discover_adapters
    manifest = discover_adapters(str(folder))
    assert manifest.adapters, 'no adapter discovered'
    orig = bs.compile_submission
    bs.compile_submission = lambda f, **kw: orig(f, adapter_manifest=manifest, adapter_resolver_fn=lambda base, info: base, **kw)
    try:
        rep = validate(folder)
    finally:
        bs.compile_submission = orig
    rep['adapters'] = {n: {'rank': i.rank, 'bytes': i.size_bytes, 'format': i.format} for n, i in manifest.adapters.items()}
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bundle')
    ap.add_argument('--adapter', type=Path)
    a = ap.parse_args()
    src = (ROOT / a.bundle).resolve()
    m = re.findall(r'max_time_minutes: *(\d+)', (src / 'eval_config.yaml').read_text())
    assert len(m) == 1 and int(m[0]) <= 5, m  # E4B rule: cap <= 5 min
    declared = re.findall(r'^\s*adapter: *(\S+)', (src / 'agent.yaml').read_text(), re.M)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / src.name
        shutil.copytree(src, stage, ignore=shutil.ignore_patterns('__pycache__'))
        if a.adapter:
            name = a.adapter.name
            assert declared == [name], (declared, name)
            cfg = json.loads((a.adapter / 'adapter_config.json').read_text())
            assert cfg['peft_type'] == 'LORA' and cfg['r'] <= 128, cfg
            (stage / 'adapters' / name).mkdir(parents=True)
            for f in ADAPTER_FILES:
                shutil.copy2(a.adapter / f, stage / 'adapters' / name / f)
            rep = validate_with_adapter(stage)
        else:
            assert not declared, declared
            rep = validate(stage)
        assert rep['models'] == [MODEL], rep['models']
        files = sorted(p for p in stage.rglob('*') if p.is_file())
        out = ROOT / 'submissions' / src.name
        out.mkdir(parents=True, exist_ok=True)
        archive = out / 'submission.zip'
        with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for p in files:
                info = zipfile.ZipInfo(p.relative_to(stage).as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = 0o644 << 16
                z.writestr(info, p.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and z.namelist().count('agent.yaml') == 1
        names = z.namelist()
        unpacked = sum(i.file_size for i in z.infolist())
        assert unpacked < 3 * 1024**3, unpacked
        has_adapters = any(n.startswith('adapters/') for n in names)
        assert has_adapters == bool(a.adapter), names
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    rep.update({'bundle': a.bundle, 'adapter_source': str(a.adapter) if a.adapter else None, 'files': names,
                'sha256': digest, 'bytes': archive.stat().st_size, 'unpacked_bytes': unpacked,
                'max_time_minutes': int(m[0])})
    (out / 'validation.json').write_text(json.dumps(rep, indent=1, default=str) + '\n')
    print(archive.relative_to(ROOT), digest, names)


if __name__ == '__main__':
    main()
