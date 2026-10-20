"""Download all official assets, safely unpack archives, and verify the file manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import stat
import time
import zipfile

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
COMP = 'gemma-4-developer-agent'
WHEELHOUSE = 'metric/gemma-4-developer-agent-wheelhouse'


def unpack(archive, destination):
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            target = (destination / info.filename).resolve()
            if not target.is_relative_to(destination.resolve()) or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f'Unsafe archive member: {info.filename}')
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            elif not target.exists() or target.stat().st_size != info.file_size:
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as source, target.open('wb') as dest:
                    import shutil
                    shutil.copyfileobj(source, dest, length=8 * 1024**2)


def wheelhouse(api):
    folder = ROOT / 'data/wheelhouse'
    folder.mkdir(parents=True, exist_ok=True)
    files, token = [], None
    while True:
        response = api.dataset_list_files(WHEELHOUSE, page_size=200, page_token=token)
        files.extend(response.files or [])
        token = response.next_page_token
        if not token:
            break
    for item in files:
        if not item.name.endswith('.whl'):
            continue
        target = folder / item.name
        if target.exists() and target.stat().st_size == item.total_bytes:
            continue
        for attempt in range(6):
            try:
                api.dataset_download_file(WHEELHOUSE, item.name, path=str(folder), quiet=True)
                zipped = folder / (item.name + '.zip')
                if zipped.exists():
                    unpack(zipped, folder)
                assert target.stat().st_size == item.total_bytes, item.name
                print(f'Wheel downloaded: {item.name}', flush=True)
                break
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(min(60, 10 * 2**attempt))
        time.sleep(1)
    hashes = {p.name: hashlib.file_digest(p.open('rb'), 'sha256').hexdigest() for p in folder.glob('*.whl')}
    (ROOT / 'research/raw/wheelhouse_sha256.json').write_text(json.dumps(hashes, indent=2) + '\n')


def verify():
    manifest = json.loads((ROOT / 'research/raw/files.json').read_text())
    missing, incorrect = [], []
    for row in manifest:
        p = ROOT / 'data/competition' / row['name']
        if not p.is_file():
            missing.append(row['name'])
        elif p.stat().st_size != row['totalBytes']:
            incorrect.append(row['name'])
    report = {'expected_files': len(manifest), 'verified_files': len(manifest) - len(missing) - len(incorrect),
              'missing': missing, 'incorrect_sizes': incorrect,
              'total_expected_bytes': sum(r['totalBytes'] for r in manifest)}
    (ROOT / 'research/raw/data_verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)
    if missing or incorrect:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--wheelhouse-only', action='store_true')
    parser.add_argument('--extract-only', action='store_true')
    args = parser.parse_args()
    api = KaggleApi()
    api.authenticate()
    if args.wheelhouse_only:
        wheelhouse(api)
        return
    archive = ROOT / 'data/download' / (COMP + '.zip')
    if not args.extract_only:
        api.competition_download_files(COMP, path=str(archive.parent), quiet=True)
    unpack(archive, ROOT / 'data/competition')
    verify()
    if not args.extract_only:
        wheelhouse(api)


if __name__ == '__main__':
    main()
