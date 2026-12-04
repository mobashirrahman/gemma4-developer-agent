"""Download a large Kaggle output with checked, retryable HTTP byte ranges."""
import argparse
import os
from pathlib import Path
import re
import time

from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
import requests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kernel', required=True); ap.add_argument('--file', required=True)
    ap.add_argument('--out', type=Path, required=True); args = ap.parse_args()
    owner, slug = args.kernel.split('/')[:2]
    api = KaggleApi(); api.authenticate()
    token = None; url = None
    with api.build_kaggle_client() as client:
        while True:
            req = ApiListKernelSessionOutputRequest(); req.user_name = owner; req.kernel_slug = slug
            api._set_paging(req, 100, token)
            response = client.kernels.kernels_api_client.list_kernel_session_output(req)
            found = next((f for f in response.files or [] if f.file_name == args.file), None)
            if found is not None:
                url = found.url; break
            token = response.next_page_token
            if not token: break
    if not url: raise ValueError('Output file not found: ' + args.file)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_suffix(args.out.suffix + '.partial')
    offset = partial.stat().st_size if partial.exists() else 0
    total = None; chunk = 512 * 1024
    with partial.open('ab') as target, requests.Session() as session:
        while total is None or offset < total:
            for attempt in range(5):
                try:
                    response = session.get(url, headers={'Range':f'bytes={offset}-{offset+chunk-1}'}, timeout=25)
                    response.raise_for_status()
                    match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
                    if response.status_code != 206 or not match: raise ValueError('Range response required')
                    start, end, total = map(int, match.groups())
                    data = response.content
                    if start != offset or len(data) != end-start+1: raise ValueError('Incomplete range')
                    target.write(data); target.flush(); offset += len(data)
                    if offset % (8 * 1024**2) < chunk or offset == total:
                        print(args.file, offset, '/', total, flush=True)
                    break
                except Exception as error:
                    print('Retry', attempt+1, type(error).__name__, 'at', offset, flush=True)
                    if attempt == 4: raise RuntimeError('Range download failed; partial bytes preserved') from None
                    time.sleep(1)
    assert offset == total
    os.replace(partial, args.out)
    print('Downloaded', args.out, offset, 'bytes', flush=True)


if __name__ == '__main__':
    main()
