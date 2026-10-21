"""Queue a submission: submit a fixed, hash-verified archive as soon as Kaggle allows it.

Watches competition submission limits and submits at the first moment
numAllowedNow >= 1 and no submission is PENDING.
Logs every check to research/raw/queued_submission_log.txt.
"""
import argparse
import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
COMP = 'gemma-4-developer-agent'


def num_allowed_now(limits):
    """SDK returns an ApiSubmissionLimits object with a num_allowed_now attribute."""
    if hasattr(limits, 'num_allowed_now'):
        return int(limits.num_allowed_now or 0)
    if isinstance(limits, dict):
        return int(limits.get('numAllowedNow', 0))
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', default='submissions/optimized_prompt_v2/submission.zip')
    parser.add_argument('--message', required=True)
    parser.add_argument('--expected-sha256', required=True)
    parser.add_argument('--interval-seconds', type=int, default=600)
    parser.add_argument('--max-wait-hours', type=float, default=36)
    args = parser.parse_args()
    archive = ROOT / args.file
    assert archive.is_file(), archive
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert digest == args.expected_sha256, (digest, args.expected_sha256)
    api = KaggleApi()
    api.authenticate()
    log = ROOT / 'research/raw/queued_submission_log.txt'
    deadline = time.monotonic() + args.max_wait_hours * 3600
    while True:
        limits = api.competition_get_submission_limits(COMP)
        allowed = num_allowed_now(limits)
        stamp = datetime.now(timezone.utc).isoformat()
        recent = []
        pending = 0
        try:
            subs = api.competition_submissions(COMP, page_size=10) or []
            pending = sum('PENDING' in str(s.status) for s in subs)
            for s in subs[:2]:
                recent.append({'ref': s.ref, 'status': str(s.status), 'public': s.public_score or ''})
        except Exception as exc:  # noqa: BLE001 - if status is unknown, do not submit blind
            recent.append({'status_error': str(exc)[:120]})
            pending = 1
        line = (f'{stamp} allowed_now={allowed} pending={pending} '
                f'limits={limits.to_dict() if hasattr(limits, "to_dict") else limits} recent={recent}')
        print(line, flush=True)
        with log.open('a') as fh:
            fh.write(line + '\n')
        # Kaggle rejects (HTTP 400) a submit while any submission is still PENDING.
        if allowed >= 1 and pending == 0:
            api.competition_submit(str(archive), args.message, COMP)
            stamp = datetime.now(timezone.utc).isoformat()
            result = f'{stamp} SUBMITTED {args.file} sha256={digest}'
            print(result, flush=True)
            with log.open('a') as fh:
                fh.write(result + '\n')
            return
        if time.monotonic() >= deadline:
            message = f'{stamp} QUEUE TIMEOUT after {args.max_wait_hours}h; nothing submitted'
            print(message, flush=True)
            with log.open('a') as fh:
                fh.write(message + '\n')
            return
        time.sleep(args.interval_seconds)


if __name__ == '__main__':
    main()
