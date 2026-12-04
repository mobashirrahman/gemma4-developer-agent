"""Restart-safe automatic submission queue for the Gemma 4 Developer Agent.

The queue is designed to be driven by cron, not by an interactive session:

    */5 * * * * cd <repo> && .venv/bin/python scripts/submission_queue.py --tick \
        >> outputs/submission_queue/cron.log 2>&1 # gemma-submission-queue-20261114

Each tick is idempotent, takes a non-blocking lock, refreshes the live
submission list, and submits at most one plan candidate when Kaggle allows it.
It never submits while a previous submission is PENDING, and it never retries
blindly after an ambiguous network result.

Plan:  experiments/submission_queue_plan.json
State: outputs/submission_queue/state.json
Log:   outputs/submission_queue/events.jsonl
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
COMP = 'gemma-4-developer-agent'
DEFAULT_PLAN = ROOT / 'experiments/submission_queue_plan.json'
DEFAULT_STATE = ROOT / 'outputs/submission_queue/state.json'
CRON_MARKER = '# gemma-submission-queue-20261114'
API_TIMEOUT_SECONDS = 60
SUBMIT_TIMEOUT_SECONDS = 90
UNCERTAIN_GRACE_SECONDS = 900
MAX_MESSAGE_CHARS = 500
SUBMITTED_STATES = frozenset({'SUBMITTED', 'COMPLETE', 'ERROR'})
ACTIVE_STATES = frozenset({'SUBMITTING', 'SUBMITTING_UNCERTAIN'})
TERMINAL_STATES = frozenset({'COMPLETE', 'ERROR', 'FAILED', 'SKIPPED'})
SEED_STATES = frozenset({'SUBMITTED', 'COMPLETE', 'ERROR'})
ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$')


class QueueError(RuntimeError):
    """Base queue error."""


class PlanError(QueueError):
    """The plan is malformed or unsafe."""


class SubmitUncertain(QueueError):
    """A submit call may have reached Kaggle; never retry blindly."""


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def parse_utc(value: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise PlanError('Expected an ISO-8601 UTC timestamp')
    parsed = datetime.fromisoformat(value.strip().replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        raise PlanError('Timestamp must include a UTC offset')
    return parsed.astimezone(timezone.utc)


def atomic_write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def to_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return dict(obj)
    if hasattr(obj, 'to_dict'):
        try:
            value = obj.to_dict()
            if isinstance(value, dict):
                return value
        except Exception:  # noqa: BLE001 - fall through to attributes
            pass
    return {name: getattr(obj, name, None) for name in dir(obj)
            if not name.startswith('_') and not callable(getattr(obj, name, None))}


def status_name(value: Any) -> str:
    text = str(value or '').strip()
    if '.' in text:
        text = text.rsplit('.', 1)[-1]
    return text.upper()


def _field(obj: Any, *names: str, default: Any = None) -> Any:
    """Read the first present SDK attribute, falling back to to_dict keys."""
    data = to_dict(obj)
    for name in names:
        if hasattr(obj, name):
            value = getattr(obj, name)
            if value is not None:
                return value
        if name in data and data[name] is not None:
            return data[name]
    return default


def submission_dict(obj: Any) -> dict[str, Any]:
    ref = _field(obj, 'ref', 'submissionRef', 'id')
    try:
        ref = int(ref)
    except (TypeError, ValueError):
        ref = None
    return {
        'ref': ref,
        'status': status_name(_field(obj, 'status')),
        'public_score': _field(obj, 'publicScore', 'public_score'),
        'private_score': _field(obj, 'privateScore', 'private_score'),
        'error': _field(obj, 'errorDescription', 'error_description'),
        'description': _field(obj, 'description', default='') or '',
        'date': _field(obj, 'date'),
    }


def limits_dict(obj: Any) -> dict[str, Any]:
    return {
        'num_today': int(_field(obj, 'num_today', 'numToday', default=0) or 0),
        'num_total': int(_field(obj, 'num_total', 'numTotal', default=0) or 0),
        'num_allowed_now': int(_field(obj, 'num_allowed_now', 'numAllowedNow', default=0) or 0),
        'limited_by_total': bool(_field(obj, 'limited_by_total', 'limitedByTotal', default=False)),
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def call_with_timeout(function: Callable[[], Any], seconds: float) -> Any:
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box['value'] = function()
        except BaseException as error:  # re-raised in the caller
            box['error'] = error

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        raise TimeoutError(f'call exceeded {seconds:g} seconds')
    if 'error' in box:
        raise box['error']
    return box.get('value')


def _is_retryable_rejection(error: BaseException) -> bool:
    response = getattr(error, 'response', None)
    code = getattr(error, 'status_code', None) or getattr(response, 'status_code', None)
    text = str(error).lower()
    if code == 400 and any(marker in text for marker in (
            'pending', 'already', 'limit', 'allowed', 'wait', 'too many')):
        return True
    return False


def _http_status(error: BaseException) -> int | None:
    response = getattr(error, 'response', None)
    code = getattr(error, 'status_code', None) or getattr(response, 'status_code', None)
    try:
        return int(code) if code is not None else None
    except (TypeError, ValueError):
        return None


def _is_http_400(error: BaseException) -> bool:
    return _http_status(error) == 400


def load_plan(path: Path, root: Path = ROOT) -> dict[str, Any]:
    raw = Path(path).read_bytes()
    try:
        plan = json.loads(raw)
    except json.JSONDecodeError as error:
        raise PlanError(f'Plan is not valid JSON: {error}') from error
    if not isinstance(plan, dict):
        raise PlanError('Plan must be an object')
    if plan.get('competition') != COMP:
        raise PlanError(f'competition must be {COMP}')
    created_at = parse_utc(plan.get('created_at', ''))
    expires_at = parse_utc(plan.get('expires_at', ''))
    if expires_at <= created_at:
        raise PlanError('expires_at must be after created_at')
    if expires_at > datetime(2026, 12, 3, 0, 0, tzinfo=timezone.utc):
        raise PlanError('expires_at may not be after the competition deadline')
    try:
        max_submissions = int(plan.get('max_submissions', 0))
    except (TypeError, ValueError) as error:
        raise PlanError('max_submissions must be an integer') from error
    if not 1 <= max_submissions <= 50:
        raise PlanError('max_submissions must be between 1 and 50')
    threshold = plan.get('pause_if_public_score_at_least')
    if threshold is not None:
        try:
            threshold = float(threshold)
        except (TypeError, ValueError) as error:
            raise PlanError('pause_if_public_score_at_least must be a number') from error
        if not 0 <= threshold <= 1:
            raise PlanError('pause_if_public_score_at_least must be between 0 and 1')
    raw_candidates = plan.get('candidates')
    if not isinstance(raw_candidates, list) or not raw_candidates:
        raise PlanError('candidates must be a non-empty list')

    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    submissions_root = (Path(root) / 'submissions').resolve()
    for index, item in enumerate(raw_candidates):
        if not isinstance(item, dict):
            raise PlanError(f'candidates[{index}] must be an object')
        candidate = dict(item)
        cid = candidate.get('id')
        if not isinstance(cid, str) or not ID_RE.match(cid):
            raise PlanError(f'candidates[{index}].id is not a safe identifier')
        if cid in seen:
            raise PlanError(f'duplicate candidate id {cid}')
        seen.add(cid)
        ctype = str(candidate.get('type', 'file')).lower()
        if ctype not in ('file', 'notebook'):
            raise PlanError(f'{cid}: type must be file or notebook')
        identity: dict[str, Any] = {'type': ctype}
        if ctype == 'file':
            archive = Path(str(candidate.get('archive') or ''))
            if not archive.is_absolute():
                archive = Path(root) / archive
            archive = archive.resolve()
            if not archive.is_file():
                raise PlanError(f'{cid}: archive does not exist: {archive}')
            if submissions_root not in archive.parents:
                raise PlanError(f'{cid}: archive must live under submissions/')
            digest = str(candidate.get('sha256') or '').lower()
            if len(digest) != 64 or not re.fullmatch(r'[0-9a-f]{64}', digest):
                raise PlanError(f'{cid}: sha256 must be 64 hex characters')
            actual = _sha256(archive)
            if actual != digest:
                raise PlanError(f'{cid}: archive sha256 mismatch ({actual} != {digest})')
            identity.update({
                'archive': str(archive.relative_to(Path(root).resolve())),
                'archive_path': archive,
                'sha256': digest,
            })
        else:
            kernel = candidate.get('kernel')
            if not isinstance(kernel, str) or kernel.count('/') != 1 or not all(kernel.split('/')):
                raise PlanError(f'{cid}: notebook kernel must be owner/slug')
            try:
                version = int(candidate.get('version'))
            except (TypeError, ValueError) as error:
                raise PlanError(f'{cid}: notebook version must be an integer') from error
            if version < 1:
                raise PlanError(f'{cid}: notebook version must be >= 1')
            file_name = str(candidate.get('file_name') or 'submission.zip')
            if not file_name or '/' in file_name or '\\' in file_name:
                raise PlanError(f'{cid}: notebook file_name must be a plain output filename')
            identity.update({'kernel': kernel, 'version': version, 'file_name': file_name})
        message = candidate.get('message')
        if not isinstance(message, str) or not message.strip():
            raise PlanError(f'{cid}: message must be a non-empty string')
        rendered = f'[q:{cid}] {message.strip()}'
        if len(rendered) > MAX_MESSAGE_CHARS:
            raise PlanError(f'{cid}: message is longer than {MAX_MESSAGE_CHARS} chars')
        not_before = candidate.get('not_before')
        if not_before is not None:
            parse_utc(not_before)
        deps = candidate.get('depends_on', [])
        if isinstance(deps, str):
            deps = [deps]
        if not isinstance(deps, list) or any(not isinstance(d, str) for d in deps):
            raise PlanError(f'{cid}: depends_on must be a list of ids')
        for dependency in deps:
            if dependency not in seen:
                raise PlanError(f'{cid}: depends_on must reference an earlier candidate')
        seed = candidate.get('seed')
        if seed is not None:
            if not isinstance(seed, dict):
                raise PlanError(f'{cid}: seed must be an object')
            seed_status = status_name(seed.get('status'))
            if seed_status not in SEED_STATES:
                raise PlanError(f'{cid}: seed status must be one of {sorted(SEED_STATES)}')
            if seed_status in SUBMITTED_STATES and not seed.get('ref'):
                raise PlanError(f'{cid}: a submitted seed needs a ref')
        candidates.append({
            'id': cid,
            **identity,
            'message': message.strip(),
            'enabled': bool(candidate.get('enabled', True)),
            'not_before': not_before,
            'depends_on': deps,
            'seed': seed,
        })
    return {
        'raw_sha256': hashlib.sha256(raw).hexdigest(),
        'created_at': iso(created_at),
        'expires_at': iso(expires_at),
        'max_submissions': max_submissions,
        'pause_if_public_score_at_least': threshold,
        'candidates': candidates,
    }


@contextmanager
def state_lock(state_path: Path):
    """Short-lived lock for one state mutation; never held by the daemon loop."""
    lock_path = Path(state_path).with_suffix('.lock')
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise QueueError('submission queue state is busy; retry') from error
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


class QueueRunner:
    def __init__(self, plan_path: Path = DEFAULT_PLAN, state_path: Path = DEFAULT_STATE,
                 *, api: Any = None, now: Callable[[], datetime] = utcnow,
                 submit: Callable[[Path, str], Any] | None = None,
                 root: Path = ROOT) -> None:
        self.plan_path = Path(plan_path)
        self.state_path = Path(state_path)
        self.api = api
        self.now = now
        self.submit_impl = submit
        self.root = Path(root)
        self.events_path = self.state_path.parent / 'events.jsonl'

    # ---- storage ---------------------------------------------------------
    def _get_api(self) -> Any:
        if self.api is None:
            from kaggle.api.kaggle_api_extended import KaggleApi
            self.api = KaggleApi()
            self.api.authenticate()
        return self.api

    def _event(self, kind: str, **fields: Any) -> None:
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        record = {'at_utc': iso(self.now()), 'kind': kind, **fields}
        with self.events_path.open('a') as handle:
            handle.write(json.dumps(record, default=str) + '\n')

    def _new_entry(self, candidate: dict[str, Any]) -> dict[str, Any]:
        entry = {
            'status': 'PENDING',
            'attempts': 0,
            'ref': None,
            'type': candidate.get('type', 'file'),
            'sha256': candidate.get('sha256'),
            'kernel': candidate.get('kernel'),
            'version': candidate.get('version'),
            'submitted_at_utc': None,
            'public_score': None,
            'error': None,
            'last_seen_status': None,
            'last_error': None,
            'submit_intent_at_utc': None,
        }
        seed = candidate.get('seed')
        if seed:
            entry.update({
                'status': status_name(seed.get('status')),
                'ref': seed.get('ref'),
                'public_score': seed.get('public_score'),
                'error': seed.get('error'),
                'submitted_at_utc': seed.get('submitted_at_utc'),
                'last_seen_status': 'SEEDED',
            })
        return entry

    def _recount(self, state: dict[str, Any]) -> None:
        state['submitted_count'] = sum(
            1 for entry in state['candidates'].values() if entry.get('ref'))

    def _initial_state(self, plan: dict[str, Any], now: datetime) -> dict[str, Any]:
        state = {
            'plan_sha256': plan['raw_sha256'],
            'plan_path': str(self.plan_path),
            'created_at_utc': iso(now),
            'updated_at_utc': iso(now),
            'expires_at_utc': plan['expires_at'],
            'max_submissions': plan['max_submissions'],
            'pause_if_public_score_at_least': plan['pause_if_public_score_at_least'],
            'paused': False,
            'pause_reason': None,
            'current': None,
            'consecutive_failures': 0,
            'candidates': {},
        }
        for candidate in plan['candidates']:
            state['candidates'][candidate['id']] = self._new_entry(candidate)
        self._recount(state)
        for cid, entry in state['candidates'].items():
            if entry.get('status') == 'SUBMITTED':
                state['current'] = cid
                break
        return state

    def _migrate_state(self, plan: dict[str, Any], state: dict[str, Any],
                       now: datetime) -> dict[str, Any]:
        old = state.get('candidates') or {}
        new: dict[str, Any] = {}
        for candidate in plan['candidates']:
            cid = candidate['id']
            entry = old.get(cid)
            if entry is None:
                entry = self._new_entry(candidate)
            else:
                submitted_or_active = (
                    entry.get('status') in SUBMITTED_STATES | ACTIVE_STATES and entry.get('ref'))
                if candidate['type'] == 'file':
                    if (submitted_or_active and entry.get('sha256')
                            and entry['sha256'] != candidate['sha256']):
                        raise PlanError(
                            f'{cid}: refusing to change the archive of a submitted candidate')
                    entry['sha256'] = candidate['sha256']
                else:
                    if (submitted_or_active
                            and (entry.get('kernel') != candidate['kernel']
                                 or entry.get('version') != candidate['version'])):
                        raise PlanError(
                            f'{cid}: refusing to change the notebook version of a submitted candidate')
                    entry['kernel'] = candidate['kernel']
                    entry['version'] = candidate['version']
                entry['type'] = candidate['type']
                entry.setdefault('status', 'PENDING')
                entry.setdefault('attempts', 0)
            new[cid] = entry
        state['candidates'] = new
        state['plan_sha256'] = plan['raw_sha256']
        state['expires_at_utc'] = plan['expires_at']
        state['max_submissions'] = plan['max_submissions']
        state['pause_if_public_score_at_least'] = plan['pause_if_public_score_at_least']
        self._recount(state)
        return state

    def _load_state(self, plan: dict[str, Any], now: datetime) -> dict[str, Any]:
        if not self.state_path.exists():
            return self._initial_state(plan, now)
        try:
            state = json.loads(self.state_path.read_text())
        except json.JSONDecodeError as error:
            raise PlanError(f'State is not valid JSON: {error}') from error
        if state.get('plan_sha256') != plan['raw_sha256']:
            state = self._migrate_state(plan, state, now)
        else:
            state['expires_at_utc'] = plan['expires_at']
            state['max_submissions'] = plan['max_submissions']
            state['pause_if_public_score_at_least'] = plan['pause_if_public_score_at_least']
            for candidate in plan['candidates']:
                state['candidates'].setdefault(candidate['id'], self._new_entry(candidate))
            self._recount(state)
        return state

    def _save(self, state: dict[str, Any], now: datetime) -> None:
        state['updated_at_utc'] = iso(now)
        state['last_checked_utc'] = iso(now)
        self._recount(state)
        atomic_write_json(self.state_path, state)
        summary = {
            'updated_at_utc': state['updated_at_utc'],
            'paused': state.get('paused'),
            'pause_reason': state.get('pause_reason'),
            'current': state.get('current'),
            'submitted_count': state.get('submitted_count'),
            'candidates': {
                cid: {
                    'status': entry.get('status'),
                    'ref': entry.get('ref'),
                    'public_score': entry.get('public_score'),
                    'error': entry.get('error'),
                    'last_error': entry.get('last_error'),
                }
                for cid, entry in state['candidates'].items()
            },
        }
        atomic_write_json(self.state_path.parent / 'summary.json', summary)

    # ---- API helpers -----------------------------------------------------
    def _submissions(self) -> list[dict[str, Any]]:
        raw = call_with_timeout(
            lambda: self._get_api().competition_submissions(COMP, page_size=50),
            API_TIMEOUT_SECONDS)
        return [submission_dict(item) for item in (raw or [])]

    def _limits(self) -> dict[str, Any]:
        raw = call_with_timeout(
            lambda: self._get_api().competition_get_submission_limits(COMP),
            API_TIMEOUT_SECONDS)
        return limits_dict(raw)

    def _refresh(self, state: dict[str, Any], subs: list[dict[str, Any]]) -> None:
        by_ref = {sub['ref']: sub for sub in subs if sub.get('ref')}
        for cid, entry in state['candidates'].items():
            marker = f'[q:{cid}]'
            if entry.get('status') in ACTIVE_STATES and not entry.get('ref'):
                match = next((sub for sub in subs if marker in (sub.get('description') or '')), None)
                if match:
                    entry['ref'] = match['ref']
                    entry['status'] = 'SUBMITTED'
                    entry['last_seen_status'] = match['status']
                    entry['submit_intent_at_utc'] = entry.get('submit_intent_at_utc')
                    self._event('reconciled_by_marker', candidate=cid, ref=match['ref'])
            ref = entry.get('ref')
            if not ref or ref not in by_ref:
                continue
            sub = by_ref[ref]
            entry['last_seen_status'] = sub['status']
            if sub.get('description'):
                entry['description'] = sub['description']
            if sub['status'] == 'COMPLETE':
                score = sub.get('public_score')
                try:
                    score = float(score) if score not in (None, '') else None
                except (TypeError, ValueError):
                    score = None
                entry['public_score'] = score
                entry['error'] = sub.get('error')
                entry['status'] = 'COMPLETE' if score is not None else 'ERROR'
                if entry['status'] == 'ERROR' and not entry.get('error'):
                    entry['error'] = 'submission completed without a public score'
            elif sub['status'] in ('ERROR', 'FAILED', 'CANCELLED'):
                entry['status'] = 'ERROR'
                entry['error'] = sub.get('error') or f'submission status {sub["status"]}'
            else:
                entry['status'] = 'SUBMITTED'
        state['recent_submissions'] = subs[:10]

    def _pending(self, subs: list[dict[str, Any]]) -> bool:
        return any(sub['status'] in ('PENDING', 'RUNNING', 'QUEUED', 'SUBMITTING')
                   for sub in subs)

    def _pause(self, state: dict[str, Any], reason: str) -> None:
        state['paused'] = True
        state['pause_reason'] = reason
        self._event('paused', reason=reason)

    def _select(self, plan: dict[str, Any], state: dict[str, Any],
                now: datetime) -> tuple[dict[str, Any], dict[str, Any]] | None:
        for candidate in plan['candidates']:
            entry = state['candidates'][candidate['id']]
            if not candidate['enabled'] or entry.get('status') != 'PENDING':
                continue
            if candidate.get('not_before') and now < parse_utc(candidate['not_before']):
                continue
            if any(state['candidates'][dep].get('status') not in ('COMPLETE', 'ERROR')
                   for dep in candidate['depends_on']):
                continue
            return candidate, entry
        return None

    def _message(self, candidate: dict[str, Any]) -> str:
        marker = f'[q:{candidate["id"]}]'
        message = candidate['message'].strip()
        return message if message.startswith(marker) else f'{marker} {message}'

    def _submit(self, candidate: dict[str, Any], entry: dict[str, Any],
                state: dict[str, Any], now: datetime) -> str:
        message = self._message(candidate)
        archive = None
        if candidate['type'] == 'file':
            archive = self.root / candidate['archive']
            actual = _sha256(archive)
            if actual != candidate['sha256']:
                entry['status'] = 'FAILED'
                entry['last_error'] = 'archive sha256 changed after plan validation'
                state['current'] = None
                self._event('failed', candidate=candidate['id'], error=entry['last_error'])
                return 'failed'
        elif candidate['type'] != 'notebook':
            entry['status'] = 'FAILED'
            entry['last_error'] = f'unknown candidate type {candidate["type"]}'
            state['current'] = None
            return 'failed'
        entry.update({
            'status': 'SUBMITTING',
            'attempts': int(entry.get('attempts', 0)) + 1,
            'submit_intent_at_utc': iso(now),
            'last_error': None,
        })
        state['current'] = candidate['id']
        self._save(state, now)
        try:
            if self.submit_impl is not None:
                response = self.submit_impl(candidate, message)
            elif candidate['type'] == 'notebook':
                response = call_with_timeout(
                    lambda: self._get_api().competition_submit_code(
                        candidate['file_name'], message, COMP,
                        kernel=candidate['kernel'],
                        kernel_version=candidate['version']),
                    SUBMIT_TIMEOUT_SECONDS)
            else:
                response = call_with_timeout(
                    lambda: self._get_api().competition_submit(str(archive), message, COMP),
                    SUBMIT_TIMEOUT_SECONDS)
        except BaseException as error:  # noqa: BLE001 - classify, never blind retry
            if _is_retryable_rejection(error):
                entry['status'] = 'PENDING'
                entry['submit_intent_at_utc'] = None
                entry['last_error'] = f'retryable rejection: {type(error).__name__}: {error}'[:300]
                state['current'] = None
                self._event('retryable_rejection', candidate=candidate['id'],
                            error=entry['last_error'])
                return 'retry'
            status_code = _http_status(error)
            if status_code in (400, 401, 403, 404):
                entry['status'] = 'FAILED'
                entry['last_error'] = f'HTTP {status_code}: {type(error).__name__}: {error}'[:300]
                state['current'] = None
                state['consecutive_failures'] = int(state.get('consecutive_failures', 0)) + 1
                self._event('failed', candidate=candidate['id'], error=entry['last_error'])
                return 'failed'
            entry['status'] = 'SUBMITTING_UNCERTAIN'
            entry['last_error'] = f'{type(error).__name__}: {error}'[:300]
            entry['uncertain_since_utc'] = iso(now)
            state['consecutive_failures'] = int(state.get('consecutive_failures', 0)) + 1
            self._event('uncertain', candidate=candidate['id'], error=entry['last_error'])
            return 'uncertain'
        data = to_dict(response)
        ref = data.get('ref') or data.get('submissionRef')
        try:
            ref = int(ref)
        except (TypeError, ValueError):
            ref = None
        if ref is None:
            explicit_error = data.get('error') or data.get('errorDescription')
            if explicit_error:
                entry['status'] = 'FAILED'
                entry['last_error'] = f'submit rejected: {str(explicit_error)[:250]}'
                state['current'] = None
                state['consecutive_failures'] = int(state.get('consecutive_failures', 0)) + 1
                self._event('failed', candidate=candidate['id'], error=entry['last_error'])
                return 'failed'
            entry['status'] = 'SUBMITTING_UNCERTAIN'
            entry['last_error'] = f'no ref in submit response: {str(data)[:200]}'
            entry['uncertain_since_utc'] = iso(now)
            state['consecutive_failures'] = int(state.get('consecutive_failures', 0)) + 1
            self._event('uncertain', candidate=candidate['id'], error=entry['last_error'])
            return 'uncertain'
        entry.update({
            'status': 'SUBMITTED',
            'ref': ref,
            'submitted_at_utc': iso(now),
            'submit_intent_at_utc': None,
            'public_score': None,
            'error': None,
            'last_seen_status': 'PENDING',
            'last_error': None,
        })
        state['consecutive_failures'] = 0
        self._event('submitted', candidate=candidate['id'], ref=ref, message=message)
        return 'submitted'

    # ---- one bounded tick ------------------------------------------------
    def tick(self, plan: dict[str, Any], state: dict[str, Any], now: datetime) -> dict[str, Any]:
        try:
            subs = self._submissions()
        except Exception as error:  # noqa: BLE001 - a transport error is not a submission failure
            state['last_error'] = f'{type(error).__name__}: {error}'[:300]
            self._event('refresh_error', error=state['last_error'])
            self._save(state, now)
            return state
        self._refresh(state, subs)
        state.pop('last_error', None)

        if state.get('paused'):
            self._save(state, now)
            return state
        if now >= parse_utc(plan['expires_at']):
            self._pause(state, 'plan expired')
            self._save(state, now)
            return state
        if int(state.get('submitted_count', 0)) >= plan['max_submissions']:
            self._pause(state, 'max_submissions reached')
            self._save(state, now)
            return state
        threshold = plan.get('pause_if_public_score_at_least')
        if threshold is not None:
            best = max((entry.get('public_score') or 0 for entry in state['candidates'].values()),
                       default=0)
            if best >= threshold:
                self._pause(state, f'public score {best:g} >= {threshold:g}')
                self._save(state, now)
                return state
        if int(state.get('consecutive_failures', 0)) >= 3:
            self._pause(state, 'three consecutive submission failures')
            self._save(state, now)
            return state

        # If a recorded ref is not visible yet, wait rather than risk a second
        # submission while the first one is still being registered.
        visible_refs = {sub['ref'] for sub in subs if sub.get('ref')}
        unknown = [cid for cid, entry in state['candidates'].items()
                   if entry.get('status') == 'SUBMITTED' and entry.get('ref')
                   and entry['ref'] not in visible_refs]
        if unknown:
            state['current'] = unknown[0]
            state['last_error'] = f'recorded ref not visible yet for {unknown[0]}'
            self._save(state, now)
            return state

        # Never submit while any previous submission is still running.
        if self._pending(subs):
            state['current'] = next((cid for cid, entry in state['candidates'].items()
                                     if entry.get('ref') and entry.get('status') == 'SUBMITTED'),
                                    None)
            pending_refs = [sub['ref'] for sub in subs
                            if sub['status'] in ('PENDING', 'RUNNING', 'QUEUED', 'SUBMITTING')]
            state['pending_refs'] = pending_refs
            if pending_refs and state.get('pending_warning_ref') != pending_refs[0]:
                oldest = next((sub for sub in subs if sub.get('ref') == pending_refs[0]), None)
                age_hours = None
                try:
                    age_hours = (now - parse_utc(str(oldest.get('date')))).total_seconds() / 3600
                except (TypeError, ValueError, PlanError):
                    pass
                if age_hours is not None and age_hours >= 24:
                    self._event('pending_stuck', ref=pending_refs[0],
                                age_hours=round(age_hours, 2))
                    state['pending_warning_ref'] = pending_refs[0]
            self._save(state, now)
            return state

        # An ambiguous submit needs a manual ref or a marker match; do not retry.
        for cid, entry in state['candidates'].items():
            if entry.get('status') in ACTIVE_STATES and not entry.get('ref'):
                since = entry.get('uncertain_since_utc') or entry.get('submit_intent_at_utc')
                if since and (now - parse_utc(since)).total_seconds() < UNCERTAIN_GRACE_SECONDS:
                    state['current'] = cid
                    self._save(state, now)
                    return state
                self._pause(state, f'ambiguous submission for {cid}; use --resolve or --retry')
                self._save(state, now)
                return state

        limits = self._limits()
        state['limits'] = limits
        if limits['limited_by_total']:
            self._pause(state, 'competition total submission limit reached')
            self._save(state, now)
            return state
        if limits['num_allowed_now'] < 1:
            state['current'] = None
            self._save(state, now)
            return state

        selected = self._select(plan, state, now)
        if selected is None:
            state['current'] = None
            self._save(state, now)
            return state
        candidate, entry = selected
        outcome = self._submit(candidate, entry, state, now)
        self._save(state, now)
        return state

    # ---- public entry points --------------------------------------------
    def run_once(self) -> dict[str, Any]:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.state_path.with_suffix('.lock')
        with lock_path.open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return {'locked': True, 'state_path': str(self.state_path)}
            try:
                plan = load_plan(self.plan_path, root=self.root)
                now = self.now()
                state = self._load_state(plan, now)
                state = self.tick(plan, state, now)
                self._save(state, now)
                return state
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def run_forever(self, poll_seconds: int) -> None:
        """Keep ticking, but release the state lock between ticks.

        A separate daemon lock prevents two supervisors.  Manual
        --resolve/--retry/--pause commands can therefore take the state lock
        while the daemon sleeps, and a manual --tick remains safe.
        """
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        daemon_lock_path = self.state_path.with_suffix('.daemon.lock')
        with daemon_lock_path.open('a') as daemon_lock:
            try:
                fcntl.flock(daemon_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit('This submission queue daemon is already running')
            try:
                while True:
                    state = self.run_once()
                    if state.get('locked'):
                        time.sleep(5)
                        continue
                    print(json.dumps({
                        'at_utc': state.get('last_checked_utc'),
                        'paused': state.get('paused'),
                        'pause_reason': state.get('pause_reason'),
                        'current': state.get('current'),
                        'submitted_count': state.get('submitted_count'),
                        'candidates': {cid: entry.get('status')
                                       for cid, entry in state.get('candidates', {}).items()},
                    }, default=str), flush=True)
                    time.sleep(poll_seconds)
            finally:
                fcntl.flock(daemon_lock, fcntl.LOCK_UN)


# ---- cron management -----------------------------------------------------
def _read_cron() -> str:
    result = subprocess.run(['crontab', '-l'], capture_output=True, text=True, timeout=10)
    if result.returncode and 'no crontab' not in result.stderr.lower():
        raise QueueError(result.stderr.strip() or 'crontab -l failed')
    return result.stdout


def update_cron(install: bool) -> None:
    out = DEFAULT_STATE.parent
    out.mkdir(parents=True, exist_ok=True)
    current = _read_cron()
    lines = [line for line in current.splitlines() if CRON_MARKER not in line]
    if install:
        (out / 'crontab.before.txt').write_text(current)
        command = shlex.join([
            str(ROOT / '.venv/bin/python'),
            str(Path(__file__).resolve()),
            '--tick',
        ])
        lines.append(
            '*/5 * * * * ' + command + ' >> ' + shlex.quote(str(out / 'cron.log')) +
            ' 2>&1 ' + CRON_MARKER)
    subprocess.run(['crontab', '-'], input='\n'.join(lines) + '\n',
                   text=True, check=True, timeout=10)
    print(('installed' if install else 'removed') + ' submission-queue cron entry')


# ---- CLI actions ---------------------------------------------------------
def _state_for_report(plan: dict[str, Any], state_path: Path,
                      plan_path: Path = DEFAULT_PLAN) -> dict[str, Any]:
    runner = QueueRunner(plan_path=plan_path, state_path=state_path)
    return runner._load_state(plan, utcnow())


def report(plan_path: Path, state_path: Path, as_json: bool = False,
           root: Path = ROOT) -> None:
    plan = load_plan(plan_path, root=root)
    state = _state_for_report(plan, state_path, plan_path)
    rows = []
    for candidate in plan['candidates']:
        entry = state['candidates'].get(candidate['id'], {})
        rows.append({
            'id': candidate['id'],
            'type': candidate['type'],
            'target': (candidate.get('archive') if candidate['type'] == 'file'
                       else f"{candidate['kernel']}@v{candidate['version']}"),
            'enabled': candidate['enabled'],
            'status': entry.get('status'),
            'ref': entry.get('ref'),
            'public_score': entry.get('public_score'),
            'error': entry.get('error'),
            'attempts': entry.get('attempts', 0),
            'submitted_at_utc': entry.get('submitted_at_utc'),
        })
    scored = sorted([row for row in rows if row['public_score'] is not None],
                    key=lambda row: row['public_score'], reverse=True)
    payload = {
        'plan': str(plan_path),
        'state': str(state_path),
        'paused': state.get('paused'),
        'pause_reason': state.get('pause_reason'),
        'submitted_count': state.get('submitted_count'),
        'max_submissions': plan['max_submissions'],
        'expires_at': plan['expires_at'],
        'candidates': rows,
        'best_two': scored[:2],
    }
    if as_json:
        print(json.dumps(payload, indent=2, default=str))
        return
    print(f"queue paused={payload['paused']} reason={payload['pause_reason']!r} "
          f"submitted={payload['submitted_count']}/{payload['max_submissions']} "
          f"expires={payload['expires_at']}")
    print(f"{'id':28s} {'type':8s} {'enabled':7s} {'status':12s} {'ref':>10s} {'score':>6s}  target / error")
    for row in rows:
        detail = str(row['error'] or row.get('target') or '')[:60]
        print(f"{row['id']:28s} {str(row['type']):8s} {str(row['enabled']):7s} {str(row['status']):12s} "
              f"{str(row['ref'] or ''):>10s} {str(row['public_score'] if row['public_score'] is not None else ''):>6s}  "
              f"{detail}")
    if scored:
        print('best two:', ', '.join(f"{row['id']}={row['public_score']:g}" for row in scored[:2]))


def resolve(plan_path: Path, state_path: Path, candidate_id: str, ref: int,
            *, root: Path = ROOT) -> None:
    plan = load_plan(plan_path, root=root)
    runner = QueueRunner(plan_path=plan_path, state_path=state_path)
    with state_lock(state_path):
        state = runner._load_state(plan, utcnow())
        entry = state['candidates'].get(candidate_id)
        if entry is None:
            raise QueueError(f'unknown candidate {candidate_id}')
        entry.update({'status': 'SUBMITTED', 'ref': int(ref), 'last_error': None,
                      'submit_intent_at_utc': None})
        state['current'] = candidate_id
        runner._save(state, utcnow())
    print(f'resolved {candidate_id} -> ref {ref}')


def retry(plan_path: Path, state_path: Path, candidate_id: str,
          *, root: Path = ROOT) -> None:
    plan = load_plan(plan_path, root=root)
    runner = QueueRunner(plan_path=plan_path, state_path=state_path)
    with state_lock(state_path):
        state = runner._load_state(plan, utcnow())
        entry = state['candidates'].get(candidate_id)
        if entry is None:
            raise QueueError(f'unknown candidate {candidate_id}')
        if entry.get('ref'):
            raise QueueError(f'{candidate_id} already has ref {entry["ref"]}; refusing a retry')
        entry.update({'status': 'PENDING', 'last_error': None, 'submit_intent_at_utc': None,
                      'uncertain_since_utc': None})
        state['current'] = None
        state['consecutive_failures'] = 0
        runner._save(state, utcnow())
    print(f'retry queued for {candidate_id}')


def set_paused(state_path: Path, paused: bool, reason: str | None = None) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with state_lock(state_path):
        if state_path.exists():
            state = json.loads(state_path.read_text())
        else:
            state = {'paused': False, 'pause_reason': None, 'candidates': {}}
        state['paused'] = paused
        state['pause_reason'] = reason if paused else None
        atomic_write_json(state_path, state)
    print(('paused' if paused else 'resumed') + (f': {reason}' if reason else ''))


def add_candidate(plan_path: Path, candidate_id: str, archive: str, message: str,
                  *, enabled: bool = True, not_before: str | None = None,
                  root: Path = ROOT) -> None:
    raw = json.loads(Path(plan_path).read_text())
    candidates = raw.setdefault('candidates', [])
    if any(item.get('id') == candidate_id for item in candidates):
        raise QueueError(f'candidate {candidate_id} already exists')
    path = Path(archive)
    if not path.is_absolute():
        path = Path(root) / path
    path = path.resolve()
    submissions_root = (Path(root) / 'submissions').resolve()
    if submissions_root not in path.parents or not path.is_file():
        raise QueueError(f'archive must be an existing file under submissions/: {path}')
    digest = _sha256(path)
    candidate = {
        'id': candidate_id,
        'archive': str(path.relative_to(Path(root).resolve())),
        'sha256': digest,
        'message': message,
        'enabled': enabled,
    }
    if not_before:
        parse_utc(not_before)
        candidate['not_before'] = not_before
    candidates.append(candidate)
    atomic_write_json(Path(plan_path), raw)
    load_plan(plan_path, root=root)
    print(f'added {candidate_id} sha256={digest[:12]} enabled={enabled}')


def add_notebook_candidate(plan_path: Path, candidate_id: str, kernel: str,
                           version: int, message: str, *,
                           file_name: str = 'submission.zip',
                           enabled: bool = True, not_before: str | None = None,
                           root: Path = ROOT) -> None:
    raw = json.loads(Path(plan_path).read_text())
    candidates = raw.setdefault('candidates', [])
    if any(item.get('id') == candidate_id for item in candidates):
        raise QueueError(f'candidate {candidate_id} already exists')
    if not isinstance(kernel, str) or kernel.count('/') != 1 or not all(kernel.split('/')):
        raise QueueError('kernel must be owner/slug')
    try:
        version = int(version)
    except (TypeError, ValueError) as error:
        raise QueueError('version must be an integer') from error
    if version < 1:
        raise QueueError('version must be >= 1')
    if not file_name or '/' in file_name or '\\' in file_name:
        raise QueueError('file_name must be a plain output filename')
    candidate = {
        'id': candidate_id,
        'type': 'notebook',
        'kernel': kernel,
        'version': version,
        'file_name': file_name,
        'message': message,
        'enabled': enabled,
    }
    if not_before:
        parse_utc(not_before)
        candidate['not_before'] = not_before
    candidates.append(candidate)
    atomic_write_json(Path(plan_path), raw)
    load_plan(plan_path, root=root)
    print(f'added notebook {candidate_id} {kernel}@v{version} enabled={enabled}')


def set_enabled(plan_path: Path, candidate_id: str, enabled: bool) -> None:
    raw = json.loads(Path(plan_path).read_text())
    found = False
    for candidate in raw.get('candidates', []):
        if candidate.get('id') == candidate_id:
            candidate['enabled'] = enabled
            found = True
            break
    if not found:
        raise QueueError(f'unknown candidate {candidate_id}')
    atomic_write_json(Path(plan_path), raw)
    print(('enabled' if enabled else 'disabled') + ' ' + candidate_id)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Automatic serial submission queue')
    parser.add_argument('--plan', type=Path, default=DEFAULT_PLAN)
    parser.add_argument('--state', type=Path, default=DEFAULT_STATE)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--tick', action='store_true',
                        help='run one bounded tick (default)')
    action.add_argument('--daemon', action='store_true',
                        help='keep ticking instead of returning')
    action.add_argument('--report', action='store_true',
                        help='print plan/state and best two scored candidates')
    action.add_argument('--install-cron', action='store_true')
    action.add_argument('--uninstall-cron', action='store_true')
    action.add_argument('--pause', action='store_true')
    action.add_argument('--resume', action='store_true')
    action.add_argument('--resolve', metavar='ID')
    action.add_argument('--retry', metavar='ID')
    action.add_argument('--enable', metavar='ID')
    action.add_argument('--disable', metavar='ID')
    action.add_argument('--add', metavar='ID')
    action.add_argument('--add-notebook', metavar='ID')
    parser.add_argument('--ref', type=int)
    parser.add_argument('--archive')
    parser.add_argument('--kernel')
    parser.add_argument('--version', type=int)
    parser.add_argument('--file-name', default='submission.zip')
    parser.add_argument('--message')
    parser.add_argument('--not-before')
    parser.add_argument('--disabled', action='store_true')
    parser.add_argument('--reason', default=None)
    parser.add_argument('--poll-seconds', type=int, default=300)
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args(argv)
    if not 5 <= args.poll_seconds <= 3600:
        parser.error('--poll-seconds must be between 5 and 3600')

    try:
        if args.install_cron:
            load_plan(args.plan)
            update_cron(True)
            return 0
        if args.uninstall_cron:
            update_cron(False)
            return 0
        if args.report:
            report(args.plan, args.state, as_json=args.json)
            return 0
        if args.add_notebook:
            if not args.kernel or args.version is None or not args.message:
                parser.error('--add-notebook requires --kernel, --version and --message')
            add_notebook_candidate(args.plan, args.add_notebook, args.kernel, args.version,
                                   args.message, file_name=args.file_name,
                                   enabled=not args.disabled, not_before=args.not_before)
            return 0
        if args.add:
            if not args.archive or not args.message:
                parser.error('--add requires --archive and --message')
            add_candidate(args.plan, args.add, args.archive, args.message,
                          enabled=not args.disabled, not_before=args.not_before)
            return 0
        if args.enable:
            set_enabled(args.plan, args.enable, True)
            return 0
        if args.disable:
            set_enabled(args.plan, args.disable, False)
            return 0
        if args.resolve:
            if args.ref is None:
                parser.error('--resolve requires --ref')
            resolve(args.plan, args.state, args.resolve, args.ref)
            return 0
        if args.retry:
            retry(args.plan, args.state, args.retry)
            return 0
        if args.pause:
            set_paused(args.state, True, args.reason or 'manual pause')
            return 0
        if args.resume:
            set_paused(args.state, False)
            return 0
        runner = QueueRunner(args.plan, args.state)
        if args.daemon:
            runner.run_forever(args.poll_seconds)
        else:
            state = runner.run_once()
            if state.get('locked'):
                print('another submission-queue tick is running', file=sys.stderr)
                return 0
            if args.json:
                print(json.dumps(state, indent=2, default=str))
            else:
                print(json.dumps({
                    'paused': state.get('paused'),
                    'pause_reason': state.get('pause_reason'),
                    'current': state.get('current'),
                    'submitted_count': state.get('submitted_count'),
                    'candidates': {cid: entry.get('status')
                                   for cid, entry in state.get('candidates', {}).items()},
                }, indent=2))
        return 0
    except Exception as error:  # noqa: BLE001 - cron must fail loudly and safely
        print(f'submission_queue: {type(error).__name__}: {error}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
