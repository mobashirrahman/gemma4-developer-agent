"""Serial, restart-safe seven-day Kaggle experiment queue.

This module deliberately never submits competition entries and never cancels
remote work.  It only pushes notebook kernels described by a JSON plan, watches
them one at a time, and collects lightweight outputs.

The decision helpers are pure where practical and the API, clock, and push
command are injectable so the queue can be tested without network access.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
PUSH_TIMEOUT_SECONDS = 55
API_TIMEOUT_SECONDS = 55
DOWNLOAD_TIMEOUT_SECONDS = 300
SEVEN_DAYS = timedelta(days=7)
TERMINAL = frozenset({'COMPLETE', 'ERROR', 'CANCELLED', 'CANCEL_ACKNOWLEDGED'})
SETTLED = TERMINAL | frozenset({'SKIPPED', 'EXPIRED'})
NON_SUCCESS_TERMINAL = frozenset({'ERROR', 'CANCELLED', 'CANCEL_ACKNOWLEDGED'})
ACTIVE = frozenset({'PUSHING', 'PUSHING_UNCERTAIN', 'RUNNING'})
# Never collect model weights or bulky archives from a kernel.
EXCLUDE_WEIGHTS = (
    r'^(?!.*(?:\.safetensors|\.bin|\.pt|\.pth|\.ckpt|\.gguf|\.onnx|\.h5|'
    r'\.hdf5|\.npy|\.npz|\.pkl|\.pickle|\.tar|\.tgz|\.zip|\.gz|\.arrow|'
    r'\.parquet)$).*$'
)
FAILURE_STATUSES = frozenset({'ERROR', 'FAILED', 'FAILURE', 'CHECK_FAILED', 'INVALID',
                            'BLOCKED', 'CONTROL_FAILURE'})
RESULT_NAMES = ('results.json', 'result.json', 'summary.json', 'metrics.json', 'evaluation.json')


class PlanError(ValueError):
    """The plan is malformed or violates the fixed safety budget."""


class PushUncertain(RuntimeError):
    """A push may or may not have reached Kaggle; never blindly repeat it."""


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def parse_utc(value: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise PlanError('Expected an ISO-8601 UTC timestamp')
    parsed = datetime.fromisoformat(value.strip().replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        raise PlanError('Timestamp must include a UTC offset')
    return parsed.astimezone(timezone.utc)


def iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def safe_id(value: str) -> str:
    return ''.join(ch if ch.isalnum() or ch in '._-' else '_' for ch in value)


def _hex_digest(value: Any, field: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise PlanError(f'{field} must be a 64-character sha256 digest')
    try:
        int(value, 16)
    except ValueError as error:
        raise PlanError(f'{field} is not hexadecimal') from error
    return value.lower()


def load_plan(path: Path) -> dict[str, Any]:
    raw = Path(path).read_bytes()
    try:
        plan = json.loads(raw)
    except json.JSONDecodeError as error:
        raise PlanError(f'Plan is not valid JSON: {error}') from error
    if not isinstance(plan, dict) or not isinstance(plan.get('jobs'), list) or not plan['jobs']:
        raise PlanError('Plan must contain a non-empty jobs list')

    created_at = parse_utc(plan['created_at']) if plan.get('created_at') else None
    expires_at = parse_utc(plan.get('expires_at', ''))
    if created_at is not None:
        if expires_at <= created_at:
            raise PlanError('expires_at must be after created_at')
        if expires_at - created_at > SEVEN_DAYS:
            raise PlanError('Plan expiry may not exceed seven days')
    max_gpu_hours = float(plan.get('max_gpu_hours', 0))
    if not 0 < max_gpu_hours <= 30:
        raise PlanError('max_gpu_hours must be between 0 and 30')

    jobs = []
    seen: set[str] = set()
    for index, item in enumerate(plan['jobs']):
        if not isinstance(item, dict):
            raise PlanError(f'jobs[{index}] must be an object')
        job = dict(item)
        job_id = job.get('id')
        if not isinstance(job_id, str) or not job_id.strip():
            raise PlanError(f'jobs[{index}] needs a non-empty id')
        if job_id in seen:
            raise PlanError(f'Duplicate job id {job_id}')
        for field in ('folder', 'kernel'):
            if not isinstance(job.get(field), str) or not job[field].strip():
                raise PlanError(f'{job_id} needs {field}')
        if '/' not in job['kernel']:
            raise PlanError(f'{job_id} kernel must be owner/slug')
        job['notebook_sha256'] = _hex_digest(job.get('notebook_sha256'), f'{job_id}.notebook_sha256')
        job['metadata_sha256'] = _hex_digest(job.get('metadata_sha256'), f'{job_id}.metadata_sha256')
        job['not_before'] = iso(parse_utc(job.get('not_before', '')))
        try:
            job['timeout_seconds'] = int(job.get('timeout_seconds'))
            job['required_gpu_hours'] = float(job.get('required_gpu_hours'))
        except (TypeError, ValueError) as error:
            raise PlanError(f'{job_id} has invalid timeout or GPU hours') from error
        if job['timeout_seconds'] <= 0 or job['required_gpu_hours'] < 0:
            raise PlanError(f'{job_id} has invalid timeout or GPU hours')
        deps = job.get('depends_on', [])
        if isinstance(deps, str):
            deps = [deps]
        if not isinstance(deps, list) or any(not isinstance(d, str) for d in deps):
            raise PlanError(f'{job_id}.depends_on must be a job id or list of ids')
        for dependency in deps:
            if dependency not in seen:
                raise PlanError(f'{job_id}.depends_on must reference an earlier job')
        job['depends_on'] = deps
        jobs.append(job)
        seen.add(job_id)

    return {
        'raw_sha256': hashlib.sha256(raw).hexdigest(),
        'created_at': iso(created_at) if created_at else None,
        'expires_at': iso(expires_at),
        'max_gpu_hours': max_gpu_hours,
        'jobs': jobs,
    }


def atomic_write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _timedelta_seconds(value: Any) -> float:
    if hasattr(value, 'total_seconds'):
        return float(value.total_seconds())
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, dict):
        for key in ('seconds', 'total_seconds'):
            if key in value:
                return float(value[key])
    raise ValueError('Unrecognised quota duration')


def available_gpu_hours(quota_view: Any) -> float:
    quota = getattr(quota_view, 'gpu_quota', quota_view)
    if isinstance(quota, dict):
        quota = type('Quota', (), quota)()
    total = _timedelta_seconds(quota.total_time_allowed)
    used = _timedelta_seconds(quota.time_used)
    reserved = _timedelta_seconds(quota.time_reserved)
    return max(0.0, (total - used - reserved) / 3600.0)


def normalize_status(value: Any) -> str:
    if isinstance(value, dict):
        value = value.get('status')
    elif hasattr(value, 'to_dict'):
        value = value.to_dict().get('status')
    text = str(value or '').strip()
    if '.' in text:
        text = text.rsplit('.', 1)[-1]
    return text.upper()


def is_not_found(error: BaseException) -> bool:
    code = getattr(error, 'status_code', None)
    if code is None:
        code = getattr(getattr(error, 'response', None), 'status_code', None)
    return code == 404 or type(error).__name__ in {'NotFound', 'KernelNotFound', 'HTTPError404'}


QUOTA_REJECTION_MARKERS = (
    'maximum batch gpu session', 'gpu session count', 'too many gpu sessions',
    'maximum number of gpu', 'gpu quota', 'quota exceeded',
    'quota has been exceeded', 'not enough gpu',
)


def classify_push_result(returncode: int, detail: str = '') -> str:
    """Classify a push CLI result. Explicit quota/session rejection is safe to retry."""
    if returncode == 0:
        return 'pushed'
    lowered = str(detail).lower()
    if any(marker in lowered for marker in QUOTA_REJECTION_MARKERS):
        return 'retryable_rejection'
    if lowered.startswith('http 429:'):
        return 'retryable_rejection'
    if lowered.startswith('http 4'):
        return 'rejected'
    return 'uncertain'


def _entry_succeeded(entry: dict[str, Any]) -> bool:
    return entry.get('status') == 'COMPLETE' and entry.get('outcome') != 'failed'


def dependency_state(job: dict[str, Any], statuses: dict[str, Any]) -> str:
    """Return ok, failed, or wait for a job's declared dependencies."""
    for dependency in job.get('depends_on', []):
        entry = statuses.get(dependency)
        if not entry or entry.get('status') not in SETTLED:
            return 'wait'
        if not _entry_succeeded(entry):
            return 'failed'
    return 'ok'


def payload_is_failure(payload: dict[str, Any]) -> bool:
    if payload.get('error') not in (None, '', False):
        return True
    stage = str(payload.get('stage', '')).lower()
    if stage and ('block' in stage or 'fail' in stage or stage in {'error', 'errors'}):
        return True
    if payload.get('control_failure') not in (None, '', False, 0, [], {}):
        return True
    for key in ('blockers', 'exceptions', 'errors'):
        if payload.get(key) not in (None, '', False, 0, [], {}):
            return True
    if payload.get('success') is False or payload.get('ok') is False:
        return True
    if str(payload.get('status', '')).upper() in FAILURE_STATUSES:
        return True
    if payload.get('passed') is False:
        return True
    for key, value in payload.items():
        lowered = str(key).lower()
        if value is True and ('fail' in lowered or lowered.endswith('_error')):
            return True
    checks = payload.get('checks')
    if isinstance(checks, dict):
        for key, value in checks.items():
            lowered = str(key).lower()
            if value in (False, 'FAILED', 'FAILURE') and ('pass' in lowered or 'ok' in lowered):
                return True
    return False


def summarize_payload(payload: Any) -> tuple[str, dict[str, Any]]:
    """Extract a brief, failure-safe summary; never turn a check failure into a score."""
    if not isinstance(payload, dict):
        return 'unreadable_result', {}
    if payload_is_failure(payload):
        detail = payload.get('error') or payload.get('status') or 'result reported failure'
        return 'failed', {'error': str(detail)[:500]}
    if isinstance(payload.get('paired'), dict):
        paired = payload['paired']
        detail = {'model': payload.get('model'), 'stage': payload.get('stage'), 'paired': paired}
        return ('succeeded' if paired.get('all_pairs_measured') is True else 'completed_incomplete'), detail
    summary: dict[str, Any] = {}
    for key in ('score', 'public_score', 'private_score', 'accuracy', 'metric',
                'metric_value', 'comparison', 'metrics'):
        if key in payload:
            summary[key] = payload[key]
    if summary:
        return 'succeeded', summary
    return 'completed_no_score', {}


def discover_result(output_dir: Path) -> tuple[str | None, Any]:
    candidates = sorted(
        output_dir.rglob('*.json'),
        key=lambda path: (RESULT_NAMES.index(path.name) if path.name in RESULT_NAMES else len(RESULT_NAMES),
                          len(path.parts), str(path)),
    )
    for path in candidates:
        if path.name in {'record.json', 'kernel-metadata.json'}:
            continue
        try:
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict):
            return str(path.relative_to(output_dir)), payload
    return None, None


def validate_job_files(job: dict[str, Any], root: Path) -> dict[str, Any]:
    """Verify the reviewed notebook, metadata hash, and private GPU flags."""
    folder = Path(job['folder'])
    if not folder.is_absolute():
        folder = root / folder
    metadata_path = folder / 'kernel-metadata.json'
    try:
        metadata_bytes = metadata_path.read_bytes()
    except OSError as error:
        raise ValueError(f'missing kernel-metadata.json: {error}') from error
    if hashlib.sha256(metadata_bytes).hexdigest() != job['metadata_sha256']:
        raise ValueError('kernel-metadata.json differs from the reviewed hash')
    try:
        metadata = json.loads(metadata_bytes)
    except json.JSONDecodeError as error:
        raise ValueError('kernel-metadata.json is not valid JSON') from error
    if metadata.get('id') != job['kernel']:
        raise ValueError('kernel metadata id does not match the plan')
    if metadata.get('is_private') is not True:
        raise ValueError('kernel must be private')
    if metadata.get('enable_gpu') is not True:
        raise ValueError('kernel must enable a GPU')
    code_file = metadata.get('code_file')
    if not isinstance(code_file, str) or not code_file:
        raise ValueError('kernel metadata has no code_file')
    code_path = folder / code_file
    try:
        notebook = code_path.read_bytes()
    except OSError as error:
        raise ValueError(f'missing notebook: {error}') from error
    if hashlib.sha256(notebook).hexdigest() != job['notebook_sha256']:
        raise ValueError('notebook differs from the reviewed hash')
    return metadata


def _call_with_timeout(function: Callable[[], Any], seconds: int) -> Any:
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box['value'] = function()
        except BaseException as error:  # re-raised in the calling thread
            box['error'] = error

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        raise TimeoutError(f'call exceeded {seconds} seconds')
    if 'error' in box:
        raise box['error']
    return box.get('value')


class QueueRunner:
    def __init__(self, plan_path: Path, state_path: Path, *, api: Any = None,
                 now: Callable[[], datetime] = utcnow,
                 push: Callable[[Path, int], Any] | None = None,
                 root: Path = ROOT) -> None:
        self.plan_path = Path(plan_path)
        self.state_path = Path(state_path)
        self.api = api
        self.now = now
        self.push_impl = push
        self.root = Path(root)

    # ---- storage ---------------------------------------------------------
    def _get_api(self) -> Any:
        if self.api is None:
            # Authentication happens only when a live queue action needs it.
            from kaggle.api.kaggle_api_extended import KaggleApi
            self.api = KaggleApi()
            self.api.authenticate()
        return self.api

    def _load_state(self, plan: dict[str, Any], now: datetime) -> dict[str, Any]:
        if self.state_path.exists():
            state = json.loads(self.state_path.read_text())
            if state.get('plan_sha256') != plan['raw_sha256']:
                raise PlanError('State belongs to a different plan; refusing to replace it')
        else:
            if parse_utc(plan['expires_at']) > now + SEVEN_DAYS + timedelta(minutes=1):
                raise PlanError('Plan expires more than seven days from first run')
            state = {
                'plan_sha256': plan['raw_sha256'],
                'plan_path': str(self.plan_path),
                'created_at_utc': iso(now),
                'expires_at_utc': plan['expires_at'],
                'current': None,
                'statuses': {},
                'budget': {
                    'max_gpu_hours': plan['max_gpu_hours'],
                    'reserved_gpu_hours': 0.0,
                },
            }
        state['expires_at_utc'] = plan['expires_at']
        state['max_gpu_hours'] = plan['max_gpu_hours']
        state['budget'].setdefault('max_gpu_hours', plan['max_gpu_hours'])
        state['budget'].setdefault('reserved_gpu_hours', 0.0)
        for job in plan['jobs']:
            state['statuses'].setdefault(job['id'], {
                'status': 'PENDING',
                'attempts': 0,
                'required_gpu_hours': job['required_gpu_hours'],
                'collected': False,
            })
        return state

    def _save(self, state: dict[str, Any], now: datetime) -> None:
        state['updated_at_utc'] = iso(now)
        state['last_checked_utc'] = iso(now)
        state['current'] = state.get('current')
        atomic_write_json(self.state_path, state)
        summary = {
            'updated_at_utc': iso(now),
            'expires_at_utc': state.get('expires_at_utc'),
            'current': state.get('current'),
            'budget': state.get('budget'),
            'jobs': {
                job_id: {
                    'status': entry.get('status'),
                    'outcome': entry.get('outcome'),
                    'collected': bool(entry.get('collected')),
                    'result_file': entry.get('result_file'),
                    'summary': entry.get('summary', {}),
                    'last_error': entry.get('last_error'),
                }
                for job_id, entry in state['statuses'].items()
            },
        }
        atomic_write_json(self.state_path.parent / 'summary.json', summary)

    # ---- API helpers -----------------------------------------------------
    def _kernel_status(self, kernel: str) -> str:
        response = _call_with_timeout(
            lambda: self._get_api().kernels_status(kernel), API_TIMEOUT_SECONDS)
        return normalize_status(response)

    def _reconcile_push(self, job: dict[str, Any], entry: dict[str, Any]) -> str:
        """Conservatively resolve a push whose transport result is unknown."""
        try:
            status = self._kernel_status(job['kernel'])
        except Exception as error:
            entry['last_error'] = f'{type(error).__name__}: {error}'[:300]
            # Includes HTTP 404: eventual consistency right after a push is
            # not proof of absence. Keep the intent and never auto-repush.
            entry['status'] = 'PUSHING_UNCERTAIN'
            entry['uncertain'] = True
            return 'wait'
        entry.pop('last_error', None)
        entry['status'] = 'RUNNING'
        entry['uncertain'] = False
        entry['kernel_status'] = status
        entry['adopted_at_utc'] = iso(self.now())
        return 'adopted'

    def _push(self, folder: Path, timeout: int) -> Any:
        if self.push_impl is not None:
            return self.push_impl(folder, timeout)
        # Keep Kaggle's structured rejection detail; the CLI drops HTTP response
        # bodies, obscuring explicit session-limit errors as generic HTTP 400s.
        try:
            response = _call_with_timeout(
                lambda: self._get_api().kernels_push(str(folder), timeout=str(timeout), acc='NvidiaL4'),
                PUSH_TIMEOUT_SECONDS)
        except Exception as error:
            response = getattr(error, 'response', None)
            if response is not None and 400 <= response.status_code < 500:
                return 1, f'HTTP {response.status_code}: {response.text}'
            raise
        detail = response.to_dict() if hasattr(response, 'to_dict') else response
        if getattr(response, 'error', ''):
            return 1, str(detail)
        if not getattr(response, 'version_number', 0):
            raise PushUncertain(f'No accepted notebook version in response: {detail}')
        return 0, str(detail)

    # ---- collection ------------------------------------------------------
    def _collect(self, job: dict[str, Any], entry: dict[str, Any]) -> bool:
        output_dir = self.state_path.parent / 'jobs' / safe_id(job['id'])
        output_dir.mkdir(parents=True, exist_ok=True)
        try:
            files, _token = _call_with_timeout(
                lambda: self._get_api().kernels_output(
                    job['kernel'], str(output_dir), file_pattern=EXCLUDE_WEIGHTS,
                    force=False, quiet=True),
                DOWNLOAD_TIMEOUT_SECONDS,
            )
        except Exception as error:
            entry['collection_error'] = f'{type(error).__name__}: {error}'[:300]
            # ERROR/CANCELLED kernels often have no usable output.  Do not let
            # that strand independent jobs; COMPLETE output remains mandatory.
            if entry.get('status') in NON_SUCCESS_TERMINAL:
                entry['collected'] = True
                entry['outcome'] = 'failed_no_output'
            return False
        entry.pop('collection_error', None)
        entry['output_dir'] = str(output_dir)
        entry['result_files'] = [str(Path(item).name) for item in (files or [])][:20]
        result_file, payload = discover_result(output_dir)
        if result_file is None:
            entry['outcome'] = 'completed_no_result' if entry.get('status') == 'COMPLETE' else 'failed_no_result'
        elif entry.get('status') in NON_SUCCESS_TERMINAL:
            # A terminal ERROR/CANCELLED is never reinterpreted as a score.
            entry['result_file'] = result_file
            entry['outcome'] = 'failed'
            detail = payload.get('error') if isinstance(payload, dict) else None
            entry['summary'] = {'error': str(detail or entry['status'])[:500]}
        else:
            outcome, summary = summarize_payload(payload)
            entry['result_file'] = result_file
            entry['outcome'] = outcome
            entry['summary'] = summary
        entry['collected'] = True
        entry['collected_at_utc'] = iso(self.now())
        record = {
            'job_id': job['id'], 'kernel': job['kernel'],
            'status': entry.get('status'), 'outcome': entry.get('outcome'),
            'collected_at_utc': entry['collected_at_utc'],
            'result_file': entry.get('result_file'), 'summary': entry.get('summary', {}),
        }
        atomic_write_json(output_dir / 'record.json', record)
        return True

    def _snapshot_outputs(self, state: dict[str, Any], now: datetime,
                          label: str, job_id: str | None = None) -> None:
        """Write an immutable, brief snapshot so a later launch cannot erase evidence."""
        stem = '_'.join(part for part in (label, safe_id(job_id) if job_id else '',
                                          now.strftime('%Y%m%dT%H%M%S%fZ')) if part)
        jobs = {
            jid: {key: entry.get(key) for key in
                  ('status', 'outcome', 'collected', 'result_file', 'summary',
                   'output_dir', 'kernel_status', 'last_error')}
            for jid, entry in state['statuses'].items()
        }
        atomic_write_json(self.state_path.parent / 'snapshots' / (stem + '.json'), {
            'saved_at_utc': iso(now), 'label': label, 'current': state.get('current'),
            'budget': state.get('budget'), 'jobs': jobs,
        })

    # ---- one bounded tick ------------------------------------------------
    def _tick_locked(self, plan: dict[str, Any], state: dict[str, Any], now: datetime) -> dict[str, Any]:
        statuses = state['statuses']
        jobs = plan['jobs']
        by_id = {job['id']: job for job in jobs}

        # Recover a crash that left an active job marked but current unset.
        if not state.get('current'):
            for job in jobs:
                if statuses[job['id']].get('status') in ACTIVE:
                    state['current'] = job['id']
                    break

        current_id = state.get('current')
        if current_id:
            job = by_id.get(current_id)
            entry = statuses.get(current_id) if job else None
            if job is None or entry is None:
                state['current'] = None
            else:
                status = entry.get('status')
                if status in ('PUSHING', 'PUSHING_UNCERTAIN'):
                    outcome = self._reconcile_push(job, entry)
                    if outcome == 'retry':
                        state['current'] = None
                        self._save(state, now)
                        return state
                    if outcome != 'adopted':
                        self._save(state, now)
                        return state
                    status = entry.get('status')

                if status == 'RUNNING':
                    try:
                        observed = self._kernel_status(job['kernel'])
                    except Exception as error:
                        # A status transport failure is not an experiment failure.
                        entry['last_error'] = f'{type(error).__name__}: {error}'[:300]
                        self._save(state, now)
                        return state
                    entry.pop('last_error', None)
                    entry['kernel_status'] = observed
                    if observed in TERMINAL:
                        entry['status'] = observed
                        entry['finished_at_utc'] = iso(now)
                        status = observed
                    else:
                        self._save(state, now)
                        return state

                if entry.get('status') in TERMINAL and not entry.get('collected'):
                    self._collect(job, entry)
                if entry.get('status') in TERMINAL and entry.get('collected'):
                    self._snapshot_outputs(state, now, 'collected', job['id'])
                    state['current'] = None
                self._save(state, now)
                return state

        # A previous crash may have observed a terminal status before collecting.
        for job in jobs:
            entry = statuses[job['id']]
            if entry.get('status') in TERMINAL and not entry.get('collected'):
                state['current'] = job['id']
                self._collect(job, entry)
                if entry.get('collected'):
                    state['current'] = None
                self._save(state, now)
                return state

        if now >= parse_utc(plan['expires_at']):
            for job in jobs:
                entry = statuses[job['id']]
                if entry.get('status') not in TERMINAL:
                    entry['status'] = 'EXPIRED'
                    entry['collected'] = True
                    entry['outcome'] = 'deadline_not_launched'
                    entry['finished_at_utc'] = iso(now)
            self._save(state, now)
            return state

        # Strict serial order: the first unsettled job is the only candidate.
        for job in jobs:
            entry = statuses[job['id']]
            if entry.get('status') in SETTLED:
                continue
            dependency = dependency_state(job, statuses)
            if dependency == 'failed':
                entry['status'] = 'SKIPPED'
                entry['collected'] = True
                entry['outcome'] = 'skipped_dependency'
                entry['finished_at_utc'] = iso(now)
                self._save(state, now)
                return state
            if dependency == 'wait':
                entry['status'] = 'WAITING_DEPENDENCY'
                self._save(state, now)
                return state
            if now < parse_utc(job['not_before']):
                entry['status'] = 'WAITING_NOT_BEFORE'
                entry['not_before_utc'] = job['not_before']
                self._save(state, now)
                return state

            try:
                validate_job_files(job, self.root)
            except (ValueError, OSError) as error:
                entry['status'] = 'ERROR'
                entry['outcome'] = 'validation_failed'
                entry['last_error'] = str(error)[:300]
                entry['collected'] = True
                entry['finished_at_utc'] = iso(now)
                self._save(state, now)
                return state

            try:
                quota_view = _call_with_timeout(
                    lambda: self._get_api().quota_view(), API_TIMEOUT_SECONDS)
                quota = available_gpu_hours(quota_view)
            except Exception as error:
                entry['status'] = 'WAITING_QUOTA'
                entry['last_error'] = f'{type(error).__name__}: {error}'[:300]
                self._save(state, now)
                return state
            reserved = float(state['budget']['reserved_gpu_hours'])
            maximum = float(state['budget']['max_gpu_hours'])
            required = float(job['required_gpu_hours'])
            entry['available_gpu_hours'] = round(quota, 3)
            if quota < required or reserved + required > maximum:
                entry['status'] = 'WAITING_QUOTA'
                entry['quota_reason'] = (
                    f'available={quota:.3f}h required={required:.3f}h '
                    f'reserved={reserved:.3f}h limit={maximum:.3f}h')
                self._save(state, now)
                return state

            self._snapshot_outputs(state, now, 'before_push', job['id'])
            # Persist push intent and reserve budget BEFORE any subprocess.
            entry['status'] = 'PUSHING'
            entry['attempts'] = int(entry.get('attempts', 0)) + 1
            entry['push_intent_at_utc'] = iso(now)
            entry['push_timeout_seconds'] = job['timeout_seconds']
            if not entry.get('budget_reserved'):
                state['budget']['reserved_gpu_hours'] = round(reserved + required, 6)
                entry['budget_reserved'] = True
            state['current'] = job['id']
            self._save(state, now)

            folder = Path(job['folder'])
            if not folder.is_absolute():
                folder = self.root / folder
            try:
                raw_result = self._push(folder, job['timeout_seconds'])
            except Exception as error:
                # Timeout/transport ambiguity: wait for conservative reconciliation.
                entry['status'] = 'PUSHING_UNCERTAIN'
                entry['uncertain'] = True
                entry['push_error'] = f'{type(error).__name__}: {error}'[:300]
                self._save(state, now)
                return state
            if isinstance(raw_result, tuple):
                returncode = int(raw_result[0])
                detail = str(raw_result[1]) if len(raw_result) > 1 else ''
            else:
                returncode, detail = int(raw_result), ''
            entry['push_returncode'] = returncode
            entry['push_detail'] = detail[-500:]
            classification = classify_push_result(returncode, detail)
            if classification == 'pushed':
                entry['status'] = 'RUNNING'
                entry['pushed_at_utc'] = iso(now)
                entry['uncertain'] = False
            elif classification in ('retryable_rejection', 'rejected'):
                # Kaggle explicitly refused (session/quota limit): no charge and
                # a later bounded tick may retry after fresh quota checks.
                if entry.get('budget_reserved'):
                    state['budget']['reserved_gpu_hours'] = round(max(
                        0.0, float(state['budget']['reserved_gpu_hours']) - required), 6)
                    entry['budget_reserved'] = False
                entry['status'] = 'PENDING' if classification == 'retryable_rejection' else 'ERROR'
                entry['outcome'] = 'retryable_quota_rejection' if classification == 'retryable_rejection' else 'launch_rejected'
                if classification == 'rejected':
                    entry['collected'] = True
                entry['last_error'] = (detail.strip() or f'push rejected ({returncode})')[-300:]
                state['current'] = None
            else:
                entry['status'] = 'PUSHING_UNCERTAIN'
                entry['uncertain'] = True
                entry['push_error'] = (detail.strip() or f'push returned {returncode}')[-300:]
            self._save(state, now)
            return state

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
                plan = load_plan(self.plan_path)
                now = self.now()
                state = self._load_state(plan, now)
                return self._tick_locked(plan, state, now)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def run_forever(self, poll_seconds: int) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.state_path.with_suffix('.lock')
        with lock_path.open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit('This seven-day queue is already running')
            try:
                while True:
                    plan = load_plan(self.plan_path)
                    now = self.now()
                    state = self._load_state(plan, now)
                    self._tick_locked(plan, state, now)
                    time.sleep(poll_seconds)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Serial seven-day Kaggle experiment queue')
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--state', type=Path,
                        default=ROOT / 'outputs/seven_day_queue/state.json')
    parser.add_argument('--once', dest='once', action='store_true', default=True,
                        help='run one bounded tick (default)')
    parser.add_argument('--daemon', dest='once', action='store_false',
                        help='keep ticking instead of returning')
    parser.add_argument('--poll-seconds', type=int, default=300)
    args = parser.parse_args(argv)
    if not 1 <= args.poll_seconds <= 3600:
        parser.error('--poll-seconds must be between 1 and 3600')
    runner = QueueRunner(args.plan, args.state)
    try:
        if args.once:
            runner.run_once()
        else:
            runner.run_forever(args.poll_seconds)
    except Exception as error:
        print(f'seven_day_queue: {type(error).__name__}: {error}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
