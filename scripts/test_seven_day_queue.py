"""Offline tests for the serial seven-day queue. No Kaggle network calls."""
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seven_day_queue as q  # noqa: E402

UTC = timezone.utc
START = datetime(2026, 11, 11, 0, 0, tzinfo=UTC)


class Clock:
    def __init__(self, now=START):
        self.now = now

    def __call__(self):
        return self.now


class NotFound(Exception):
    status_code = 404


class FakeAPI:
    def __init__(self, jobs, quota_hours=100.0, outputs=None):
        self.statuses = {job['kernel']: 'QUEUED' for job in jobs}
        self.quota_hours = quota_hours
        self.outputs = outputs or {}
        self.status_error = None
        self.output_error = None
        self.output_calls = []

    def kernels_status(self, kernel):
        if self.status_error is not None:
            raise self.status_error
        value = self.statuses.get(kernel, 'QUEUED')
        if value == 'MISSING':
            raise NotFound(kernel)
        return {'status': value}

    def quota_view(self):
        quota = SimpleNamespace(
            total_time_allowed=timedelta(hours=self.quota_hours),
            time_used=timedelta(0), time_reserved=timedelta(0))
        return SimpleNamespace(gpu_quota=quota)

    def kernels_output(self, kernel, path, file_pattern=None, force=False, quiet=True):
        self.output_calls.append(kernel)
        if self.output_error is not None:
            raise self.output_error
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        (target / 'results.json').write_text(json.dumps(self.outputs.get(kernel, {'score': 0.5})))
        return [str(target / 'results.json')], None


def make_job(root, job_id, *, deps=None, hours=2.0, kernel=None, notebook=b'print(1)\n'):
    folder = root / job_id
    folder.mkdir(parents=True)
    metadata = {'id': kernel or f'owner/{job_id}', 'code_file': 'notebook.ipynb',
                'is_private': True, 'enable_gpu': True}
    metadata_bytes = json.dumps(metadata, sort_keys=True).encode()
    (folder / 'kernel-metadata.json').write_bytes(metadata_bytes)
    (folder / 'notebook.ipynb').write_bytes(notebook)
    return {
        'id': job_id, 'folder': str(folder), 'kernel': metadata['id'],
        'notebook_sha256': __import__('hashlib').sha256(notebook).hexdigest(),
        'metadata_sha256': __import__('hashlib').sha256(metadata_bytes).hexdigest(),
        'not_before': START.isoformat(), 'timeout_seconds': 600,
        'required_gpu_hours': hours, 'depends_on': deps or [],
    }


def write_plan(root, jobs, *, max_hours=30.0, created=START, expires=START + timedelta(days=7)):
    path = root / 'plan.json'
    path.write_text(json.dumps({
        'created_at': created.isoformat(), 'expires_at': expires.isoformat(),
        'max_gpu_hours': max_hours, 'jobs': jobs}))
    return path


def load(path):
    return json.loads(Path(path).read_text())


class QueueTests(unittest.TestCase):
    def test_explicit_validation_rejection_advances_without_charge(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = [make_job(root, 'a'), make_job(root, 'b')]
            state = root / 'outputs/state.json'
            runner = q.QueueRunner(write_plan(root, jobs), state, api=FakeAPI(jobs), now=Clock(),
                                   push=lambda *_: (1, 'HTTP 400: invalid notebook metadata'), root=root)
            runner.run_once()
            value = load(state)
            self.assertEqual(value['statuses']['a']['status'], 'ERROR')
            self.assertEqual(value['budget']['reserved_gpu_hours'], 0)
            self.assertIsNone(value['current'])
            runner.push_impl = lambda *_: 0
            runner.run_once()
            self.assertEqual(load(state)['current'], 'b')

    def test_serial_sequence_collects_before_next_push(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = [make_job(root, 'a'), make_job(root, 'b')]
            plan, state_path = write_plan(root, jobs), root / 'outputs/state.json'
            api, clock, calls, push_states = FakeAPI(jobs), Clock(), [], []

            def push(folder, timeout):
                calls.append(Path(folder).name)
                current = load(state_path)
                push_states.append(current['statuses'][current['current']]['status'])
                return 0

            runner = q.QueueRunner(plan, state_path, api=api, now=clock,
                                   push=push, root=root)
            runner.run_once()
            current = load(state_path)
            self.assertEqual(current['current'], 'a')
            self.assertEqual(current['statuses']['a']['status'], 'RUNNING')
            self.assertEqual(current['statuses']['b']['status'], 'PENDING')
            self.assertEqual(push_states, ['PUSHING'])

            api.statuses[jobs[0]['kernel']] = 'COMPLETE'
            api.outputs[jobs[0]['kernel']] = {'score': 0.91}
            clock.now = START + timedelta(minutes=5)
            runner.run_once()
            current = load(state_path)
            self.assertIsNone(current['current'])
            self.assertTrue(current['statuses']['a']['collected'])
            self.assertEqual(current['statuses']['a']['outcome'], 'succeeded')
            self.assertEqual(current['statuses']['a']['summary']['score'], 0.91)
            self.assertEqual(calls, ['a'])

            clock.now = START + timedelta(minutes=10)
            runner.run_once()
            current = load(state_path)
            self.assertEqual(current['current'], 'b')
            self.assertEqual(calls, ['a', 'b'])
            self.assertTrue(list((state_path.parent / 'snapshots').glob('before_push_b_*')))

    def test_restart_after_uncertain_push_never_duplicates(self):
        for missing_status in (False, True):
            with self.subTest(missing_status=missing_status), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                jobs = [make_job(root, 'a')]
                plan, state_path = write_plan(root, jobs), root / 'outputs/state.json'
                api, clock, calls = FakeAPI(jobs), Clock(), []

                def failing_push(folder, timeout):
                    calls.append(Path(folder).name)
                    raise TimeoutError('push transport timed out')

                runner = q.QueueRunner(plan, state_path, api=api, now=clock,
                                       push=failing_push, root=root)
                runner.run_once()
                current = load(state_path)
                self.assertEqual(current['statuses']['a']['status'], 'PUSHING_UNCERTAIN')
                self.assertEqual(current['current'], 'a')
                self.assertAlmostEqual(current['budget']['reserved_gpu_hours'], 2.0)

                def forbidden_push(folder, timeout):
                    raise AssertionError('must not repush an uncertain intent')

                if missing_status:
                    api.status_error = RuntimeError('status endpoint unavailable')
                else:
                    api.statuses[jobs[0]['kernel']] = 'RUNNING'
                restarted = q.QueueRunner(plan, state_path, api=api, now=clock,
                                          push=forbidden_push, root=root)
                restarted.run_once()
                current = load(state_path)
                self.assertEqual(calls, ['a'])
                if missing_status:
                    self.assertEqual(current['statuses']['a']['status'], 'PUSHING_UNCERTAIN')
                else:
                    self.assertEqual(current['statuses']['a']['status'], 'RUNNING')
                    self.assertEqual(current['current'], 'a')

    def test_explicit_quota_rejection_is_retryable_without_charge(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = [make_job(root, 'a')]
            plan, state_path = write_plan(root, jobs), root / 'outputs/state.json'
            api, clock, calls = FakeAPI(jobs), Clock(), []
            result = {'value': (1, 'Maximum batch GPU session count reached')}

            def push(folder, timeout):
                calls.append(Path(folder).name)
                return result['value']

            runner = q.QueueRunner(plan, state_path, api=api, now=clock,
                                   push=push, root=root)
            runner.run_once()
            current = load(state_path)
            self.assertEqual(current['statuses']['a']['status'], 'PENDING')
            self.assertEqual(current['statuses']['a']['outcome'], 'retryable_quota_rejection')
            self.assertFalse(current['statuses']['a']['budget_reserved'])
            self.assertEqual(current['budget']['reserved_gpu_hours'], 0.0)
            self.assertIsNone(current['current'])

            result['value'] = 0
            runner.run_once()
            current = load(state_path)
            self.assertEqual(current['statuses']['a']['status'], 'RUNNING')
            self.assertEqual(calls, ['a', 'a'])

    def test_hash_mismatch_blocks_push(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = make_job(root, 'a')
            plan, state_path = write_plan(root, [job]), root / 'outputs/state.json'
            (root / 'a' / 'notebook.ipynb').write_text('tampered')
            calls = []
            runner = q.QueueRunner(plan, state_path, api=FakeAPI([job]), now=Clock(),
                                   push=lambda folder, timeout: calls.append(folder) or 0,
                                   root=root)
            runner.run_once()
            current = load(state_path)
            self.assertEqual(calls, [])
            self.assertEqual(current['statuses']['a']['status'], 'ERROR')
            self.assertEqual(current['statuses']['a']['outcome'], 'validation_failed')
            self.assertEqual(current['budget']['reserved_gpu_hours'], 0.0)

    def test_quota_budget_and_deadline_stop_launches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = make_job(root, 'a', hours=6)
            plan, state_path = write_plan(root, [job]), root / 'outputs/state.json'
            calls = []
            runner = q.QueueRunner(plan, state_path, api=FakeAPI([job], quota_hours=5),
                                   now=Clock(), push=lambda f, t: calls.append(f) or 0, root=root)
            runner.run_once()
            self.assertEqual(calls, [])
            self.assertEqual(load(state_path)['statuses']['a']['status'], 'WAITING_QUOTA')

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = make_job(root, 'a', hours=2)
            plan, state_path = write_plan(root, [job]), root / 'outputs/state.json'
            runner = q.QueueRunner(plan, state_path, api=FakeAPI([job]), now=Clock(),
                                   push=lambda f, t: 0, root=root)
            state = runner._load_state(q.load_plan(plan), START)
            state['budget']['reserved_gpu_hours'] = 29.0
            runner._save(state, START)
            runner.run_once()
            self.assertEqual(load(state_path)['statuses']['a']['status'], 'WAITING_QUOTA')

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = make_job(root, 'a')
            plan, state_path = write_plan(root, [job]), root / 'outputs/state.json'
            calls = []
            runner = q.QueueRunner(plan, state_path, api=FakeAPI([job]),
                                   now=Clock(START + timedelta(days=8)),
                                   push=lambda f, t: calls.append(f) or 0, root=root)
            runner.run_once()
            self.assertEqual(calls, [])
            self.assertEqual(load(state_path)['statuses']['a']['status'], 'EXPIRED')

    def test_deadline_still_monitors_active_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = make_job(root, 'a')
            plan, state_path = write_plan(root, [job]), root / 'outputs/state.json'
            api, clock, calls = FakeAPI([job]), Clock(), []

            def push(folder, timeout):
                calls.append(Path(folder).name)
                return 0

            runner = q.QueueRunner(plan, state_path, api=api, now=clock,
                                   push=push, root=root)
            runner.run_once()
            api.statuses[job['kernel']] = 'ERROR'
            api.outputs[job['kernel']] = {'error': 'OOM', 'score': 0.99}
            clock.now = START + timedelta(days=8)
            runner.run_once()
            current = load(state_path)
            self.assertEqual(calls, ['a'])
            self.assertEqual(current['statuses']['a']['status'], 'ERROR')
            self.assertEqual(current['statuses']['a']['outcome'], 'failed')
            self.assertNotIn('score', current['statuses']['a']['summary'])
            self.assertIsNone(current['current'])

    def test_status_failure_is_not_experiment_failure_and_deps_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = [make_job(root, 'a', hours=2),
                    make_job(root, 'b', deps=['a']),
                    make_job(root, 'c')]
            plan, state_path = write_plan(root, jobs), root / 'outputs/state.json'
            api, clock, calls = FakeAPI(jobs), Clock(), []

            def push(folder, timeout):
                calls.append(Path(folder).name)
                return 0

            runner = q.QueueRunner(plan, state_path, api=api, now=clock,
                                   push=push, root=root)
            runner.run_once()
            api.status_error = RuntimeError('temporary status outage')
            runner.run_once()
            current = load(state_path)
            self.assertEqual(current['statuses']['a']['status'], 'RUNNING')
            self.assertEqual(current['current'], 'a')
            self.assertIn('status outage', current['statuses']['a']['last_error'])

            api.status_error = None
            api.statuses[jobs[0]['kernel']] = 'ERROR'
            api.outputs[jobs[0]['kernel']] = {'error': 'OOM', 'score': 0.99}
            runner.run_once()
            current = load(state_path)
            self.assertEqual(current['statuses']['a']['outcome'], 'failed')
            self.assertEqual(current['budget']['reserved_gpu_hours'], 2.0)
            self.assertIsNone(current['current'])

            runner.run_once()
            current = load(state_path)
            self.assertEqual(current['statuses']['b']['status'], 'SKIPPED')
            self.assertEqual(current['statuses']['b']['outcome'], 'skipped_dependency')

            runner.run_once()
            current = load(state_path)
            self.assertEqual(current['current'], 'c')
            self.assertEqual(calls, ['a', 'c'])

    def test_cancelled_job_keeps_reserved_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = make_job(root, 'a', hours=3)
            plan, state_path = write_plan(root, [job]), root / 'outputs/state.json'
            api = FakeAPI([job])
            runner = q.QueueRunner(plan, state_path, api=api, now=Clock(),
                                   push=lambda f, t: 0, root=root)
            runner.run_once()
            api.statuses[job['kernel']] = 'CANCELLED'
            api.outputs[job['kernel']] = {'score': 0.8}
            runner.run_once()
            current = load(state_path)
            self.assertEqual(current['statuses']['a']['status'], 'CANCELLED')
            self.assertEqual(current['statuses']['a']['outcome'], 'failed')
            self.assertEqual(current['budget']['reserved_gpu_hours'], 3.0)



    def test_404_after_ambiguous_push_stays_uncertain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = [make_job(root, 'a')]
            plan, state_path = write_plan(root, jobs), root / 'outputs/state.json'
            api, clock = FakeAPI(jobs), Clock()

            def timed_out(folder, timeout):
                raise TimeoutError('ambiguous transport result')

            q.QueueRunner(plan, state_path, api=api, now=clock,
                          push=timed_out, root=root).run_once()
            api.statuses[jobs[0]['kernel']] = 'MISSING'  # transient 404

            def forbidden(folder, timeout):
                raise AssertionError('404 must not trigger automatic repush')

            state = q.QueueRunner(plan, state_path, api=api, now=clock,
                                  push=forbidden, root=root)
            state.run_once()
            current = load(state_path)
            self.assertEqual(current['statuses']['a']['status'], 'PUSHING_UNCERTAIN')
            self.assertEqual(current['current'], 'a')
            self.assertEqual(current['budget']['reserved_gpu_hours'], 2.0)

    def test_failure_markers_are_never_scores(self):
        payloads = [
            {'status': 'COMPLETE', 'stage': 'blocked', 'score': 0.9,
             'blockers': ['missing data']},
            {'stage': 'control_failure', 'score': 0.9},
            {'control_failure': True, 'score': 0.9},
            {'exceptions': {'worker': 'failed'}, 'score': 0.9},
            {'errors': ['bad'], 'score': 0.9},
            {'blockers': ['x'], 'score': 0.9},
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                outcome, summary = q.summarize_payload(payload)
                self.assertEqual(outcome, 'failed')
                self.assertNotIn('score', summary)

    def test_status_api_call_is_bounded(self):
        import time
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = [make_job(root, 'a')]
            plan, state_path = write_plan(root, jobs), root / 'outputs/state.json'

            class SlowAPI(FakeAPI):
                def kernels_status(self, kernel):
                    time.sleep(0.4)
                    return {'status': 'RUNNING'}

            api = SlowAPI(jobs)
            runner = q.QueueRunner(plan, state_path, api=api, now=Clock(),
                                   push=lambda f, t: 0, root=root)
            runner.run_once()
            previous = q.API_TIMEOUT_SECONDS
            q.API_TIMEOUT_SECONDS = 0.05
            try:
                started = time.monotonic()
                runner.run_once()
                elapsed = time.monotonic() - started
            finally:
                q.API_TIMEOUT_SECONDS = previous
            current = load(state_path)
            self.assertLess(elapsed, 1.0)
            self.assertEqual(current['statuses']['a']['status'], 'RUNNING')
            self.assertIn('TimeoutError', current['statuses']['a']['last_error'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
