"""Offline tests for the automatic submission queue. No Kaggle network calls."""
import fcntl
import hashlib
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import submission_queue as q  # noqa: E402

UTC = timezone.utc
START = datetime(2026, 11, 14, 12, 0, tzinfo=UTC)


class Clock:
    def __init__(self, now=START):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += timedelta(seconds=seconds)


class FakeAPI:
    def __init__(self, allowed=1, submissions=None, limited_by_total=False):
        self.allowed = allowed
        self.submissions = list(submissions or [])
        self.limited_by_total = limited_by_total
        self.submit_calls = []
        self.code_calls = []
        self.submit_error = None
        self.limits_calls = 0

    def competition_get_submission_limits(self, competition):
        self.limits_calls += 1
        return {
            'numToday': 0,
            'numTotal': len(self.submissions),
            'numAllowedNow': self.allowed,
            'limitedByTotal': self.limited_by_total,
        }

    def competition_submissions(self, competition, page_size=50):
        return list(self.submissions)

    def competition_submit(self, archive, message, competition):
        if self.submit_error is not None:
            raise self.submit_error
        ref = 1000 + len(self.submit_calls)
        self.submit_calls.append({'archive': Path(archive).parent.name,
                                  'message': message, 'ref': ref})
        self.submissions.insert(0, {
            'ref': ref,
            'status': 'SubmissionStatus.PENDING',
            'publicScore': '',
            'privateScore': '',
            'description': message,
            'date': START.isoformat(),
        })
        return {'ref': ref, 'message': 'Successfully submitted'}

    def competition_submit_code(self, file_name, message, competition, kernel=None,
                                kernel_version=None, quiet=False):
        if self.submit_error is not None:
            raise self.submit_error
        ref = 2000 + len(self.code_calls)
        self.code_calls.append({'file_name': file_name, 'message': message,
                                'kernel': kernel, 'version': kernel_version,
                                'ref': ref})
        self.submissions.insert(0, {
            'ref': ref,
            'status': 'SubmissionStatus.PENDING',
            'publicScore': '',
            'privateScore': '',
            'description': message,
            'date': START.isoformat(),
        })
        return {'ref': ref, 'message': 'Successfully submitted code'}


def make_archive(root: Path, name: str, content: bytes | None = None):
    path = root / 'submissions' / name / 'submission.zip'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content or (b'PK\x03\x04' + name.encode()))
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def make_candidate(root: Path, cid: str, *, enabled=True, not_before=None,
                   seed=None, message=None):
    archive, digest = make_archive(root, cid)
    candidate = {
        'id': cid,
        'archive': str(archive.relative_to(root)),
        'sha256': digest,
        'message': message or f'candidate {cid}',
        'enabled': enabled,
    }
    if not_before:
        candidate['not_before'] = not_before
    if seed:
        candidate['seed'] = seed
    return candidate


def make_notebook_candidate(cid, *, kernel=None, version=1, enabled=True,
                            not_before=None, message=None):
    candidate = {
        'id': cid,
        'type': 'notebook',
        'kernel': kernel or f'owner/{cid}',
        'version': version,
        'file_name': 'submission.zip',
        'message': message or f'notebook {cid}',
        'enabled': enabled,
    }
    if not_before:
        candidate['not_before'] = not_before
    return candidate


def write_plan(root: Path, candidates, *, max_submissions=10, threshold=None,
               expires=None, created=None):
    path = root / 'plan.json'
    path.write_text(json.dumps({
        'competition': q.COMP,
        'created_at': (created or START).isoformat(),
        'expires_at': (expires or (START + timedelta(days=10))).isoformat(),
        'max_submissions': max_submissions,
        'pause_if_public_score_at_least': threshold,
        'candidates': candidates,
    }))
    return path


def load(path: Path):
    return json.loads(Path(path).read_text())


def submission(ref, status='SubmissionStatus.PENDING', score='', description=''):
    return {'ref': ref, 'status': status, 'publicScore': score,
            'privateScore': '', 'description': description,
            'date': START.isoformat()}


class QueueTests(unittest.TestCase):
    def test_submits_first_enabled_candidate_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = write_plan(root, [make_candidate(root, 'a'),
                                     make_candidate(root, 'b')])
            api = FakeAPI(allowed=1)
            runner = q.QueueRunner(plan, root / 'state/state.json', api=api,
                                   now=Clock(), root=root)
            runner.run_once()
            self.assertEqual(len(api.submit_calls), 1)
            self.assertEqual(api.submit_calls[0]['archive'], 'a')
            self.assertIn('[q:a]', api.submit_calls[0]['message'])
            state = load(runner.state_path)
            self.assertEqual(state['candidates']['a']['status'], 'SUBMITTED')
            self.assertEqual(state['candidates']['a']['ref'], 1000)
            # A pending submission blocks the next candidate.
            runner.run_once()
            self.assertEqual(len(api.submit_calls), 1)

    def test_waits_when_any_submission_is_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = write_plan(root, [make_candidate(root, 'a')])
            api = FakeAPI(allowed=1, submissions=[submission(999)])
            runner = q.QueueRunner(plan, root / 'state/state.json', api=api,
                                   now=Clock(), root=root)
            runner.run_once()
            self.assertEqual(api.submit_calls, [])

    def test_advances_after_complete_and_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = make_candidate(root, 'a', seed={'status': 'SUBMITTED', 'ref': 100})
            b = make_candidate(root, 'b')
            plan = write_plan(root, [a, b])
            api = FakeAPI(allowed=1, submissions=[
                submission(100, 'SubmissionStatus.COMPLETE', '0.22')])
            runner = q.QueueRunner(plan, root / 'state/state.json', api=api,
                                   now=Clock(), root=root)
            runner.run_once()
            state = load(runner.state_path)
            self.assertEqual(state['candidates']['a']['status'], 'COMPLETE')
            self.assertEqual(state['candidates']['a']['public_score'], 0.22)
            self.assertEqual(len(api.submit_calls), 1)
            self.assertEqual(api.submit_calls[0]['archive'], 'b')

    def test_serial_end_to_end_daily_cycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = write_plan(root, [make_candidate(root, 'a'),
                                     make_candidate(root, 'b'),
                                     make_candidate(root, 'c')])
            api = FakeAPI(allowed=1)
            clock = Clock()
            runner = q.QueueRunner(plan, root / 'state/state.json', api=api,
                                   now=clock, root=root)
            runner.run_once()                 # a submitted
            self.assertEqual([c['archive'] for c in api.submit_calls], ['a'])
            api.submissions[0]['status'] = 'SubmissionStatus.COMPLETE'
            api.submissions[0]['publicScore'] = '0.20'
            api.allowed = 0                    # same-day limit exhausted
            runner.run_once()
            self.assertEqual(len(api.submit_calls), 1)
            clock.advance(86400)               # next day
            api.allowed = 1
            runner.run_once()                  # b submitted
            self.assertEqual([c['archive'] for c in api.submit_calls], ['a', 'b'])
            api.submissions[0]['status'] = 'SubmissionStatus.COMPLETE'
            api.submissions[0]['publicScore'] = '0.22'
            api.allowed = 0
            runner.run_once()
            clock.advance(86400)
            api.allowed = 1
            runner.run_once()                  # c submitted
            self.assertEqual([c['archive'] for c in api.submit_calls], ['a', 'b', 'c'])
            state = load(runner.state_path)
            self.assertEqual(state['candidates']['a']['public_score'], 0.20)
            self.assertEqual(state['candidates']['b']['public_score'], 0.22)

    def test_daily_limit_blocks_next(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = make_candidate(root, 'a', seed={'status': 'SUBMITTED', 'ref': 100})
            b = make_candidate(root, 'b')
            plan = write_plan(root, [a, b])
            api = FakeAPI(allowed=0, submissions=[
                submission(100, 'SubmissionStatus.COMPLETE', '0.20')])
            runner = q.QueueRunner(plan, root / 'state/state.json', api=api,
                                   now=Clock(), root=root)
            runner.run_once()
            self.assertEqual(api.submit_calls, [])

    def test_plan_update_preserves_submitted_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = make_candidate(root, 'a')
            plan = write_plan(root, [a])
            api = FakeAPI(allowed=1)
            runner = q.QueueRunner(plan, root / 'state/state.json', api=api,
                                   now=Clock(), root=root)
            runner.run_once()
            first = load(runner.state_path)
            self.assertEqual(first['candidates']['a']['status'], 'SUBMITTED')
            # Add b to the plan; a is now complete and allowed again.
            b = make_candidate(root, 'b')
            write_plan(root, [a, b])
            api.submissions[0] = submission(1000, 'SubmissionStatus.COMPLETE', '0.21')
            runner.run_once()
            state = load(runner.state_path)
            self.assertEqual(state['candidates']['a']['status'], 'COMPLETE')
            self.assertEqual(state['candidates']['a']['public_score'], 0.21)
            self.assertEqual(len(api.submit_calls), 2)
            self.assertEqual(api.submit_calls[1]['archive'], 'b')

    def test_sha_mismatch_is_rejected_at_plan_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = make_candidate(root, 'a')
            a['sha256'] = '0' * 64
            plan = write_plan(root, [a])
            with self.assertRaises(q.PlanError):
                q.load_plan(plan, root=root)

    def test_archive_change_after_plan_blocks_submit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = make_candidate(root, 'a')
            plan = write_plan(root, [a])
            api = FakeAPI(allowed=1)
            runner = q.QueueRunner(plan, root / 'state/state.json', api=api,
                                   now=Clock(), root=root)
            # Change the archive after the plan was written.
            (root / a['archive']).write_bytes(b'changed')
            with self.assertRaises(q.PlanError):
                runner.run_once()
            self.assertEqual(api.submit_calls, [])

    def test_uncertain_submit_waits_then_pauses(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = write_plan(root, [make_candidate(root, 'a')])
            clock = Clock()
            api = FakeAPI(allowed=1)

            def fail(archive, message):
                raise TimeoutError('network timeout after request')

            runner = q.QueueRunner(plan, root / 'state/state.json', api=api,
                                   now=clock, submit=fail, root=root)
            runner.run_once()
            state = load(runner.state_path)
            self.assertEqual(state['candidates']['a']['status'], 'SUBMITTING_UNCERTAIN')
            self.assertEqual(api.submit_calls, [])
            # Within the grace period it still waits, never duplicates.
            clock.advance(60)
            runner.run_once()
            self.assertEqual(api.submit_calls, [])
            # After the grace period it pauses for manual resolution.
            clock.advance(q.UNCERTAIN_GRACE_SECONDS + 1)
            runner.run_once()
            state = load(runner.state_path)
            self.assertTrue(state['paused'])
            self.assertIn('ambiguous submission', state['pause_reason'])
            self.assertEqual(api.submit_calls, [])

    def test_marker_reconciles_ambiguous_submit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = write_plan(root, [make_candidate(root, 'a')])
            state_path = root / 'state/state.json'
            state_path.parent.mkdir(parents=True)
            state_path.write_text(json.dumps({
                'plan_sha256': 'x',
                'candidates': {
                    'a': {'status': 'SUBMITTING', 'attempts': 1, 'ref': None,
                          'sha256': 'x', 'submit_intent_at_utc': START.isoformat()},
                },
                'paused': False,
                'submitted_count': 0,
            }))
            # Use the real plan hash so no migration is triggered.
            plan_obj = q.load_plan(plan, root=root)
            state = load(state_path)
            state['plan_sha256'] = plan_obj['raw_sha256']
            state_path.write_text(json.dumps(state))
            api = FakeAPI(allowed=0, submissions=[
                submission(1000, 'SubmissionStatus.PENDING', '', '[q:a] candidate a')])
            runner = q.QueueRunner(plan, state_path, api=api, now=Clock(), root=root)
            runner.run_once()
            state = load(state_path)
            self.assertEqual(state['candidates']['a']['status'], 'SUBMITTED')
            self.assertEqual(state['candidates']['a']['ref'], 1000)
            self.assertEqual(api.submit_calls, [])

    def test_threshold_pauses_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = make_candidate(root, 'a', seed={'status': 'SUBMITTED', 'ref': 100})
            b = make_candidate(root, 'b')
            plan = write_plan(root, [a, b], threshold=0.24)
            api = FakeAPI(allowed=1, submissions=[
                submission(100, 'SubmissionStatus.COMPLETE', '0.24')])
            runner = q.QueueRunner(plan, root / 'state/state.json', api=api,
                                   now=Clock(), root=root)
            runner.run_once()
            state = load(runner.state_path)
            self.assertTrue(state['paused'])
            self.assertIn('0.24', state['pause_reason'])
            self.assertEqual(api.submit_calls, [])

    def test_max_submissions_pauses_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = make_candidate(root, 'a', seed={'status': 'SUBMITTED', 'ref': 100})
            b = make_candidate(root, 'b')
            plan = write_plan(root, [a, b], max_submissions=1)
            api = FakeAPI(allowed=1, submissions=[
                submission(100, 'SubmissionStatus.COMPLETE', '0.20')])
            runner = q.QueueRunner(plan, root / 'state/state.json', api=api,
                                   now=Clock(), root=root)
            runner.run_once()
            state = load(runner.state_path)
            self.assertTrue(state['paused'])
            self.assertIn('max_submissions', state['pause_reason'])
            self.assertEqual(api.submit_calls, [])

    def test_lock_prevents_concurrent_tick(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = write_plan(root, [make_candidate(root, 'a')])
            api = FakeAPI(allowed=1)
            state_path = root / 'state/state.json'
            state_path.parent.mkdir(parents=True)
            lock_path = state_path.with_suffix('.lock')
            with lock_path.open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                runner = q.QueueRunner(plan, state_path, api=api, now=Clock(), root=root)
                result = runner.run_once()
                self.assertTrue(result.get('locked'))
                self.assertEqual(api.submit_calls, [])
                fcntl.flock(lock, fcntl.LOCK_UN)

    def test_retryable_rejection_returns_to_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = write_plan(root, [make_candidate(root, 'a')])
            clock = Clock()
            api = FakeAPI(allowed=1)

            class Pending(Exception):
                status_code = 400

            def fail(archive, message):
                raise Pending('HTTP 400: another submission is pending')

            runner = q.QueueRunner(plan, root / 'state/state.json', api=api,
                                   now=clock, submit=fail, root=root)
            runner.run_once()
            state = load(runner.state_path)
            self.assertEqual(state['candidates']['a']['status'], 'PENDING')
            self.assertIsNone(state['candidates']['a']['ref'])
            # The next tick can submit normally.
            runner.submit_impl = None
            runner.run_once()
            self.assertEqual(len(api.submit_calls), 1)

    def test_permanent_400_marks_candidate_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = write_plan(root, [make_candidate(root, 'a')])
            api = FakeAPI(allowed=1)

            class BadArchive(Exception):
                status_code = 400

            def fail(archive, message):
                raise BadArchive('HTTP 400: invalid archive; agent.yaml missing')

            runner = q.QueueRunner(plan, root / 'state/state.json', api=api,
                                   now=Clock(), submit=fail, root=root)
            runner.run_once()
            state = load(runner.state_path)
            self.assertEqual(state['candidates']['a']['status'], 'FAILED')
            self.assertIsNone(state['candidates']['a']['ref'])
            self.assertFalse(state['paused'])

    def test_expiry_pauses(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = write_plan(root, [make_candidate(root, 'a')],
                              expires=START + timedelta(hours=1))
            clock = Clock(START + timedelta(hours=2))
            api = FakeAPI(allowed=1)
            runner = q.QueueRunner(plan, root / 'state/state.json', api=api,
                                   now=clock, root=root)
            runner.run_once()
            state = load(runner.state_path)
            self.assertTrue(state['paused'])
            self.assertIn('expired', state['pause_reason'])
            self.assertEqual(api.submit_calls, [])

    def test_disabled_and_not_before_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = make_candidate(root, 'a', enabled=False)
            b = make_candidate(root, 'b', not_before=(START + timedelta(hours=2)).isoformat())
            c = make_candidate(root, 'c')
            plan = write_plan(root, [a, b, c])
            api = FakeAPI(allowed=1)
            runner = q.QueueRunner(plan, root / 'state/state.json', api=api,
                                   now=Clock(), root=root)
            runner.run_once()
            self.assertEqual(len(api.submit_calls), 1)
            self.assertEqual(api.submit_calls[0]['archive'], 'c')

    def test_enable_disable_edits_plan_atomically(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = make_candidate(root, 'a')
            plan = write_plan(root, [a])
            q.set_enabled(plan, 'a', False)
            self.assertFalse(load(plan)['candidates'][0]['enabled'])
            q.set_enabled(plan, 'a', True)
            self.assertTrue(load(plan)['candidates'][0]['enabled'])
            with self.assertRaises(q.QueueError):
                q.set_enabled(plan, 'missing', True)

    def test_resolve_and_retry_state_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = make_candidate(root, 'a')
            plan = write_plan(root, [a])
            state = root / 'state/state.json'
            runner = q.QueueRunner(plan, state, api=FakeAPI(), now=Clock(), root=root)
            runner._save(runner._load_state(q.load_plan(plan, root=root), START), START)
            q.resolve(plan, state, 'a', 1234, root=root)
            entry = load(state)['candidates']['a']
            self.assertEqual(entry['status'], 'SUBMITTED')
            self.assertEqual(entry['ref'], 1234)
            with self.assertRaises(q.QueueError):
                q.retry(plan, state, 'a', root=root)
            data = load(state)
            data['candidates']['a'].update({'status': 'FAILED', 'ref': None})
            state.write_text(json.dumps(data))
            q.retry(plan, state, 'a', root=root)
            self.assertEqual(load(state)['candidates']['a']['status'], 'PENDING')

    def test_add_candidate_computes_sha_and_appends(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = make_candidate(root, 'a')
            plan = write_plan(root, [a])
            archive, digest = make_archive(root, 'c')
            q.add_candidate(plan, 'c', str(archive), 'candidate c', root=root)
            plan_obj = q.load_plan(plan, root=root)
            entry = next(item for item in plan_obj['candidates'] if item['id'] == 'c')
            self.assertEqual(entry['sha256'], digest)
            self.assertTrue(entry['enabled'])
            with self.assertRaises(q.QueueError):
                q.add_candidate(plan, 'c', str(archive), 'duplicate', root=root)

    def test_notebook_candidate_submits_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = write_plan(root, [make_notebook_candidate('nb', kernel='owner/nb', version=3)])
            api = FakeAPI(allowed=1)
            runner = q.QueueRunner(plan, root / 'state/state.json', api=api,
                                   now=Clock(), root=root)
            runner.run_once()
            self.assertEqual(api.submit_calls, [])
            self.assertEqual(len(api.code_calls), 1)
            call = api.code_calls[0]
            self.assertEqual(call['kernel'], 'owner/nb')
            self.assertEqual(call['version'], 3)
            self.assertEqual(call['file_name'], 'submission.zip')
            self.assertIn('[q:nb]', call['message'])
            state = load(runner.state_path)
            self.assertEqual(state['candidates']['nb']['status'], 'SUBMITTED')
            self.assertEqual(state['candidates']['nb']['ref'], 2000)

    def test_notebook_version_change_is_rejected_after_submit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = write_plan(root, [make_notebook_candidate('nb', version=1)])
            api = FakeAPI(allowed=1)
            runner = q.QueueRunner(plan, root / 'state/state.json', api=api,
                                   now=Clock(), root=root)
            runner.run_once()
            api.submissions[0]['status'] = 'SubmissionStatus.COMPLETE'
            api.submissions[0]['publicScore'] = '0.20'
            runner.run_once()
            write_plan(root, [make_notebook_candidate('nb', version=2)])
            with self.assertRaises(q.PlanError):
                runner.run_once()

    def test_add_notebook_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = write_plan(root, [make_candidate(root, 'a')])
            q.add_notebook_candidate(plan, 'nb', 'owner/nb', 4, 'notebook nb', root=root)
            plan_obj = q.load_plan(plan, root=root)
            entry = next(item for item in plan_obj['candidates'] if item['id'] == 'nb')
            self.assertEqual(entry['type'], 'notebook')
            self.assertEqual(entry['kernel'], 'owner/nb')
            self.assertEqual(entry['version'], 4)

    def test_report_best_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = make_candidate(root, 'a', seed={'status': 'COMPLETE', 'ref': 100,
                                                'public_score': 0.20})
            b = make_candidate(root, 'b', seed={'status': 'COMPLETE', 'ref': 101,
                                                'public_score': 0.24})
            c = make_candidate(root, 'c', seed={'status': 'COMPLETE', 'ref': 102,
                                                'public_score': 0.22})
            plan = write_plan(root, [a, b, c])
            state_path = root / 'state/state.json'
            runner = q.QueueRunner(plan, state_path, api=FakeAPI(), now=Clock(), root=root)
            runner._save(runner._load_state(q.load_plan(plan, root=root), START), START)
            state = load(state_path)
            self.assertEqual(state['submitted_count'], 3)


if __name__ == '__main__':
    unittest.main()
