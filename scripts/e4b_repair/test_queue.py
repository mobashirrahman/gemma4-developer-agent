from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from queue_protocol import ready_to_launch,load_spec,terminal_result


class QueueTest(unittest.TestCase):
    def test_reset_and_quota_are_both_required(self):
        reset=datetime(2026,11,7,tzinfo=timezone.utc)
        self.assertFalse(ready_to_launch(reset-timedelta(seconds=1),reset,30,16))
        self.assertFalse(ready_to_launch(reset,reset,15.9,16))
        self.assertTrue(ready_to_launch(reset,reset,16,16))

    def test_notebook_changes_rejected(self):
        with TemporaryDirectory() as temp:
            p=Path(temp);(p/'run.ipynb').write_text('reviewed')
            (p/'manifest.json').write_text(json.dumps({'notebook_sha256':hashlib.sha256(b'reviewed').hexdigest(),'maximum_job_seconds':14400}))
            (p/'kernel-metadata.json').write_text(json.dumps({'id':'owner/experiment','code_file':'run.ipynb','is_private':True,'enable_gpu':True}))
            self.assertEqual(load_spec(p)['timeout_seconds'],14400)
            (p/'run.ipynb').write_text('changed')
            with self.assertRaises(ValueError):load_spec(p)

    def test_partial_results_are_not_success(self):
        self.assertEqual(terminal_result('COMPLETE',{'comparison':{'practice_target_exceeded':None}}),'complete_without_full_comparison')
        self.assertEqual(terminal_result('COMPLETE',{'comparison':{'practice_target_exceeded':False}}),'complete_below_target')
        self.assertEqual(terminal_result('COMPLETE',{'comparison':{'practice_target_exceeded':True}}),'complete_target_met')
        self.assertEqual(terminal_result('ERROR',{}),'failed')


if __name__=='__main__':unittest.main()
