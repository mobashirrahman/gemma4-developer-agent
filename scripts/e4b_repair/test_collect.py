import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from collect import comparison


class ComparisonTest(unittest.TestCase):
    def check_rows(self, rows):
        with TemporaryDirectory() as temp:
            base = Path(temp)
            (base / 'records.json').write_text(json.dumps(rows))
            (base / 'fixed_task_mask.json').write_text(json.dumps(['a', 'b']))
            return comparison(base)

    def rows(self):
        return [dict(kind='inference', arm=arm, task_id=task,
                     resolved=(arm == 'edited' and task == 'a'))
                for arm in ('unchanged', 'edited') for task in ('a', 'b')]

    def test_complete_pair(self):
        result = self.check_rows(self.rows())
        self.assertEqual(result['difference'], 0.5)
        self.assertEqual(result['wins'], 1)
        self.assertTrue(result['practice_target_exceeded'])
        self.assertIsNone(result['public_target_exceeded'])

    def test_missing_pair_is_unmeasured(self):
        result = self.check_rows(self.rows()[:-1])
        self.assertIsNone(result['difference'])
        self.assertIsNone(result['practice_target_exceeded'])
        self.assertEqual(result['arms']['edited']['missing'], ['b'])

    def test_infrastructure_error_blocks_complete_score(self):
        rows = self.rows(); rows[-1]['infrastructure_error'] = True
        result = self.check_rows(rows)
        self.assertIsNone(result['arms']['edited']['complete_resolution_rate'])

    def test_duplicate_results_rejected(self):
        rows = self.rows()
        with self.assertRaises(ValueError):
            self.check_rows(rows + [rows[0]])


if __name__ == '__main__':
    unittest.main()
