"""Check retrospective audit against paired held-out subject predictions."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class AuditExistingPredictions(unittest.TestCase):
    def test_paired_audit_and_fold_thresholds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'results.json').write_text(json.dumps({
                'study': 'hbn', 'steps': [2, 4, 6, 8, 10, 12],
                'policies': [{'fold': 0, 'threshold': .75}, {'fold': 1, 'threshold': .95}]}))
            (root / 'splits.json').write_text(json.dumps([
                {'fold': 0, 'test': [f'g{k}' for k in range(10)]},
                {'fold': 1, 'test': [f'g{k}' for k in range(10, 20)]}]))
            with (root / 'predictions.csv').open('w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=['subject', 'group', 'label',
                                              'checkpoint_seconds', 'probability', 'stopped'])
                writer.writeheader()
                for k in range(20):
                    for j, seconds in enumerate([8, 16, 24, 32, 40, 48]):
                        writer.writerow({'subject': f's{k}', 'group': f'g{k}', 'label': k % 2,
                                         'checkpoint_seconds': seconds,
                                         'probability': .9 if k % 2 else .1, 'stopped': int(j == 1)})
            script = Path(__file__).resolve().parents[1] / 'scripts/audit_existing_predictions.py'
            result = json.loads(subprocess.check_output([sys.executable, str(script), str(root),
                                                        '--repeats', '40'], text=True))
            self.assertEqual(result['subjects'], 20)
            self.assertEqual(result['stable_stop']['mean_seconds'], 16)
            self.assertEqual(result['first_or_full']['mean_seconds'], 28)
            self.assertEqual(result['stable_stop']['auc_ci95'], [1., 1.])
            self.assertEqual(result['paired_differences']['stable_stop_minus_full']['ba']['ci95'], [0., 0.])


if __name__ == '__main__':
    unittest.main()
