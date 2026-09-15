"""Study aggregation must retain flagged fits and reject incomplete/mixed snapshots."""

import json
from pathlib import Path
import tempfile
import unittest

from tools.run_eligibility_study import aggregate


class StudyAggregationTests(unittest.TestCase):
    def test_aggregation_and_provenance_guards(self):
        config = {'replicate_ids': [1, 2], 'maximum_rhat_for_flag': 1.01}
        manifest = {'files': {'emulator': 'fixed-checkpoint'}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(RuntimeError, 'Missing completed'):
                aggregate(root, config, manifest)
            for replicate in (1, 2):
                folder = root / f'replicate_{replicate:03d}'
                folder.mkdir()
                row = dict(error=[float(replicate)], interval_width=[2.], covered=[True])
                prediction = dict(error=[float(replicate)], lower90=[0.], upper90=[2.], contains_truth=[True])
                fits = {f'{replicate:03d}_{v}': dict(unselected_predictions=prediction,
                        log_parameter_center=prediction, log_parameter_width=prediction)
                        for v in ('weighted', 'unweighted')}
                contents = {
                    'complete.json': {'manifest': manifest},
                    'results.json': [dict(row, replicate=replicate, variant=v)
                                     for v in ('weighted', 'unweighted')],
                    'ensemble_diagnostics.json': {k: dict(maximum_ensemble_summary_rhat=1.02,
                        autocorrelation_estimate_reliable=False) for k in fits},
                    'transfer.json': dict(fits={'folder': fits}, functional_names=['prediction'],
                                          parameter_names=['parameter']),
                }
                for name, value in contents.items():
                    (folder / name).write_text(json.dumps(value))
            aggregate(root, config, manifest)
            result = json.loads((root / 'study_results.json').read_text())
            for summary in result['summary'].values():
                self.assertEqual(summary['flagged_replicates'], [1, 2])
                self.assertEqual(summary['eligible']['bias'], [1.5])
                self.assertAlmostEqual(summary['eligible']['rmse'][0], 2.5 ** .5)
            with self.assertRaisesRegex(RuntimeError, 'different study snapshot'):
                aggregate(root, config, {'files': {'emulator': 'changed'}})


if __name__ == '__main__':
    unittest.main()
