import unittest

from tools.export_pdac_calibration import check_table


class CalibrationParityTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(scenario='baseline', cohort_id='study', n='10', target_id='target',
                        observable='0', type='mean', q='', transform='identity', value='2.0')

    def test_formatting_does_not_change_a_value(self):
        check_table([self.row], [dict(self.row, value='2')])

    def test_cohort_size_and_mapping_drift_are_rejected(self):
        for field, value in [('n', '11'), ('cohort_id', 'other'), ('observable', '1'), ('value', '3')]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'Calibration drift'):
                check_table([self.row], [dict(self.row, **{field: value})])

    def test_missing_rows_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'row counts'):
            check_table([self.row], [])
