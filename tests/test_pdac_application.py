import csv
import json
import unittest

import numpy as np

from tools.plot_pdac_application import ROOT, application_data


class PDACApplicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = application_data()

    def test_predictive_check_matches_released_result(self):
        rows, _, _, _, _, sd, inside, _, _ = self.data
        released = json.loads((ROOT/'artifacts/pdac_long_analysis/summary.json').read_text())['long']
        self.assertEqual(len(rows), released['ppc_statistics'])
        self.assertEqual(int(inside.sum()), released['ppc_inside'])
        self.assertTrue(np.all(sd>0))
        self.assertTrue(all(r['scenario']=='baseline_no_treatment'
                            for r, ok in zip(rows,inside) if not ok))

    def test_output_values_and_panel_order_match_archived_report(self):
        outputs = self.data[7]
        with (ROOT/'artifacts/pdac_long_analysis/outputs.csv').open(newline='') as f:
            rows = list(csv.DictReader(f))
        np.testing.assert_allclose(outputs.mean(axis=(0,1)),
                                   [float(r['long_mean']) for r in rows])
        self.assertEqual([rows[i]['output'] for i in (5, 13, 21)],
                         ['Collagen fraction q10', 'Collagen fraction median',
                          'Collagen fraction q90'])
        self.assertEqual(rows[7]['output'],'Diameter growth (cm/year) q10')
        self.assertEqual(rows[8]['output'],'CD8/Treg balance median')
        self.assertEqual(rows[44]['output'],'Nivolumab effect on CD8/Treg balance q90')
        released = json.loads((ROOT/'artifacts/pdac_long_analysis/summary.json').read_text())['long']
        spread = np.ptp(outputs.mean(axis=1),axis=0)/outputs.reshape(-1,45).std(axis=0,ddof=1)
        self.assertAlmostEqual(float(spread.max()),released['output_maximum_run_mean_range_sd'])


if __name__=='__main__':
    unittest.main()
