import unittest

from tools.analyze_extended_vpop import select_starts


class SelectionStartTests(unittest.TestCase):
    def test_selects_calibration_loss_not_withheld_performance(self):
        reports = [dict(corpus_index=90, seed_index=0, loss=2, exact_functionals={'q':0}),
                   dict(corpus_index=90, seed_index=1, loss=1, exact_functionals={'q':100})]
        self.assertIs(select_starts(reports, [90], [0,1])[90], reports[1])

    def test_incomplete_or_duplicate_starts_fail(self):
        r=dict(corpus_index=90, seed_index=0, loss=1)
        for reports in ([r], [r,r]):
            with self.assertRaises(ValueError):
                select_starts(reports, [90], [0,1])


if __name__ == '__main__':
    unittest.main()
