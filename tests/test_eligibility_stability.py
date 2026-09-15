import unittest
import numpy as np

from tools.check_eligibility_stability import stability


class StabilityTests(unittest.TestCase):
    def test_temporal_split_and_ensemble_omission(self):
        a = np.arange(20.).reshape(10, 2)
        result = stability([a, a+1, a+2, a+3], np.zeros(2))
        subsets = result['subsets']
        np.testing.assert_allclose(subsets['all']['mean'], a.mean(0)+1.5)
        np.testing.assert_allclose(subsets['first_half']['mean'], a[:5].mean(0)+1.5)
        np.testing.assert_allclose(subsets['second_half']['mean'], a[5:].mean(0)+1.5)
        np.testing.assert_allclose(subsets['omit_0']['mean'], a.mean(0)+2)
        self.assertEqual(len(subsets), 11)

    def test_identical_ensemble_ranges_are_zero(self):
        a = np.arange(20.).reshape(10, 2)
        result = stability([a]*4, a.mean(0))
        np.testing.assert_equal(result['ensemble_mean_range_sd'], [0., 0.])
        self.assertEqual(result['subsets']['all']['covered'], [True, True])


if __name__ == '__main__':
    unittest.main()
