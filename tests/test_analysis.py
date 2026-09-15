import unittest

import numpy as np

from tools.analyze_small_benchmark import interval_score
from tools.summarize_reduced_fit import autocorrelation_time


class AnalysisTest(unittest.TestCase):
    def test_interval_score(self):
        self.assertEqual(interval_score(1, 0, 2), 2)
        self.assertEqual(interval_score(3, 0, 2), 22)
        self.assertEqual(interval_score(-1, 0, 2), 22)

    def test_autocorrelation_time_uses_iterations(self):
        rng = np.random.default_rng(1)
        noise = rng.normal(size=20_000)
        values = np.empty_like(noise)
        values[0] = noise[0]
        for i in range(1, len(values)):
            values[i] = 0.9 * values[i - 1] + noise[i]
        tau = autocorrelation_time(values[:, None])[0]
        self.assertTrue(12 < tau < 28)


if __name__ == "__main__":
    unittest.main()
